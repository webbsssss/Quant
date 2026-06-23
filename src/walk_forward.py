"""
Walk-forward backtesting harness.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .ml_models import (
    TradingModelManager,
    _calibrate_classifier,
)

logger = logging.getLogger(__name__)

@dataclass
class WalkForwardConfig:
    """All knobs for a walk-forward run."""

    # Date range that walk-forward predictions will cover.
    start_date: pd.Timestamp
    end_date: pd.Timestamp

    # How often to re-train. Use pandas frequency aliases: 'QS' = quarter
    # start, 'MS' = month start, '6MS' = every 6 months, etc.
    rebalance_freq: str = "QS"

    # How many trading rows to use for training each window.
    # If None, expand from the earliest available date.
    train_window_days: Optional[int] = None

    # Embargo gap (in trading rows) between train end and predict start, to
    # prevent forward-return labels from leaking across the seam.
    embargo: int = 20

    # Forward-return horizon (also used as embargo if `embargo` is smaller).
    horizon: int = 20

    # Which base model to train. Supported: 'xgboost', 'random_forest',
    # 'decision_tree'.
    model_type: str = "xgboost"

    # If True, run GridSearchCV ONCE on the first window and reuse those
    # hyperparameters for every subsequent window. If False, use defaults.
    tune_hyperparams_once: bool = False

    # If True, wrap the trained classifier in Platt-scaled calibration so
    # `predict_proba` outputs are usable as probabilities. Mirrors the
    # behaviour of `train_return_model`.
    calibrate: bool = True

    # Minimum rows of training data required before we attempt to fit. If a
    # rebalance date doesn't satisfy this, we skip that fold.
    min_train_rows: int = 100

@dataclass
class WalkForwardResult:
    """Container for the stitched OOS output of a walk-forward run."""

    predictions: Dict[str, pd.DataFrame] = field(default_factory=dict)
    fold_metrics: List[dict] = field(default_factory=list)
    config: Optional[WalkForwardConfig] = None

    def summary(self) -> dict:
        """Aggregate fold-level statistics into a compact summary dict."""
        if not self.fold_metrics:
            return {"folds": 0}
        df = pd.DataFrame(self.fold_metrics)
        return {
            "folds": len(df),
            "symbols": df["symbol"].nunique() if "symbol" in df else 0,
            "mean_test_accuracy": float(df["test_accuracy"].mean())
                if "test_accuracy" in df and df["test_accuracy"].notna().any()
                else None,
            "mean_test_mse": float(df["test_mse"].mean())
                if "test_mse" in df and df["test_mse"].notna().any()
                else None,
        }

class WalkForwardBacktest:
    """
    Train-and-predict driver. Does NOT execute trades - it produces an OOS
    prediction series that can be fed into BacktestEngine.run_backtest.
    """

    def __init__(self, features_dict: Dict[str, pd.DataFrame], config: WalkForwardConfig):
        self.features_dict = features_dict
        self.config = config
        self._tuned_params: Dict[str, dict] = {}  # per-symbol cached best params

    # ---------------------------------------------------------------- #
    # Internal helpers
    # ---------------------------------------------------------------- #

    def _rebalance_dates(self) -> List[pd.Timestamp]:
        """List of rebalance dates strictly within [start_date, end_date]."""
        dates = pd.date_range(
            start=self.config.start_date,
            end=self.config.end_date,
            freq=self.config.rebalance_freq,
        )
        return list(dates)

    def _prepare_for_symbol(self, symbol: str) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
        """Build the (X, y) frame for one symbol from cached features."""
        if symbol not in self.features_dict:
            return None
        df = self.features_dict[symbol]
        if df is None or df.empty:
            return None

        # Use the same target-discovery logic as TradingModelManager. We
        # delegate to a throwaway manager instance to stay DRY.
        mm = TradingModelManager()
        X, y = mm.prepare_features_targets(
            df, target_type="return", horizon=self.config.horizon
        )
        if X is None or y is None or X.empty:
            return None
        return X, y

    def _train_one_fold(
        self,
        symbol: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ):
        """Fit a single model for one (symbol, fold). Returns fitted model."""
        # Determine classification vs regression from config.
        try:
            from . import config as cfg
            use_classification = getattr(cfg, "USE_PRECISION_CLASSIFIER", False)
        except Exception:
            use_classification = False

        # Reuse the same factory used in TradingModelManager to keep
        # behaviour identical.
        mm = TradingModelManager()
        param_grid, base, scoring = mm._return_model_factory(
            self.config.model_type, y_train, use_classification
        )
        if base is None:
            logger.error(f"Unknown model_type: {self.config.model_type}")
            return None

        # Optionally tune hyperparameters ONCE on the first fold and cache.
        cached = self._tuned_params.get(symbol)
        if self.config.tune_hyperparams_once and cached is None:
            from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
            try:
                inner_cv = TimeSeriesSplit(n_splits=5, gap=self.config.embargo)
            except TypeError:
                inner_cv = TimeSeriesSplit(n_splits=5)
            grid = GridSearchCV(base, param_grid, cv=inner_cv, scoring=scoring, n_jobs=-1)
            grid.fit(X_train, y_train)
            cached = grid.best_params_
            self._tuned_params[symbol] = cached
            logger.info(f"[walk-forward] tuned params for {symbol}: {cached}")
            base = grid.best_estimator_
        elif cached is not None:
            base.set_params(**cached)

        base.fit(X_train, y_train)

        if use_classification and self.config.calibrate:
            base = _calibrate_classifier(base, X_train, y_train, horizon=self.config.horizon)
        return base

    @staticmethod
    def _predict_with_model(model, X: pd.DataFrame) -> np.ndarray:
        """
        Produce a 1-D prediction array. For classifiers we return the
        positive-class probability (so downstream thresholding makes sense
        against a probability cutoff). For regressors we return the raw
        prediction.
        """
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X)
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    return proba[:, 1]
                return proba.ravel()
            except Exception:
                pass
        return model.predict(X)

    # ---------------------------------------------------------------- #
    # Public API
    # ---------------------------------------------------------------- #

    def run(self) -> WalkForwardResult:
        """
        Execute the full walk-forward loop across all symbols and rebalance
        dates. Returns a WalkForwardResult with per-symbol stitched OOS
        prediction DataFrames.
        """
        result = WalkForwardResult(config=self.config)
        rebal_dates = self._rebalance_dates()
        if len(rebal_dates) < 2:
            logger.error(
                "Walk-forward needs at least 2 rebalance dates in "
                f"[{self.config.start_date}, {self.config.end_date}] at "
                f"freq={self.config.rebalance_freq!r}."
            )
            return result

        # Append a sentinel end date so the last fold has a closed predict window.
        boundaries = rebal_dates + [pd.Timestamp(self.config.end_date)]

        for symbol in self.features_dict:
            xy = self._prepare_for_symbol(symbol)
            if xy is None:
                logger.warning(f"[walk-forward] no usable data for {symbol}")
                continue
            X, y = xy

            stitched = []  # list of (index, prediction) rows
            idx = X.index

            # The embargo must cover the full label horizon, otherwise the
            # last training labels (which look `horizon` rows ahead) overlap
            # the prediction window. Both quantities are counted in trading
            # rows, not calendar days.
            eff_embargo = max(self.config.embargo, self.config.horizon)

            for i in range(len(boundaries) - 1):
                t_pred_start = boundaries[i]
                t_pred_end = boundaries[i + 1]

                # Locate the first prediction row, then step back `eff_embargo`
                # rows to find where training is allowed to end.
                pred_start_pos = int(idx.searchsorted(t_pred_start, side="left"))
                train_end_pos = max(0, pred_start_pos - eff_embargo)

                train_lo = 0
                if self.config.train_window_days is not None:
                    train_lo = max(0, train_end_pos - self.config.train_window_days)

                X_train = X.iloc[train_lo:train_end_pos]
                y_train = y.iloc[train_lo:train_end_pos]

                if len(X_train) < self.config.min_train_rows:
                    logger.info(
                        f"[walk-forward] skip fold {i} for {symbol}: "
                        f"only {len(X_train)} train rows (need {self.config.min_train_rows})"
                    )
                    continue

                # Prediction slice (exclusive of next rebalance).
                pred_mask = (X.index >= t_pred_start) & (X.index < t_pred_end)
                X_pred = X.loc[pred_mask]
                y_pred_true = y.loc[pred_mask]
                if X_pred.empty:
                    continue

                model = self._train_one_fold(symbol, X_train, y_train)
                if model is None:
                    continue

                preds = self._predict_with_model(model, X_pred)
                stitched.append(
                    pd.DataFrame(
                        {"prediction": preds, "symbol": symbol},
                        index=X_pred.index,
                    )
                )

                # Fold-level diagnostic metrics.
                fold_row = {
                    "symbol": symbol,
                    "fold": i,
                    "train_start": str(X_train.index.min().date()),
                    "train_end": str(X_train.index.max().date()),
                    "pred_start": str(X_pred.index.min().date()),
                    "pred_end": str(X_pred.index.max().date()),
                    "n_train": int(len(X_train)),
                    "n_pred": int(len(X_pred)),
                }
                # Use whatever ground-truth metric makes sense.
                try:
                    if hasattr(model, "predict_proba"):
                        # Classification: report accuracy at 0.5 threshold.
                        preds_label = (preds >= 0.5).astype(int)
                        fold_row["test_accuracy"] = float(
                            (preds_label == y_pred_true.values).mean()
                        )
                    else:
                        fold_row["test_mse"] = float(
                            np.mean((preds - y_pred_true.values) ** 2)
                        )
                except Exception:
                    pass
                result.fold_metrics.append(fold_row)

            if stitched:
                result.predictions[symbol] = pd.concat(stitched).sort_index()
                logger.info(
                    f"[walk-forward] {symbol}: {len(result.predictions[symbol])} "
                    f"stitched OOS predictions across {len(stitched)} folds."
                )
            else:
                logger.warning(f"[walk-forward] no usable folds for {symbol}")

        summary = result.summary()
        logger.info(f"[walk-forward] complete: {summary}")
        return result

    def run_pooled(self) -> WalkForwardResult:
        """
        Pooled walk-forward: train ONE model on all symbols together,
        then predict for each symbol. Symbol identity is one-hot encoded.
        """
        result = WalkForwardResult(config=self.config)
        rebal_dates = self._rebalance_dates()
        if len(rebal_dates) < 2:
            logger.error("Walk-forward needs at least 2 rebalance dates.")
            return result

        boundaries = rebal_dates + [pd.Timestamp(self.config.end_date)]
        mm = TradingModelManager()

        # Embargo counted in trading rows and forced to cover the label horizon.
        eff_embargo = max(self.config.embargo, self.config.horizon)

        # Prepare per-stock (X, y) once.
        symbol_xy = {}
        for symbol in self.features_dict:
            xy = self._prepare_for_symbol(symbol)
            if xy is not None:
                symbol_xy[symbol] = xy

        if len(symbol_xy) < 2:
            logger.warning("[pooled] need >= 2 symbols for pooled training")
            return result

        for i in range(len(boundaries) - 1):
            t_pred_start = boundaries[i]
            t_pred_end = boundaries[i + 1]

            # Build pooled train / predict frames for this fold.
            train_frames = []
            pred_frames = {}
            for symbol, (X, y) in symbol_xy.items():
                idx = X.index
                pred_start_pos = int(idx.searchsorted(t_pred_start, side="left"))
                train_end_pos = max(0, pred_start_pos - eff_embargo)

                train_lo = 0
                if self.config.train_window_days is not None:
                    train_lo = max(0, train_end_pos - self.config.train_window_days)

                X_train_sym = X.iloc[train_lo:train_end_pos]
                y_train_sym = y.iloc[train_lo:train_end_pos]
                if len(X_train_sym) < 10:
                    continue

                pred_mask = (X.index >= t_pred_start) & (X.index < t_pred_end)
                X_pred_sym = X.loc[pred_mask]
                if X_pred_sym.empty:
                    continue

                # Tag with symbol
                X_train_sym = X_train_sym.copy()
                X_train_sym['symbol'] = symbol
                X_train_sym['__target__'] = y_train_sym
                train_frames.append(X_train_sym)

                X_pred_sym = X_pred_sym.copy()
                X_pred_sym['symbol'] = symbol
                pred_frames[symbol] = X_pred_sym

            if not train_frames or not pred_frames:
                continue

            # One-hot encode symbols in train + predict union
            train_pool = pd.concat(train_frames)
            all_symbols = sorted(train_pool['symbol'].unique())
            train_dummies = pd.get_dummies(train_pool['symbol'], prefix='sym')
            X_train = pd.concat([train_pool.drop(columns=['symbol', '__target__']), train_dummies], axis=1)
            y_train = train_pool['__target__']

            if len(X_train) < self.config.min_train_rows:
                logger.info(f"[pooled] skip fold {i}: only {len(X_train)} train rows")
                continue

            # Train one model
            try:
                from . import config as cfg
                use_classification = getattr(cfg, "USE_PRECISION_CLASSIFIER", False)
            except Exception:
                use_classification = False

            param_grid, base, scoring = mm._return_model_factory(
                self.config.model_type, y_train, use_classification
            )
            if base is None:
                continue

            cached = self._tuned_params.get("pooled")
            if self.config.tune_hyperparams_once and cached is None:
                from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
                try:
                    inner_cv = TimeSeriesSplit(n_splits=5, gap=self.config.embargo)
                except TypeError:
                    inner_cv = TimeSeriesSplit(n_splits=5)
                grid = GridSearchCV(base, param_grid, cv=inner_cv, scoring=scoring, n_jobs=-1)
                grid.fit(X_train, y_train)
                cached = grid.best_params_
                self._tuned_params["pooled"] = cached
                logger.info(f"[pooled] tuned params: {cached}")
                base = grid.best_estimator_
            elif cached is not None:
                base.set_params(**cached)

            base.fit(X_train, y_train)

            # Predict per symbol
            for symbol, X_pred_sym in pred_frames.items():
                pred_dummies = pd.DataFrame(0, index=X_pred_sym.index, columns=[f"sym_{s}" for s in all_symbols])
                if f"sym_{symbol}" in pred_dummies.columns:
                    pred_dummies[f"sym_{symbol}"] = 1
                X_pred_full = pd.concat([X_pred_sym.drop(columns=['symbol']), pred_dummies], axis=1)
                # Align columns to training set
                missing = set(X_train.columns) - set(X_pred_full.columns)
                for c in missing:
                    X_pred_full[c] = 0
                X_pred_full = X_pred_full[X_train.columns]

                preds = self._predict_with_model(base, X_pred_full)
                result.predictions.setdefault(symbol, []).append(
                    pd.DataFrame({"prediction": preds, "symbol": symbol}, index=X_pred_full.index)
                )
                result.fold_metrics.append({
                    "symbol": symbol,
                    "fold": i,
                    "train_start": str(X_train.index.min().date()),
                    "train_end": str(X_train.index.max().date()),
                    "pred_start": str(X_pred_full.index.min().date()),
                    "pred_end": str(X_pred_full.index.max().date()),
                    "n_train": len(X_train),
                    "n_pred": len(X_pred_full),
                })

        # Concatenate per-symbol predictions
        for symbol in result.predictions:
            result.predictions[symbol] = pd.concat(result.predictions[symbol]).sort_index()
            logger.info(f"[pooled] {symbol}: {len(result.predictions[symbol])} OOS predictions")

        summary = result.summary()
        logger.info(f"[pooled walk-forward] complete: {summary}")
        return result
