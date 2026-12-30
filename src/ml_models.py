"""
ML models for return prediction and regime classification.
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _calibrate_classifier(best_estimator, X_train, y_train, horizon=20):
    """
    Wrap a fitted classifier in Platt-scaled (or isotonic) calibration so
    that `predict_proba` outputs become well-calibrated probabilities.

    A raw XGBoost or RandomForest classifier's `predict_proba` is NOT a true
    probability - it is a model-internal score that needs calibration before
    any probability-based decision threshold is meaningful.

    We use a TIME-AWARE inner CV (TimeSeriesSplit with embargo) inside
    CalibratedClassifierCV, otherwise it falls back to random shuffling which
    violates time order.

    Returns the calibrated estimator already fit on X_train, y_train.
    """
    try:
        from . import config
        method = getattr(config, "CALIBRATION_METHOD", "sigmoid")
        cv_folds = int(getattr(config, "CALIBRATION_CV_FOLDS", 3))
    except Exception:
        method = "sigmoid"
        cv_folds = 3

    # Need at least cv_folds + 1 samples per fold; bail out if dataset too small.
    if len(X_train) < max(40, cv_folds * 10):
        logger.warning(
            f"Skipping calibration - train set too small ({len(X_train)} rows)."
        )
        return best_estimator

    try:
        inner_cv = TimeSeriesSplit(n_splits=cv_folds, gap=horizon)
    except TypeError:
        inner_cv = TimeSeriesSplit(n_splits=cv_folds)

    # `estimator=` is the modern sklearn arg (>=1.2). `base_estimator=` is
    # legacy. We pass an unfitted clone so CalibratedClassifierCV refits it
    # cleanly in each fold.
    base = clone(best_estimator)
    try:
        calibrated = CalibratedClassifierCV(
            estimator=base, method=method, cv=inner_cv,
        )
    except TypeError:
        # Older sklearn used base_estimator=
        calibrated = CalibratedClassifierCV(
            base_estimator=base, method=method, cv=inner_cv,  # type: ignore[arg-type]
        )

    calibrated.fit(X_train, y_train)
    logger.info(
        f"Classifier wrapped in {method} calibration "
        f"({cv_folds}-fold time-series CV, gap={horizon})."
    )
    return calibrated

def _time_split_with_embargo(X, y, test_fraction=0.2, embargo=20):
    """
    Chronological train/test split that drops an embargo zone between train
    and test to prevent label leakage with overlapping forward-return targets.

    If the target at row `t` is `Close[t+H] / Close[t] - 1`, then rows in
    `[len(X) * (1 - test_fraction) - H, len(X) * (1 - test_fraction))` share
    label information with the test set's first rows. We carve out an
    `embargo` (>= H) row gap and discard it from both sides.

    Returns (X_train, X_test, y_train, y_test). Either side may be empty if
    inputs are too small; the caller must handle that.
    """
    n = len(X)
    if n == 0:
        return X.iloc[:0], X.iloc[:0], y.iloc[:0], y.iloc[:0]

    test_size = max(1, int(n * test_fraction))
    test_start = max(0, n - test_size)
    train_end = max(0, test_start - max(0, embargo))

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]
    X_test = X.iloc[test_start:]
    y_test = y.iloc[test_start:]
    return X_train, X_test, y_train, y_test

class TradingModelManager:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        os.makedirs(models_dir, exist_ok=True)

        # Model containers
        self.return_models = {}  # For return prediction
        self.regime_models = {}  # For regime classification
        self.scalers = {}        # For feature scaling
        self.selected_features = {}  # feature names per model_key

        # Latest train/test metrics captured during training, keyed by
        # model_key ("RELIANCE_xgboost_return"). Useful for diagnostics
        # and downstream reporting.
        self.metrics = {}

    def prepare_features_targets(self, df, target_type='return', horizon=20):
        """
        Prepare features and targets for modeling.
        target_type: 'return' or 'regime'
        horizon: prediction horizon in days (for return targets)

        Honors the OOS lockbox window configured in `config.OOS_LOCKBOX_START`
        / `OOS_LOCKBOX_END`. Any rows whose index falls inside that window
        are DROPPED before training. This is enforced here (rather than at
        the call site) so it's impossible to accidentally train on the
        locked window through any other code path.
        """
        if df is None or df.empty:
            logger.warning("Empty dataframe provided")
            return None, None

        # Make a copy to avoid modifying original
        data = df.copy()

        # Enforce the OOS lockbox if configured. early so that
        # downstream embargo/CV splits never even see the locked rows.
        try:
            from . import config as cfg
            lb_start = getattr(cfg, "OOS_LOCKBOX_START", None)
            lb_end = getattr(cfg, "OOS_LOCKBOX_END", None)
        except Exception:
            lb_start, lb_end = None, None

        if lb_start and lb_end and isinstance(data.index, pd.DatetimeIndex):
            lb_start_ts = pd.Timestamp(lb_start)
            lb_end_ts = pd.Timestamp(lb_end)
            before = len(data)
            mask = (data.index < lb_start_ts) | (data.index > lb_end_ts)
            data = data.loc[mask]
            removed = before - len(data)
            if removed > 0:
                logger.info(
                    f"OOS lockbox active: dropped {removed} rows in "
                    f"[{lb_start} .. {lb_end}] before feature/target prep."
                )

        exclude_patterns = ['Return_', 'LogReturn_', 'Market_Up_']
        feature_cols = [col for col in data.columns
                       if not any(col.startswith(pattern) or pattern in col for pattern in exclude_patterns)
                       and not col.startswith('Unnamed')]

        X = data[feature_cols].copy()

        # Ensure only numeric columns are used as features
        X = X.select_dtypes(include=[np.number])

        # Drop known synthetic macro columns (FRED fallbacks) and near-zero variance cols
        synthetic_prefixes = ['bond_yield_10y', 'gdp_growth']
        low_var_cols = X.columns[X.std() < 1e-6]
        drop_cols = set(low_var_cols)
        for prefix in synthetic_prefixes:
            drop_cols.update([c for c in X.columns if c.startswith(prefix)])
        if drop_cols:
            X = X.drop(columns=list(drop_cols), errors='ignore')
            logger.info(f"Dropped {len(drop_cols)} low-quality columns")

        # Drop columns that are >90% NaN (typically rolling indicators at start)
        sparse_cols = X.columns[X.isna().mean() > 0.9]
        if len(sparse_cols) > 0:
            X = X.drop(columns=sparse_cols)

        # Forward-fill then fill remaining NaNs with 0
        X = X.ffill().bfill().fillna(0)

        # Handle target based on type
        if target_type == 'return':
            target_col = f'Return_{horizon}d'
            if target_col not in data.columns:
                logger.error(f"Target column {target_col} not found in dataframe")
                return None, None

            try:
                from . import config
                use_classification = getattr(config, "USE_PRECISION_CLASSIFIER", False)
                friction = getattr(config, "ROUND_TRIP_FRICTION", 0.005)
            except Exception:
                use_classification = False
                friction = 0.005

            if use_classification:
                y = (data[target_col] > friction).astype(int)
                logger.info(f"Target formulated as binary classification: Return_{horizon}d > {friction:.2%} (Positives: {y.sum()}/{len(y)})")
            else:
                y = data[target_col].copy()
        elif target_type == 'regime':
            target_col = f'Market_Up_{horizon}d'
            if target_col not in data.columns:
                logger.error(f"Target column {target_col} not found in dataframe")
                return None, None
            y = data[target_col].copy()
        else:
            logger.error(f"Unknown target_type: {target_type}")
            return None, None

        # Remove rows with NaN in features or target
        valid_idx = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[valid_idx]
        y = y[valid_idx]

        if len(X) == 0:
            logger.warning("No valid samples after removing NaN values")
            return None, None

        return X, y

    def train_return_model(
        self, X, y, model_type='xgboost', symbol="GENERAL",
        horizon=20, test_fraction=0.2,
    ):
        """
        Train a return-prediction model with proper time-series discipline.

        Pipeline:
            1. Chronological train/test split with embargo gap = `horizon`
               days to prevent label leakage from overlapping forward returns.
            2. GridSearchCV on the TRAIN portion only, using TimeSeriesSplit
               with `gap=horizon` for the same reason inside CV.
            3. Refit the best estimator on the full TRAIN set.
            4. Report metrics on the HELD-OUT TEST set (these are the OOS
               numbers - do not look at training-set metrics for performance).
            5. Optionally refit on (train+test) for production use; if so we
               log clearly that the reported metrics still reflect the OOS
               evaluation from step 4.

        model_type: 'xgboost', 'random_forest', or 'decision_tree'.
        horizon:    forward-return horizon in days, used as the embargo gap.
        test_fraction: portion of rows held out chronologically as OOS test.
        """
        try:
            from . import config
            use_classification = getattr(config, "USE_PRECISION_CLASSIFIER", False)
        except Exception:
            use_classification = False

        logger.info(
            f"Training {model_type} return model for {symbol} "
            f"(classification={use_classification}, horizon={horizon}d)"
        )

        # 1. Time-aware split with embargo.
        X_train, X_test, y_train, y_test = _time_split_with_embargo(
            X, y, test_fraction=test_fraction, embargo=horizon
        )

        if len(X_train) < 50 or len(X_test) < 5:
            logger.warning(
                f"Not enough data after embargo split for {symbol}/{model_type} "
                f"(train={len(X_train)}, test={len(X_test)}). "
                f"Skipping model training."
            )
            return None

        # Feature selection on train only
        selected = self.select_features(X_train, y_train, n_top=30)
        self.selected_features[f"{symbol}_{model_type}_return"] = selected
        X_train = X_train[selected]
        X_test = X_test[selected]
        X = X[selected]

        # 2. Inner CV with same embargo gap (sklearn >= 0.24 supports `gap=`).
        try:
            tscv = TimeSeriesSplit(n_splits=5, gap=horizon)
        except TypeError:
            # Older sklearn - no gap param. Best we can do is fewer splits.
            logger.warning("sklearn TimeSeriesSplit lacks `gap=` parameter; CV may leak.")
            tscv = TimeSeriesSplit(n_splits=5)

        param_grid, base_model, scoring = self._return_model_factory(
            model_type, y_train, use_classification
        )
        if base_model is None:
            logger.error(f"Unknown model_type: {model_type}")
            return None

        grid_search = GridSearchCV(
            base_model, param_grid, cv=tscv, scoring=scoring, n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        logger.info(f"Best {model_type} params: {grid_search.best_params_}")

        # 3. For classification, wrap the best estimator in a calibrator so
        # `predict_proba` outputs become meaningful probabilities. We then
        # measure OOS metrics on the CALIBRATED model - that's what production
        # actually uses.
        try:
            from . import config
            do_calibrate = (
                use_classification
                and getattr(config, "CALIBRATE_PROBABILITIES", True)
            )
        except Exception:
            do_calibrate = use_classification

        if do_calibrate:
            eval_model = _calibrate_classifier(
                best_model, X_train, y_train, horizon=horizon
            )
        else:
            eval_model = best_model

        # 4. Predictions on train (in-sample sanity check) and held-out test.
        y_train_pred = eval_model.predict(X_train)
        y_test_pred = eval_model.predict(X_test)

        metrics = {
            'model_type': model_type,
            'symbol': symbol,
            'horizon': horizon,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'best_params': grid_search.best_params_,
            'calibrated': bool(do_calibrate),
        }

        if use_classification:
            train_acc = accuracy_score(y_train, y_train_pred)
            test_acc = accuracy_score(y_test, y_test_pred)
            logger.info(
                f"[{symbol} {model_type}] classifier accuracy  "
                f"IS train: {train_acc:.4f}  |  OOS test: {test_acc:.4f}  "
                f"(calibrated={do_calibrate})"
            )
            logger.info(
                f"OOS classification report:\n"
                f"{classification_report(y_test, y_test_pred, zero_division=0)}"
            )
            metrics.update({
                'train_accuracy': float(train_acc),
                'test_accuracy_oos': float(test_acc),
            })
        else:
            train_mse = mean_squared_error(y_train, y_train_pred)
            test_mse = mean_squared_error(y_test, y_test_pred)
            logger.info(
                f"[{symbol} {model_type}] regression MSE  "
                f"IS train: {train_mse:.6f}  |  OOS test: {test_mse:.6f}"
            )
            metrics.update({
                'train_mse': float(train_mse),
                'test_mse_oos': float(test_mse),
            })

        # 5. Final refit on ALL available data (train + embargo + test). For
        # classifiers this means refitting calibration as well, since the
        # underlying base estimator is refit on more data. The OOS metrics
        # above remain the honest performance estimate.
        if do_calibrate:
            final_model = _calibrate_classifier(best_model, X, y, horizon=horizon)
        else:
            # Refit the chosen (uncalibrated) estimator on the full data.
            final_model = clone(best_model)
            final_model.fit(X, y)

        model_key = f"{symbol}_{model_type}_return"
        self.return_models[model_key] = final_model
        self.metrics[model_key] = metrics
        return final_model

    def select_features(self, X, y, n_top=30):
        """Keep top-n features by XGBoost importance."""
        if X.shape[1] <= n_top:
            return list(X.columns)
        try:
            import xgboost as xgb
            model = xgb.XGBRegressor(n_estimators=50, max_depth=4, learning_rate=0.1, n_jobs=-1, random_state=42)
            model.fit(X, y)
            imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
            selected = imp.head(n_top).index.tolist()
            logger.info(f"Selected {len(selected)} / {X.shape[1]} features")
            return selected
        except Exception:
            return list(X.columns)

    # ------------------------------------------------------------------ #
    # Pooled multi-stock training.
    # ------------------------------------------------------------------ #

    def prepare_pooled_data(self, features_dict, target_type='return', horizon=20):
        """
        Combine per-stock feature DataFrames into a single pooled dataset
        with symbol one-hot encoded.

        Returns (X, y, symbol_cols) where symbol_cols is the list of
        one-hot symbol columns so predictions can be split back per stock.
        """
        frames = []
        for symbol, df in features_dict.items():
            X_sym, y_sym = self.prepare_features_targets(df, target_type=target_type, horizon=horizon)
            if X_sym is None or y_sym is None:
                continue
            X_sym = X_sym.copy()
            X_sym['symbol'] = symbol
            X_sym['__target__'] = y_sym
            frames.append(X_sym)

        if not frames:
            logger.warning("No valid pooled data")
            return None, None, None

        pooled = pd.concat(frames)
        # One-hot encode symbol
        symbol_dummies = pd.get_dummies(pooled['symbol'], prefix='sym')
        symbol_cols = list(symbol_dummies.columns)
        pooled = pd.concat([pooled.drop(columns=['symbol']), symbol_dummies], axis=1)

        y = pooled['__target__']
        X = pooled.drop(columns=['__target__'])
        return X, y, symbol_cols

    def train_pooled_return_model(self, X, y, model_type='xgboost', horizon=20):
        """
        Train a single return-prediction model on pooled multi-stock data.
        """
        logger.info(f"Training pooled {model_type} model on {len(X)} samples, {X.shape[1]} features")

        # Feature selection
        selected = self.select_features(X, y, n_top=40)
        X = X[selected]
        self.selected_features['pooled_return'] = selected

        # Train/test split (chronological)
        try:
            from . import config
            use_classification = getattr(config, "USE_PRECISION_CLASSIFIER", False)
        except Exception:
            use_classification = False

        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        param_grid, base, scoring = self._return_model_factory(model_type, y_train, use_classification)
        if base is None:
            logger.error(f"Unknown model_type: {model_type}")
            return None

        if use_classification:
            # Classification path
            from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
            inner_cv = TimeSeriesSplit(n_splits=5)
            grid = GridSearchCV(base, param_grid, cv=inner_cv, scoring=scoring, n_jobs=-1)
            grid.fit(X_train, y_train)
            best = grid.best_estimator_
            y_pred = best.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            logger.info(f"[pooled] classifier accuracy OOS: {acc:.4f}")
        else:
            # Regression path
            from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
            inner_cv = TimeSeriesSplit(n_splits=5)
            grid = GridSearchCV(base, param_grid, cv=inner_cv, scoring=scoring, n_jobs=-1)
            grid.fit(X_train, y_train)
            best = grid.best_estimator_
            y_pred = best.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            logger.info(f"[pooled] regression MSE OOS: {mse:.6f}")

        # Refit on all data
        final = clone(best)
        final.fit(X, y)
        self.return_models['pooled_return'] = final
        return final

    def _return_model_factory(self, model_type, y_train, use_classification):
        """
        Build the base estimator + param grid + scoring metric for the
        requested model type and task (classification or regression).

        Returns (param_grid, base_model, scoring_str). Returns (None, None, None)
        if model_type is unknown.
        """
        if use_classification:
            if model_type == 'xgboost':
                neg = (y_train == 0).sum()
                pos = (y_train == 1).sum()
                scale_pos = (neg / pos) if pos > 0 else 1.0
                base = xgb.XGBClassifier(
                    n_estimators=100, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    objective='binary:logistic',
                    scale_pos_weight=scale_pos, random_state=42,
                )
                grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [4, 6],
                    'learning_rate': [0.05, 0.1],
                }
                return grid, base, 'precision'
            if model_type == 'random_forest':
                base = RandomForestClassifier(
                    n_estimators=100, max_depth=10, min_samples_split=5,
                    min_samples_leaf=2, class_weight='balanced',
                    random_state=42, n_jobs=-1,
                )
                grid = {
                    'n_estimators': [50, 100],
                    'max_depth': [8, 10],
                    'min_samples_split': [2, 5],
                }
                return grid, base, 'precision'
            if model_type == 'decision_tree':
                base = DecisionTreeClassifier(
                    max_depth=10, min_samples_split=5, min_samples_leaf=2,
                    class_weight='balanced', random_state=42,
                )
                grid = {
                    'max_depth': [5, 10, 15, 20],
                    'min_samples_split': [2, 5, 10],
                }
                return grid, base, 'precision'
            return None, None, None

        # Regression branch.
        if model_type == 'xgboost':
            base = xgb.XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                objective='reg:squarederror', random_state=42,
            )
            grid = {
                'n_estimators': [50, 100],
                'max_depth': [4, 6],
                'learning_rate': [0.05, 0.1],
            }
            return grid, base, 'neg_mean_squared_error'
        if model_type == 'random_forest':
            base = RandomForestRegressor(
                n_estimators=100, max_depth=10, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1,
            )
            grid = {
                'n_estimators': [50, 100],
                'max_depth': [8, 10],
                'min_samples_split': [2, 5],
            }
            return grid, base, 'neg_mean_squared_error'
        if model_type == 'decision_tree':
            base = DecisionTreeRegressor(
                max_depth=10, min_samples_split=5, min_samples_leaf=2,
                random_state=42,
            )
            grid = {
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5],
            }
            return grid, base, 'neg_mean_squared_error'
        return None, None, None

    def train_regime_model(
        self, X, y, model_type='xgboost', symbol="GENERAL",
        horizon=20, test_fraction=0.2,
    ):
        """
        Train a regime-classification model with the same time-series
        discipline as `train_return_model`: embargoed train/test split,
        embargo-aware CV, OOS metrics reported on the held-out test set.
        """
        logger.info(
            f"Training {model_type} regime model for {symbol} "
            f"(horizon={horizon}d)"
        )

        X_train, X_test, y_train, y_test = _time_split_with_embargo(
            X, y, test_fraction=test_fraction, embargo=horizon
        )
        if len(X_train) < 50 or len(X_test) < 5:
            logger.warning(
                f"Not enough data after embargo split for regime model "
                f"({symbol}/{model_type}). Skipping."
            )
            return None

        selected = self.select_features(X_train, y_train, n_top=30)
        self.selected_features[f"{symbol}_{model_type}_regime"] = selected
        X_train = X_train[selected]
        X_test = X_test[selected]
        X = X[selected]

        try:
            tscv = TimeSeriesSplit(n_splits=5, gap=horizon)
        except TypeError:
            tscv = TimeSeriesSplit(n_splits=5)

        scaler = None
        X_train_fit = X_train
        X_test_fit = X_test
        X_all_fit = X

        if model_type == 'xgboost':
            base = xgb.XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                objective='binary:logistic', random_state=42,
            )
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [4, 6],
                'learning_rate': [0.05, 0.1],
            }
        elif model_type == 'random_forest':
            base = RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_split=5,
                min_samples_leaf=2, random_state=42, n_jobs=-1,
            )
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [8, 10],
                'min_samples_split': [2, 5],
            }
        elif model_type == 'logistic_regression':
            # Scaler fit on TRAIN only to avoid leakage of test statistics.
            scaler = StandardScaler()
            X_train_fit = scaler.fit_transform(X_train)
            X_test_fit = scaler.transform(X_test)
            X_all_fit = scaler.transform(X)
            base = LogisticRegression(random_state=42, max_iter=1000)
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear'],
            }
        else:
            logger.error(f"Unknown model_type: {model_type}")
            return None

        grid_search = GridSearchCV(
            base, param_grid, cv=tscv, scoring='accuracy', n_jobs=-1
        )
        grid_search.fit(X_train_fit, y_train)
        best_model = grid_search.best_estimator_
        logger.info(f"Best {model_type} params: {grid_search.best_params_}")

        y_train_pred = best_model.predict(X_train_fit)
        y_test_pred = best_model.predict(X_test_fit)
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        logger.info(
            f"[{symbol} {model_type}] regime accuracy  "
            f"IS train: {train_acc:.4f}  |  OOS test: {test_acc:.4f}"
        )
        logger.info(
            f"OOS classification report:\n"
            f"{classification_report(y_test, y_test_pred, zero_division=0)}"
        )

        # Refit on all data for production model.
        final_model = grid_search.best_estimator_
        final_model.fit(X_all_fit, y)

        model_key = f"{symbol}_{model_type}_regime"
        self.regime_models[model_key] = final_model
        if scaler is not None:
            self.scalers[f"{symbol}_{model_type}_regime_scaler"] = scaler

        self.metrics[model_key] = {
            'model_type': model_type,
            'symbol': symbol,
            'horizon': horizon,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'best_params': grid_search.best_params_,
            'train_accuracy': float(train_acc),
            'test_accuracy_oos': float(test_acc),
        }
        return final_model

    def predict_return(self, X, model_type='xgboost', symbol="GENERAL"):
        """
        Make return predictions using trained model.
        """
        model_key = f"{symbol}_{model_type}_return"
        if model_key not in self.return_models:
            logger.error(f"Model {model_key} not found")
            return None

        model = self.return_models[model_key]

        try:
            from . import config
            use_classification = getattr(config, "USE_PRECISION_CLASSIFIER", False)
        except Exception:
            use_classification = False

        if use_classification:
            # Predict probability of the positive class (return > friction)
            return model.predict_proba(X)[:, 1]
        else:
            return model.predict(X)

    def predict_regime(self, X, model_type='xgboost', symbol="GENERAL"):
        """
        Make regime predictions using trained model.
        """
        model_key = f"{symbol}_{model_type}_regime"
        if model_key not in self.regime_models:
            logger.error(f"Model {model_key} not found")
            return None

        model = self.regime_models[model_key]

        # Handle scaling for logistic regression
        if model_type == 'logistic_regression':
            scaler_key = f"{symbol}_{model_type}_regime_scaler"
            if scaler_key in self.scalers:
                X = self.scalers[scaler_key].transform(X)
            else:
                logger.warning(f"Scaler {scaler_key} not found, using unscaled features")

        return model.predict(X)

    def save_models(self, symbol="GENERAL"):
        """
        Save trained models to disk.
        """
        # Save return models
        for model_key, model in self.return_models.items():
            if symbol in model_key or symbol == "GENERAL":
                file_path = os.path.join(self.models_dir, f"{model_key}.joblib")
                joblib.dump(model, file_path)
                logger.info(f"Saved model {model_key} to {file_path}")

        # Save regime models
        for model_key, model in self.regime_models.items():
            if symbol in model_key or symbol == "GENERAL":
                file_path = os.path.join(self.models_dir, f"{model_key}.joblib")
                joblib.dump(model, file_path)
                logger.info(f"Saved model {model_key} to {file_path}")

        # Save scalers
        for scaler_key, scaler in self.scalers.items():
            if symbol in scaler_key or symbol == "GENERAL":
                file_path = os.path.join(self.models_dir, f"{scaler_key}.joblib")
                joblib.dump(scaler, file_path)
                logger.info(f"Saved scaler {scaler_key} to {file_path}")

    def load_models(self, symbol="GENERAL"):
        """
        Load trained models from disk.
        """
        import glob

        # Load return models
        model_files = glob.glob(os.path.join(self.models_dir, f"*{symbol}*_return*.joblib"))
        for file_path in model_files:
            model_key = os.path.basename(file_path).replace('.joblib', '')
            self.return_models[model_key] = joblib.load(file_path)
            logger.info(f"Loaded model {model_key} from {file_path}")

        # Load regime models
        model_files = glob.glob(os.path.join(self.models_dir, f"*{symbol}*_regime*.joblib"))
        for file_path in model_files:
            model_key = os.path.basename(file_path).replace('.joblib', '')
            self.regime_models[model_key] = joblib.load(file_path)
            logger.info(f"Loaded model {model_key} from {file_path}")

        # Load scalers
        scaler_files = glob.glob(os.path.join(self.models_dir, f"*{symbol}*_scaler*.joblib"))
        for file_path in scaler_files:
            scaler_key = os.path.basename(file_path).replace('.joblib', '')
            self.scalers[scaler_key] = joblib.load(file_path)
            logger.info(f"Loaded scaler {scaler_key} from {file_path}")

def train_models_for_symbol(symbol_df, symbol_name, horizons=None):
    """
     to train models for a single symbol across one or
    more forward-return horizons. Each horizon is passed through to the
    embargo gap used by `train_return_model` / `train_regime_model`, so the
    train/test split avoids label leakage from overlapping forward returns.
    """
    if horizons is None:
        horizons = [5, 10, 20]
    model_manager = TradingModelManager()

    for horizon in horizons:
        logger.info(f"Training models for {symbol_name} with {horizon}-day horizon")

        X_ret, y_ret = model_manager.prepare_features_targets(
            symbol_df, target_type='return', horizon=horizon
        )
        if X_ret is not None and y_ret is not None:
            for mt in ('xgboost', 'random_forest', 'decision_tree'):
                model_manager.train_return_model(
                    X_ret, y_ret, mt, symbol_name, horizon=horizon
                )

        X_reg, y_reg = model_manager.prepare_features_targets(
            symbol_df, target_type='regime', horizon=horizon
        )
        if X_reg is not None and y_reg is not None:
            for mt in ('xgboost', 'random_forest', 'logistic_regression'):
                model_manager.train_regime_model(
                    X_reg, y_reg, mt, symbol_name, horizon=horizon
                )

    model_manager.save_models(symbol_name)
    return model_manager

if __name__ == "__main__":
    # you'd load engineered features and call train_models_for_symbol
    logger.info("ML models module ready for use.")
