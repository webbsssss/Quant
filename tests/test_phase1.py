"""
Phase 1 regression tests: calibration wrapper, walk-forward harness, OOS
lockbox enforcement.

These tests use synthetic data so they run in <30s and require no internet
or yfinance.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

# Make `src` importable when running tests directly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import config as cfg
from src.ml_models import (  # noqa: E402
    TradingModelManager,
    _calibrate_classifier,
    _time_split_with_embargo,
)
from src.walk_forward import (  # noqa: E402
    WalkForwardBacktest,
    WalkForwardConfig,
)
from xgboost import XGBClassifier  # noqa: E402


def _synthetic_features_frame(n=400, seed=11):
    """
    Build a features DataFrame with a 5d forward-return target column,
    shaped exactly like what FeatureEngineer would produce. We bake a
    weak but real signal into the target so models can actually learn
    something and tests stay deterministic.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    f1 = rng.normal(0, 1, n)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    # Weak signal: future return correlates with current f1 and f2.
    forward_return = 0.4 * f1 + 0.2 * f2 + rng.normal(0, 1.0, n)
    forward_return /= 100.0  # scale to realistic return magnitudes

    df = pd.DataFrame(
        {
            "feature_1": f1,
            "feature_2": f2,
            "feature_3": f3,
            "Return_5d": forward_return,
            "Return_10d": forward_return * 1.3,
            "Return_20d": forward_return * 1.6,
            "Market_Up_20d": (forward_return > 0).astype(int),
        },
        index=idx,
    )
    return df


class TestCalibration(unittest.TestCase):
    """Calibrated classifier outputs must be valid probabilities."""

    def test_calibration_produces_valid_probabilities(self):
        rng = np.random.default_rng(0)
        n = 300
        X = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, n),
                "f2": rng.normal(0, 1, n),
            },
            index=pd.date_range("2021-01-01", periods=n, freq="B"),
        )
        # Signal: label = (f1 > 0)
        y = (X["f1"] > 0).astype(int)

        base = XGBClassifier(
            n_estimators=30, max_depth=3, learning_rate=0.2,
            objective="binary:logistic", random_state=0,
            tree_method="hist", verbosity=0,
        )
        base.fit(X, y)

        calibrated = _calibrate_classifier(base, X, y, horizon=5)
        self.assertTrue(hasattr(calibrated, "predict_proba"))

        proba = calibrated.predict_proba(X)
        self.assertEqual(proba.shape[1], 2)
        # All probabilities in [0, 1].
        self.assertTrue(np.all(proba >= 0.0))
        self.assertTrue(np.all(proba <= 1.0))
        # Rows sum to ~1.
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0, atol=1e-6))

    def test_calibration_skips_when_too_few_rows(self):
        """If train set is tiny, calibrator should silently return base."""
        rng = np.random.default_rng(0)
        X = pd.DataFrame(
            {"f1": rng.normal(0, 1, 10)},
            index=pd.date_range("2021-01-01", periods=10, freq="B"),
        )
        y = pd.Series([0, 1] * 5, index=X.index)
        base = XGBClassifier(n_estimators=5, max_depth=2, verbosity=0)
        base.fit(X, y)
        result = _calibrate_classifier(base, X, y, horizon=5)
        # Should be the un-calibrated base (small-data fallback path).
        self.assertIs(result, base)


class TestOOSLockbox(unittest.TestCase):
    """When OOS_LOCKBOX_* config dates are set, those rows must be dropped."""

    def setUp(self):
        # Snapshot original config so we can restore after.
        self._orig_start = cfg.OOS_LOCKBOX_START
        self._orig_end = cfg.OOS_LOCKBOX_END

    def tearDown(self):
        cfg.OOS_LOCKBOX_START = self._orig_start
        cfg.OOS_LOCKBOX_END = self._orig_end

    def test_lockbox_drops_window_rows(self):
        df = _synthetic_features_frame(n=300)
        # Lockbox spans roughly the last 50 business days.
        lockbox_start = df.index[-50].strftime("%Y-%m-%d")
        lockbox_end = df.index[-1].strftime("%Y-%m-%d")

        cfg.OOS_LOCKBOX_START = lockbox_start
        cfg.OOS_LOCKBOX_END = lockbox_end

        mm = TradingModelManager()
        X, y = mm.prepare_features_targets(df, target_type="return", horizon=5)
        self.assertIsNotNone(X)
        self.assertIsNotNone(y)
        # No retained row should be inside the lockbox.
        lb_start_ts = pd.Timestamp(lockbox_start)
        lb_end_ts = pd.Timestamp(lockbox_end)
        in_box = X.index[(X.index >= lb_start_ts) & (X.index <= lb_end_ts)]
        self.assertEqual(
            len(in_box), 0,
            f"Lockbox not enforced: {len(in_box)} rows leaked into "
            f"[{lockbox_start} .. {lockbox_end}]",
        )

    def test_lockbox_inactive_when_unset(self):
        cfg.OOS_LOCKBOX_START = None
        cfg.OOS_LOCKBOX_END = None
        df = _synthetic_features_frame(n=200)
        mm = TradingModelManager()
        X, _ = mm.prepare_features_targets(df, target_type="return", horizon=5)
        # We expect roughly len(df) rows minus whatever NaN-cleanup removed.
        self.assertGreater(len(X), 100)


class TestWalkForwardHarness(unittest.TestCase):
    """End-to-end smoke + correctness tests for the walk-forward driver."""

    def test_runs_and_produces_predictions(self):
        features = {"SYNTH": _synthetic_features_frame(n=600)}
        wf_cfg = WalkForwardConfig(
            start_date=pd.Timestamp("2021-06-01"),
            end_date=pd.Timestamp("2022-06-01"),
            rebalance_freq="QS",
            horizon=5,
            embargo=5,
            train_window_days=None,
            model_type="xgboost",
            tune_hyperparams_once=False,
            calibrate=False,
            min_train_rows=80,
        )
        wf = WalkForwardBacktest(features, wf_cfg)
        result = wf.run()

        self.assertIn("SYNTH", result.predictions)
        preds = result.predictions["SYNTH"]
        self.assertGreater(len(preds), 0)
        self.assertIn("prediction", preds.columns)
        # All predictions must fall within the [start, end] window.
        self.assertGreaterEqual(preds.index.min(), pd.Timestamp("2021-06-01"))
        self.assertLessEqual(preds.index.max(), pd.Timestamp("2022-06-01"))

    def test_no_training_data_leaks_into_prediction_window(self):
        """
        The core invariant: every fold's training window must end strictly
        before its prediction window starts (minus the embargo gap).
        """
        features = {"SYNTH": _synthetic_features_frame(n=600)}
        wf_cfg = WalkForwardConfig(
            start_date=pd.Timestamp("2021-06-01"),
            end_date=pd.Timestamp("2022-06-01"),
            rebalance_freq="QS",
            horizon=5,
            embargo=5,
            model_type="xgboost",
            tune_hyperparams_once=False,
            calibrate=False,
            min_train_rows=80,
        )
        wf = WalkForwardBacktest(features, wf_cfg)
        result = wf.run()

        for row in result.fold_metrics:
            train_end = pd.Timestamp(row["train_end"])
            pred_start = pd.Timestamp(row["pred_start"])
            self.assertLess(
                train_end, pred_start,
                f"Look-ahead leak: train ends {train_end} >= pred starts {pred_start}",
            )

    def test_empty_when_no_rebalance_dates(self):
        features = {"SYNTH": _synthetic_features_frame(n=200)}
        wf_cfg = WalkForwardConfig(
            start_date=pd.Timestamp("2021-06-01"),
            end_date=pd.Timestamp("2021-06-02"),  # window too short
            rebalance_freq="QS",
            horizon=5,
            embargo=5,
        )
        wf = WalkForwardBacktest(features, wf_cfg)
        result = wf.run()
        self.assertEqual(result.predictions, {})


if __name__ == "__main__":
    unittest.main()
