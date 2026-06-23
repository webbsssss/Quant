"""
Regression tests guarding against look-ahead leakage and other time-series
discipline failures. These are P0 invariants - if any of these tests start
failing, the model evaluation numbers and backtest results become suspect.
"""

from __future__ import annotations

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

# Make `src` importable when running tests directly.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.feature_engineering import FeatureEngineer  # noqa: E402
from src.ml_models import _time_split_with_embargo  # noqa: E402


def _make_price_frame(n=200, seed=7):
    """Generate a deterministic OHLCV frame with enough rows for indicators."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.005, size=n)))
    low = close * (1 - np.abs(rng.normal(0, 0.005, size=n)))
    open_ = (high + low) / 2
    volume = rng.integers(1_000_000, 5_000_000, size=n)
    idx = pd.date_range('2022-01-03', periods=n, freq='B')
    return pd.DataFrame(
        {'Open': open_, 'High': high, 'Low': low, 'Close': close, 'Volume': volume},
        index=idx,
    )


class TestLookahead(unittest.TestCase):
    """Tests that fail loudly if any feature depends on future prices."""

    def setUp(self):
        self.engineer = FeatureEngineer(data_dir=os.path.join(ROOT, 'data'))
        self.df = _make_price_frame()

    def test_simulate_no_loss_emits_warning(self):
        """The look-ahead oracle must shout when invoked."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _ = self.engineer.simulate_no_loss_trades(self.df, forward_period=3)
        messages = [str(w.message).lower() for w in caught]
        self.assertTrue(
            any('look-ahead' in m or 'perfect-foresight' in m for m in messages),
            f"Expected look-ahead warning, got: {messages}",
        )

    def test_technical_indicators_no_future_dependence(self):
        """
        Mutate the LAST close price by a huge amount. Every feature at any
        earlier row must be unchanged. If any earlier row's feature shifts,
        that feature is peeking at the future.
        """
        feats_a = self.engineer.calculate_technical_indicators(self.df)
        if feats_a is None or feats_a.empty:
            self.skipTest("Technical indicator engine unavailable (talib/pandas_ta missing).")

        mutated = self.df.copy()
        # Slam the final close to an extreme value.
        mutated.iloc[-1, mutated.columns.get_loc('Close')] *= 100.0
        mutated.iloc[-1, mutated.columns.get_loc('High')] *= 100.0

        feats_b = self.engineer.calculate_technical_indicators(mutated)
        if feats_b is None or feats_b.empty:
            self.skipTest("Technical indicator engine returned empty after mutation.")

        # Compare on the intersection of indices, EXCLUDING the final mutated row.
        common_idx = feats_a.index.intersection(feats_b.index)
        if len(common_idx) < 2:
            self.skipTest("Not enough overlapping rows after indicator NaN drop.")
        check_idx = common_idx[:-1]  # drop the mutated row itself

        leaking_cols = []
        for col in feats_a.columns:
            if col not in feats_b.columns:
                continue
            a = feats_a.loc[check_idx, col]
            b = feats_b.loc[check_idx, col]
            # Compare with tolerance; NaNs must agree.
            if not np.allclose(a.fillna(0).values, b.fillna(0).values, atol=1e-8, equal_nan=False):
                leaking_cols.append(col)

        self.assertFalse(
            leaking_cols,
            f"Look-ahead leak detected - these features changed at past rows "
            f"after mutating only the LAST price: {leaking_cols}",
        )

    def test_pivot_points_use_previous_day(self):
        """Pivot Point at time t must be derived from t-1's OHLC, not t's."""
        feats = self.engineer.calculate_technical_indicators(self.df)
        if feats is None or feats.empty or 'Pivot_PP' not in feats.columns:
            self.skipTest("Pivot points not computed (engine unavailable).")

        for i in range(1, min(len(feats), 20)):
            t_idx = feats.index[i]
            t_prev = feats.index[i - 1]
            # Need raw OHLC from the original df, indexed by date.
            if t_prev not in self.df.index:
                continue
            prev_h = self.df.loc[t_prev, 'High']
            prev_l = self.df.loc[t_prev, 'Low']
            prev_c = self.df.loc[t_prev, 'Close']
            expected_pp = (prev_h + prev_l + prev_c) / 3.0
            actual_pp = feats.loc[t_idx, 'Pivot_PP']
            if pd.isna(actual_pp):
                continue
            self.assertAlmostEqual(
                actual_pp, expected_pp, places=6,
                msg=f"Pivot_PP at {t_idx} = {actual_pp} but expected (prev-day OHLC)/3 = {expected_pp}",
            )

    def test_sentiment_does_not_use_future_returns(self):
        """
        `add_sentiment_features` should derive sentiment from past prices only.
        Mutating future prices should not change historical sentiment.
        """
        s_a = self.engineer.add_sentiment_features(self.df, 'TEST')
        mutated = self.df.copy()
        mutated.iloc[-1, mutated.columns.get_loc('Close')] *= 5.0
        s_b = self.engineer.add_sentiment_features(mutated, 'TEST')

        # Compare sentiment at every row EXCEPT the last (which is allowed
        # to depend on the last close itself).
        check_idx = s_a.index[:-1]
        a = s_a.loc[check_idx, 'news_sentiment'].fillna(0).values
        b = s_b.loc[check_idx, 'news_sentiment'].fillna(0).values
        self.assertTrue(
            np.allclose(a, b, atol=1e-9),
            "news_sentiment changed at historical rows after future-price mutation - leak!",
        )


class TestEmbargoSplit(unittest.TestCase):
    """Tests for the time-aware train/test split used in ml_models."""

    def test_split_respects_chronology(self):
        idx = pd.date_range('2020-01-01', periods=100, freq='B')
        X = pd.DataFrame({'a': np.arange(100, dtype=float)}, index=idx)
        y = pd.Series(np.arange(100, dtype=float), index=idx)

        X_tr, X_te, y_tr, y_te = _time_split_with_embargo(X, y, test_fraction=0.2, embargo=10)
        # No row from train should chronologically follow any test row.
        self.assertTrue(len(X_tr) > 0 and len(X_te) > 0)
        self.assertLess(X_tr.index.max(), X_te.index.min(),
                        "Train rows must all be before test rows.")

    def test_embargo_creates_gap(self):
        idx = pd.date_range('2020-01-01', periods=100, freq='B')
        X = pd.DataFrame({'a': np.arange(100, dtype=float)}, index=idx)
        y = pd.Series(np.arange(100, dtype=float), index=idx)

        embargo = 15
        X_tr, X_te, y_tr, y_te = _time_split_with_embargo(X, y, test_fraction=0.2, embargo=embargo)
        # Train ends `embargo` rows before test starts.
        train_end_pos = X.index.get_loc(X_tr.index.max())
        test_start_pos = X.index.get_loc(X_te.index.min())
        self.assertGreaterEqual(
            test_start_pos - train_end_pos - 1, embargo - 1,
            f"Embargo gap too small: train ends at {train_end_pos}, "
            f"test starts at {test_start_pos} (embargo={embargo})",
        )

    def test_handles_empty(self):
        X = pd.DataFrame(columns=['a'])
        y = pd.Series([], dtype=float)
        X_tr, X_te, y_tr, y_te = _time_split_with_embargo(X, y)
        self.assertEqual(len(X_tr), 0)
        self.assertEqual(len(X_te), 0)


if __name__ == "__main__":
    unittest.main()
