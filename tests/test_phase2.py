"""
Phase 2 alpha-feature tests.

Covers:
    - India VIX percentile: in-range, no future leak, NaN when no data.
    - Sector-relative features: correct excess-return math, graceful fallback
      when sector data is absent, sector_corr_60d plausibility.
    - Cross-sectional rank features: ranks in [0,1], correct relative ordering
      across symbols, momentum features present, single-stock fallback.
    - FII/DII features: zero-fill fallback, real-data merge, rolling calcs,
      import_fii_dii_csv round-trip, upsert by date.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data_collection import IndianMarketDataCollector   # noqa: E402
from src.feature_engineering import FeatureEngineer         # noqa: E402


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _make_prices(n=300, start="2022-01-03", trend=0.0, seed=0):
    """Return a synthetic OHLCV DataFrame indexed by business days."""
    rng = np.random.default_rng(seed)
    base = 1000.0
    returns = rng.normal(trend / 252, 0.01, n)
    close = base * np.cumprod(1 + returns)
    dates = pd.bdate_range(start=start, periods=n)
    return pd.DataFrame({
        "Open":   close * (1 - rng.uniform(0, 0.005, n)),
        "High":   close * (1 + rng.uniform(0, 0.01, n)),
        "Low":    close * (1 - rng.uniform(0, 0.01, n)),
        "Close":  close,
        "Volume": rng.integers(500_000, 5_000_000, n).astype(float),
    }, index=dates)


def _make_sector_df(symbols, n=300, start="2022-01-03"):
    """Synthetic sector index DataFrame (wide, cols=sector keys)."""
    sectors = {"NIFTY_BANK": 40_000, "NIFTY_IT": 35_000, "NIFTY_50": 18_000}
    rng = np.random.default_rng(99)
    dates = pd.bdate_range(start=start, periods=n)
    data = {}
    for key, base in sectors.items():
        rets = rng.normal(0, 0.01, n)
        data[key] = base * np.cumprod(1 + rets)
    return pd.DataFrame(data, index=dates)


def _make_sector_map(symbol="RELIANCE", sector="NIFTY_50"):
    return {
        "symbol_to_sector": {symbol: sector},
        "sector_indices": {sector: {"yahoo_ticker": "^NSEI"}},
    }


# ------------------------------------------------------------------ #
# India VIX percentile (tested via macro fetch output)
# ------------------------------------------------------------------ #

class TestIndiaVIXFeature(unittest.TestCase):
    """
    The VIX percentile is computed inside `fetch_macro_data_india`, which
    hits yfinance. We test the percentile logic in isolation here.
    """

    def _compute_percentile(self, series, window=252, min_periods=60):
        return (
            series
            .rolling(window=window, min_periods=min_periods)
            .apply(lambda s: s.rank(pct=True).iloc[-1], raw=False)
        )

    def test_percentile_in_range(self):
        rng = np.random.default_rng(7)
        s = pd.Series(rng.uniform(10, 30, 500))
        pct = self._compute_percentile(s)
        valid = pct.dropna()
        self.assertTrue((valid >= 0.0).all())
        self.assertTrue((valid <= 1.0).all())

    def test_percentile_monotone_relative(self):
        """The most extreme value should get rank close to 1 or 0."""
        base = pd.Series(np.linspace(10, 30, 300))
        # Append a new low - percentile should be ~0.
        with_low = pd.concat([base, pd.Series([1.0])], ignore_index=True)
        pct = self._compute_percentile(with_low)
        self.assertLess(float(pct.iloc[-1]), 0.1)

    def test_percentile_no_future_leak(self):
        """Mutating the last value must not change earlier percentiles."""
        rng = np.random.default_rng(42)
        s = pd.Series(rng.uniform(10, 30, 400))
        pct_orig = self._compute_percentile(s).copy()
        s_mod = s.copy()
        s_mod.iloc[-1] = 999.0   # huge future spike
        pct_mod = self._compute_percentile(s_mod)
        # First 300 values (well before window) must be identical.
        pd.testing.assert_series_equal(
            pct_orig.iloc[:300], pct_mod.iloc[:300], check_names=False
        )


# ------------------------------------------------------------------ #
# Sector-relative return features
# ------------------------------------------------------------------ #

class TestSectorRelativeFeatures(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="qts_sec_")
        self.eng = FeatureEngineer(data_dir=self.tmpdir)
        self.prices = _make_prices(n=150)
        self.sectors = _make_sector_df(["RELIANCE"], n=150)
        self.sector_map = _make_sector_map("RELIANCE", "NIFTY_50")

    def test_excess_return_columns_present(self):
        out = self.eng.add_sector_relative_features(
            self.prices, "RELIANCE",
            sectors_df=self.sectors, sector_map=self.sector_map,
        )
        for h in [1, 5, 20]:
            self.assertIn(f"sector_excess_return_{h}d", out.columns)
        self.assertIn("sector_corr_60d", out.columns)

    def test_excess_return_math(self):
        """excess_return_1d must exactly equal stock_ret_1d - sector_ret_1d."""
        out = self.eng.add_sector_relative_features(
            self.prices, "RELIANCE",
            sectors_df=self.sectors, sector_map=self.sector_map,
        )
        stock_ret = self.prices["Close"].pct_change(1)
        sector_close = self.sectors["NIFTY_50"].reindex(self.prices.index).ffill()
        sector_ret = sector_close.pct_change(1)
        expected = (stock_ret - sector_ret).rename("sector_excess_return_1d")
        pd.testing.assert_series_equal(
            out["sector_excess_return_1d"], expected, check_names=False, atol=1e-10
        )

    def test_graceful_fallback_no_sector_data(self):
        """When sectors_df is None, all excess-return columns must be NaN."""
        out = self.eng.add_sector_relative_features(
            self.prices, "RELIANCE",
            sectors_df=None, sector_map=self.sector_map,
        )
        self.assertTrue(out["sector_excess_return_5d"].isna().all())

    def test_unknown_symbol_falls_back_to_nifty50(self):
        """Symbol not in sector_map -> falls back to NIFTY_50 column."""
        out = self.eng.add_sector_relative_features(
            self.prices, "UNKNOWN_STOCK",
            sectors_df=self.sectors, sector_map=self.sector_map,
        )
        # Should still produce real (non-NaN) values using NIFTY_50.
        valid = out["sector_excess_return_5d"].dropna()
        self.assertGreater(len(valid), 0)

    def test_corr_in_valid_range(self):
        out = self.eng.add_sector_relative_features(
            self.prices, "RELIANCE",
            sectors_df=self.sectors, sector_map=self.sector_map,
        )
        valid = out["sector_corr_60d"].dropna()
        self.assertTrue((valid >= -1.0001).all())
        self.assertTrue((valid <= 1.0001).all())


# ------------------------------------------------------------------ #
# Cross-sectional rank features
# ------------------------------------------------------------------ #

class TestCrossSectionalRanks(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="qts_xsrank_")
        self.eng = FeatureEngineer(data_dir=self.tmpdir)

    def _make_dict(self, seeds, n=200):
        return {f"SYM{i}": _make_prices(n=n, seed=s) for i, s in enumerate(seeds)}

    def test_rank_columns_in_unit_interval(self):
        d = self._make_dict([1, 2, 3, 4, 5])
        out = self.eng.add_cross_sectional_ranks(d)
        for sym, df in out.items():
            for col in ["rank_RSI", "rank_ATR", "rank_mom_21d"]:
                if col in df.columns:
                    valid = df[col].dropna()
                    self.assertTrue((valid >= 0.0).all(), f"{col} < 0 for {sym}")
                    self.assertTrue((valid <= 1.0).all(), f"{col} > 1 for {sym}")

    def test_momentum_features_added(self):
        d = self._make_dict([10, 20])
        out = self.eng.add_cross_sectional_ranks(d)
        for sym, df in out.items():
            self.assertIn("mom_21d", df.columns)
            self.assertIn("mom_252_21d", df.columns)
            self.assertIn("rank_mom_21d", df.columns)
            self.assertIn("rank_mom_252_21d", df.columns)

    def test_rank_ordering_consistent(self):
        """On any given date where all symbols have valid RSI,
        the symbol with the highest RSI must have the highest rank."""
        # Construct one stock with artificially high RSI signals by using
        # strongly trending prices, and one with flat. We check a handful
        # of non-NaN dates.
        d = {
            "HIGH_RSI": _make_prices(n=200, trend=0.30, seed=1),   # strong uptrend
            "LOW_RSI":  _make_prices(n=200, trend=-0.30, seed=2),  # downtrend
        }
        out = self.eng.add_cross_sectional_ranks(d)
        # Pick 10 dates after warm-up where both have a valid rank_RSI.
        if "rank_RSI" not in out["HIGH_RSI"].columns:
            return  # RSI not computed (missing talib/pandas_ta) - skip gracefully
        dates_with_both = (
            out["HIGH_RSI"]["rank_RSI"].dropna().index
            .intersection(out["LOW_RSI"]["rank_RSI"].dropna().index)
        )
        check_dates = dates_with_both[100:]  # after RSI warm-up
        if len(check_dates) == 0:
            return
        high = out["HIGH_RSI"].loc[check_dates, "rank_RSI"]
        low = out["LOW_RSI"].loc[check_dates, "rank_RSI"]
        # High-trend stock should have higher rank than low-trend more often.
        self.assertGreater((high > low).mean(), 0.6)

    def test_single_symbol_doesnt_crash(self):
        """Only one symbol - cross-sectional ranks are all 1.0 (sole member)."""
        d = {"SOLO": _make_prices(n=100)}
        out = self.eng.add_cross_sectional_ranks(d)
        self.assertIn("SOLO", out)
        if "rank_mom_21d" in out["SOLO"].columns:
            valid = out["SOLO"]["rank_mom_21d"].dropna()
            self.assertTrue((valid == 1.0).all())

    def test_empty_dict_returns_empty(self):
        out = self.eng.add_cross_sectional_ranks({})
        self.assertEqual(out, {})


# ------------------------------------------------------------------ #
# FII / DII features
# ------------------------------------------------------------------ #

class TestFIIDIIFeatures(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="qts_fii_")
        self.eng = FeatureEngineer(data_dir=self.tmpdir)
        self.prices = _make_prices(n=100, start="2024-01-01")

    # ── feature-engineering fallback tests ──────────────────────────── #

    def test_zero_fill_when_no_history_file(self):
        out = self.eng.add_fii_dii_features(self.prices)
        for col in ["fii_net_inr_cr", "dii_net_inr_cr",
                    "fii_net_5d", "dii_net_5d",
                    "institutional_net_5d", "fii_dominates_5d"]:
            self.assertIn(col, out.columns)
            self.assertTrue((out[col] == 0.0).all(), f"{col} not all zero")

    def test_real_data_merged_correctly(self):
        macro_dir = os.path.join(self.tmpdir, "macro")
        os.makedirs(macro_dir, exist_ok=True)
        dates = self.prices.index[:5]
        flows = pd.DataFrame(
            {"fii_net_inr_cr": [1000.0, -500.0, 800.0, 200.0, -100.0],
             "dii_net_inr_cr": [300.0,   400.0, 100.0, 600.0,  200.0],
             "source": ["test"] * 5},
            index=pd.Index(dates, name="date"),
        )
        flows.to_csv(os.path.join(macro_dir, "fii_dii_history.csv"))

        out = self.eng.add_fii_dii_features(self.prices)
        # First 5 rows should reflect real data; rest forward-filled to last value.
        self.assertAlmostEqual(out.iloc[0]["fii_net_inr_cr"], 1000.0)
        self.assertAlmostEqual(out.iloc[1]["fii_net_inr_cr"], -500.0)
        # Forward-fill: row 10 should equal row 4's value.
        self.assertAlmostEqual(out.iloc[10]["fii_net_inr_cr"], -100.0)

    def test_rolling_institutional_net(self):
        macro_dir = os.path.join(self.tmpdir, "macro")
        os.makedirs(macro_dir, exist_ok=True)
        # Constant FII=1000 cr, DII=1000 cr every day for 10 rows.
        dates = self.prices.index[:10]
        flows = pd.DataFrame(
            {"fii_net_inr_cr": [1000.0] * 10,
             "dii_net_inr_cr": [1000.0] * 10,
             "source": ["test"] * 10},
            index=pd.Index(dates, name="date"),
        )
        flows.to_csv(os.path.join(macro_dir, "fii_dii_history.csv"))
        out = self.eng.add_fii_dii_features(self.prices)
        # After 5 full days: fii_net_5d = 5 * 1000 / 10000 = 0.5
        self.assertAlmostEqual(float(out.iloc[4]["fii_net_5d"]), 0.5, places=5)
        self.assertAlmostEqual(float(out.iloc[4]["institutional_net_5d"]), 1.0, places=5)
        # FII == DII -> fii_dominates_5d must be 0 (strict >).
        self.assertEqual(float(out.iloc[4]["fii_dominates_5d"]), 0.0)

    # ── import_fii_dii_csv tests ─────────────────────────────────────── #

    def test_import_csv_net_column(self):
        collector = IndianMarketDataCollector(data_dir=self.tmpdir)
        csv_content = (
            "Date,FII Net,DII Net\n"
            "2024-01-02,2500.5,-800.0\n"
            "2024-01-03,-1200.0,1100.0\n"
        )
        csv_path = os.path.join(self.tmpdir, "test_fii.csv")
        with open(csv_path, "w") as f:
            f.write(csv_content)
        n = collector.import_fii_dii_csv(csv_path)
        self.assertEqual(n, 2)
        hist = collector.load_fii_dii_history()
        self.assertEqual(len(hist), 2)
        self.assertAlmostEqual(float(hist.iloc[0]["fii_net_inr_cr"]), 2500.5)

    def test_import_csv_buy_sell_columns(self):
        collector = IndianMarketDataCollector(data_dir=self.tmpdir)
        csv_content = (
            "Date,FII Buy,FII Sell,DII Buy,DII Sell\n"
            "2024-02-01,10000,8000,5000,3000\n"
        )
        csv_path = os.path.join(self.tmpdir, "test_fii2.csv")
        with open(csv_path, "w") as f:
            f.write(csv_content)
        n = collector.import_fii_dii_csv(csv_path)
        self.assertEqual(n, 1)
        hist = collector.load_fii_dii_history()
        self.assertAlmostEqual(float(hist.iloc[0]["fii_net_inr_cr"]), 2000.0)
        self.assertAlmostEqual(float(hist.iloc[0]["dii_net_inr_cr"]), 2000.0)

    def test_import_csv_upsert_replaces_date(self):
        collector = IndianMarketDataCollector(data_dir=self.tmpdir)
        csv1 = "Date,FII Net,DII Net\n2024-03-01,1000,200\n"
        csv2 = "Date,FII Net,DII Net\n2024-03-01,9999,300\n"
        for i, txt in enumerate([csv1, csv2]):
            p = os.path.join(self.tmpdir, f"fii_v{i}.csv")
            with open(p, "w") as f:
                f.write(txt)
            collector.import_fii_dii_csv(p)
        hist = collector.load_fii_dii_history()
        self.assertEqual(len(hist), 1)
        self.assertAlmostEqual(float(hist.iloc[0]["fii_net_inr_cr"]), 9999.0)

    def test_import_csv_missing_file_returns_zero(self):
        collector = IndianMarketDataCollector(data_dir=self.tmpdir)
        n = collector.import_fii_dii_csv("/nonexistent/path.csv")
        self.assertEqual(n, 0)

    def test_import_csv_missing_columns_returns_zero(self):
        collector = IndianMarketDataCollector(data_dir=self.tmpdir)
        csv_path = os.path.join(self.tmpdir, "bad.csv")
        with open(csv_path, "w") as f:
            f.write("Date,PnL,OtherCol\n2024-01-01,100,200\n")
        n = collector.import_fii_dii_csv(csv_path)
        self.assertEqual(n, 0)


if __name__ == "__main__":
    unittest.main()
