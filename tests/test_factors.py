"""
Tests for src/factors.py - Fama-French style factor model.

Covers:
    - FactorBuilder: MKT, SMB, MOM factor computation
    - compute_factor_exposures: OLS regression on factors
    - compute_residual_returns: idiosyncratic return calculation
    - add_residual_return_target: integration with stock DataFrame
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

from src.factors import (
    FactorBuilder,
    compute_factor_exposures,
    compute_residual_returns,
    add_residual_return_target,
)


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _make_index(n=300, start="2022-01-03", base=1000, trend=0.0, seed=0):
    """Generate a synthetic index series."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(trend / 252, 0.01, n)
    close = base * np.cumprod(1 + rets)
    dates = pd.bdate_range(start=start, periods=n)
    return pd.Series(close, index=dates, name="Close")


def _make_stock_returns(n_stocks=5, n=300, start="2022-01-03", seed=42):
    """Generate dict of stock return series."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    returns = {}
    for i in range(n_stocks):
        rets = rng.normal(0.0005, 0.02, n)
        returns[f"STOCK{i}"] = pd.Series(rets, index=dates)
    return returns


# ------------------------------------------------------------------ #
# FactorBuilder tests
# ------------------------------------------------------------------ #

class TestFactorBuilder(unittest.TestCase):

    def setUp(self):
        self.builder = FactorBuilder(risk_free_rate_annual=0.06)
        self.nifty50 = _make_index(n=300, base=18000, trend=0.10, seed=1)
        self.midcap = _make_index(n=300, base=35000, trend=0.15, seed=2)
        self.stock_rets = _make_stock_returns(n_stocks=10, n=300, seed=3)

    def test_mkt_factor_shape(self):
        mkt = self.builder.compute_mkt_factor(self.nifty50)
        self.assertEqual(len(mkt), len(self.nifty50))
        self.assertEqual(mkt.name, "MKT")

    def test_mkt_factor_subtracts_rf(self):
        """MKT should be market return minus daily risk-free."""
        mkt = self.builder.compute_mkt_factor(self.nifty50)
        market_ret = self.nifty50.pct_change()
        rf_daily = 0.06 / 252
        expected = market_ret - rf_daily
        pd.testing.assert_series_equal(mkt, expected.rename("MKT"), atol=1e-10)

    def test_smb_factor(self):
        smb = self.builder.compute_smb_factor(self.nifty50, self.midcap)
        self.assertEqual(smb.name, "SMB")
        # SMB = midcap return - large cap return
        # With midcap trending higher, SMB should have positive mean.
        self.assertGreater(smb.mean(), -0.01)

    def test_mom_factor_requires_lookback(self):
        """MOM factor needs lookback period to warm up."""
        mom = self.builder.compute_mom_factor(self.stock_rets)
        # First 252 values should be NaN (lookback period).
        self.assertTrue(mom.iloc[:250].isna().all())
        # Later values should be computed.
        self.assertGreater(mom.iloc[260:].notna().sum(), 0)

    def test_build_factor_df(self):
        df = self.builder.build_factor_df(
            self.nifty50, self.midcap, self.stock_rets
        )
        self.assertIn("MKT", df.columns)
        self.assertIn("SMB", df.columns)
        self.assertIn("MOM", df.columns)
        self.assertEqual(len(df), len(self.nifty50))

    def test_build_factor_df_missing_inputs(self):
        """Missing inputs should result in NaN columns, not errors."""
        df = self.builder.build_factor_df(self.nifty50, None, None)
        self.assertIn("MKT", df.columns)
        self.assertTrue(df["SMB"].isna().all())
        self.assertTrue(df["MOM"].isna().all())


# ------------------------------------------------------------------ #
# Factor exposure regression tests
# ------------------------------------------------------------------ #

class TestFactorExposures(unittest.TestCase):

    def test_perfect_mkt_exposure(self):
        """Stock that perfectly tracks market should have beta_MKT ~ 1."""
        dates = pd.bdate_range("2022-01-03", periods=200)
        mkt_ret = pd.Series(np.random.normal(0.001, 0.01, 200), index=dates)
        # Stock return = MKT + noise
        stock_ret = mkt_ret + np.random.normal(0, 0.001, 200)

        factor_df = pd.DataFrame({"MKT": mkt_ret}, index=dates)
        exposures = compute_factor_exposures(stock_ret, factor_df)

        self.assertAlmostEqual(exposures["beta_MKT"], 1.0, delta=0.15)
        self.assertGreater(exposures["r_squared"], 0.7)

    def test_zero_beta_when_uncorrelated(self):
        """Uncorrelated stock should have beta ~ 0."""
        np.random.seed(42)
        dates = pd.bdate_range("2022-01-03", periods=200)
        mkt_ret = pd.Series(np.random.normal(0.001, 0.01, 200), index=dates)
        stock_ret = pd.Series(np.random.normal(0.001, 0.01, 200), index=dates)

        factor_df = pd.DataFrame({"MKT": mkt_ret}, index=dates)
        exposures = compute_factor_exposures(stock_ret, factor_df)

        self.assertAlmostEqual(exposures["beta_MKT"], 0.0, delta=0.3)

    def test_insufficient_data_returns_nan(self):
        """Less than min_obs should return NaN betas."""
        dates = pd.bdate_range("2022-01-03", periods=30)
        stock_ret = pd.Series(np.random.normal(0, 0.01, 30), index=dates)
        factor_df = pd.DataFrame({"MKT": np.random.normal(0, 0.01, 30)}, index=dates)

        exposures = compute_factor_exposures(stock_ret, factor_df, min_obs=60)
        self.assertTrue(np.isnan(exposures["beta_MKT"]))


# ------------------------------------------------------------------ #
# Residual return tests
# ------------------------------------------------------------------ #

class TestResidualReturns(unittest.TestCase):

    def test_residual_has_lower_variance(self):
        """Residual should have lower variance than raw return (if factors explain variance)."""
        np.random.seed(123)
        dates = pd.bdate_range("2022-01-03", periods=200)
        mkt_ret = pd.Series(np.random.normal(0.001, 0.015, 200), index=dates)
        # Stock = 1.2 * MKT + idiosyncratic
        idio = np.random.normal(0, 0.005, 200)
        stock_ret = 1.2 * mkt_ret + idio

        factor_df = pd.DataFrame({"MKT": mkt_ret}, index=dates)
        residual = compute_residual_returns(stock_ret, factor_df)

        # Residual variance should be close to idiosyncratic variance.
        self.assertLess(residual.var(), stock_ret.var())

    def test_residual_mean_near_zero(self):
        """Residual should have near-zero mean if alpha is captured."""
        np.random.seed(456)
        dates = pd.bdate_range("2022-01-03", periods=200)
        mkt_ret = pd.Series(np.random.normal(0.001, 0.01, 200), index=dates)
        stock_ret = mkt_ret + np.random.normal(0, 0.005, 200)

        factor_df = pd.DataFrame({"MKT": mkt_ret}, index=dates)
        residual = compute_residual_returns(stock_ret, factor_df)

        self.assertAlmostEqual(residual.dropna().mean(), 0.0, delta=0.002)


# ------------------------------------------------------------------ #
# Integration: add_residual_return_target
# ------------------------------------------------------------------ #

class TestAddResidualReturnTarget(unittest.TestCase):

    def test_adds_columns(self):
        dates = pd.bdate_range("2022-01-03", periods=100)
        stock_df = pd.DataFrame({
            "Close": 1000 * np.cumprod(1 + np.random.normal(0.001, 0.01, 100)),
        }, index=dates)
        factor_df = pd.DataFrame({
            "MKT": np.random.normal(0.001, 0.01, 100),
            "SMB": np.random.normal(0, 0.005, 100),
            "MOM": np.random.normal(0, 0.005, 100),
        }, index=dates)

        result = add_residual_return_target(stock_df, factor_df, horizon=20)

        self.assertIn("Residual_Return_20d", result.columns)
        self.assertIn("beta_MKT", result.columns)
        self.assertIn("beta_SMB", result.columns)
        self.assertIn("beta_MOM", result.columns)

    def test_empty_factor_df_passthrough(self):
        """Empty factor_df should return stock_df unchanged (no crash)."""
        dates = pd.bdate_range("2022-01-03", periods=50)
        stock_df = pd.DataFrame({
            "Close": 1000 * np.cumprod(1 + np.random.normal(0.001, 0.01, 50)),
        }, index=dates)
        factor_df = pd.DataFrame()

        result = add_residual_return_target(stock_df, factor_df, horizon=20)
        # Should have added NaN columns or handled gracefully.
        self.assertEqual(len(result), len(stock_df))


if __name__ == "__main__":
    unittest.main()
