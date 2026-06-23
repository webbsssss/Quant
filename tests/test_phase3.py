"""
Phase 3 execution & risk tests.

Covers:
    - execution_costs.py: MarketImpactModel, regulatory costs, segment-aware
    - position_sizing.py: Kelly, vol-target, ATR, equal-weight sizers
    - risk_overlay.py: sector concentration, circuit breaker, drawdown deleveraging
    - BacktestEngine integration: opt-in modules don't break legacy behaviour
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.backtesting import BacktestEngine
from src.execution_costs import (
    SEGMENT_COSTS,
    TIER_LARGE_CAP,
    TIER_MID_CAP,
    MarketImpactModel,
    Segment,
    estimate_round_trip_cost_bps,
    model_for_tier,
    regulatory_cost_one_side,
)
from src.position_sizing import (
    ATRSizer,
    EqualWeightSizer,
    KellySizer,
    PositionRequest,
    VolTargetSizer,
    get_sizer,
)
from src.risk_overlay import (
    DailyLossCircuitBreaker,
    DrawdownDeleverager,
    RiskContext,
    SectorConcentrationLimit,
    create_default_overlay,
)

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _make_prices(n=100, start="2024-01-01", seed=42):
    rng = np.random.default_rng(seed)
    base = 1000.0
    rets = rng.normal(0.0005, 0.015, n)
    close = base * np.cumprod(1 + rets)
    dates = pd.bdate_range(start=start, periods=n)
    return pd.DataFrame({
        "Open":   close * (1 - rng.uniform(0, 0.005, n)),
        "High":   close * (1 + rng.uniform(0, 0.01, n)),
        "Low":    close * (1 - rng.uniform(0, 0.01, n)),
        "Close":  close,
        "Volume": rng.integers(500_000, 2_000_000, n).astype(float),
    }, index=dates)


# ------------------------------------------------------------------ #
# execution_costs.py
# ------------------------------------------------------------------ #

class TestMarketImpactModel(unittest.TestCase):

    def test_spread_only_when_no_adv(self):
        model = MarketImpactModel(spread_bps=6.0, impact_coeff=30.0)
        cost = model.estimate_cost_bps(order_value=100_000, adv_value=0)
        # Should be half-spread only (no impact term).
        self.assertAlmostEqual(cost, 3.0, places=2)

    def test_impact_increases_with_participation(self):
        model = MarketImpactModel(spread_bps=4.0, impact_coeff=40.0, impact_exp=0.6)
        adv = 10_000_000
        cost_small = model.estimate_cost_bps(100_000, adv)    # 1% participation
        cost_large = model.estimate_cost_bps(2_000_000, adv)  # 20% participation
        self.assertGreater(cost_large, cost_small)

    def test_impact_sublinear(self):
        """Impact should scale sub-linearly with order size."""
        model = MarketImpactModel(spread_bps=0.0, impact_coeff=100.0, impact_exp=0.5)
        adv = 1_000_000
        c1 = model.estimate_cost_bps(100_000, adv)
        c2 = model.estimate_cost_bps(400_000, adv)  # 4x order
        # With exp=0.5, impact doubles when order quadruples.
        # c2 / c1 should be ~2, not 4.
        self.assertLess(c2 / c1, 2.5)

    def test_estimate_cost_inr_includes_regulatory(self):
        model = MarketImpactModel(spread_bps=5.0, brokerage_rate=0.0003, segment=Segment.DELIVERY)
        cost = model.estimate_cost_inr(order_value=100_000, adv_value=0, is_buy=True)
        # Should be > pure spread (2.5 bps = 25 INR) because of STT etc.
        self.assertGreater(cost, 25.0)


class TestRegulatoryCosts(unittest.TestCase):

    def test_delivery_stt_both_sides(self):
        """Delivery segment has STT on both buy and sell."""
        rc = SEGMENT_COSTS[Segment.DELIVERY]
        self.assertGreater(rc.stt_buy, 0)
        self.assertGreater(rc.stt_sell, 0)

    def test_intraday_stt_sell_only(self):
        rc = SEGMENT_COSTS[Segment.INTRADAY]
        self.assertEqual(rc.stt_buy, 0.0)
        self.assertGreater(rc.stt_sell, 0)

    def test_stamp_duty_buy_only(self):
        buy_cost = regulatory_cost_one_side(100_000, 0.0003, is_buy=True, segment=Segment.DELIVERY)
        sell_cost = regulatory_cost_one_side(100_000, 0.0003, is_buy=False, segment=Segment.DELIVERY)
        # Buy should be higher due to stamp duty.
        self.assertGreater(buy_cost, sell_cost)


class TestRoundTripEstimate(unittest.TestCase):

    def test_round_trip_greater_than_one_side(self):
        one_side = MarketImpactModel().estimate_cost_bps(100_000, 10_000_000)
        rt = estimate_round_trip_cost_bps(100_000, 10_000_000)
        self.assertGreater(rt, one_side)


class TestLiquidityTiers(unittest.TestCase):

    def test_small_cap_costlier_than_large_cap(self):
        large = model_for_tier(TIER_LARGE_CAP)
        mid = model_for_tier(TIER_MID_CAP)
        c_large = large.estimate_cost_bps(100_000, 5_000_000)
        c_mid = mid.estimate_cost_bps(100_000, 5_000_000)
        self.assertGreater(c_mid, c_large)


# ------------------------------------------------------------------ #
# position_sizing.py
# ------------------------------------------------------------------ #

class TestEqualWeightSizer(unittest.TestCase):

    def test_respects_max_weight(self):
        sizer = EqualWeightSizer(max_weight=0.10)
        req = PositionRequest(symbol="X", price=100, signal_strength=1.0)
        w = sizer.size(req, portfolio_value=1_000_000, n_active=1)
        self.assertLessEqual(w, 0.10)

    def test_divides_equally(self):
        sizer = EqualWeightSizer(max_weight=0.50, max_portfolio_exposure=0.80)
        req = PositionRequest(symbol="X", price=100, signal_strength=1.0)
        w = sizer.size(req, portfolio_value=1_000_000, n_active=4)
        self.assertAlmostEqual(w, 0.20, places=5)


class TestKellySizer(unittest.TestCase):

    def test_zero_edge_returns_zero(self):
        sizer = KellySizer(kelly_fraction=0.25)
        req = PositionRequest(
            symbol="X", price=100, signal_strength=1.0,
            win_rate=0.40, avg_win_pct=0.02, avg_loss_pct=0.03,
        )
        # Edge = 0.4 * 0.02 - 0.6 * 0.03 = -0.01 < 0
        w = sizer.size(req, portfolio_value=1_000_000)
        self.assertEqual(w, 0.0)

    def test_positive_edge_nonzero(self):
        sizer = KellySizer(kelly_fraction=0.25, max_weight=0.20)
        req = PositionRequest(
            symbol="X", price=100, signal_strength=1.0,
            win_rate=0.60, avg_win_pct=0.03, avg_loss_pct=0.02,
        )
        w = sizer.size(req, portfolio_value=1_000_000)
        self.assertGreater(w, 0.0)
        self.assertLessEqual(w, 0.20)


class TestVolTargetSizer(unittest.TestCase):

    def test_high_vol_gets_smaller_weight(self):
        # Use higher max_weight to avoid both hitting the cap.
        sizer = VolTargetSizer(target_vol=0.12, max_weight=0.50)
        req_low = PositionRequest(symbol="L", price=100, signal_strength=1.0, volatility_ann=0.08)
        req_high = PositionRequest(symbol="H", price=100, signal_strength=1.0, volatility_ann=0.40)
        w_low = sizer.size(req_low, portfolio_value=1_000_000, n_active=1)
        w_high = sizer.size(req_high, portfolio_value=1_000_000, n_active=1)
        self.assertGreater(w_low, w_high)


class TestATRSizer(unittest.TestCase):

    def test_size_scales_with_atr(self):
        sizer = ATRSizer(risk_per_trade=0.01, atr_multiplier=2.0)
        req1 = PositionRequest(symbol="A", price=100, signal_strength=1.0, atr=2.0)
        req2 = PositionRequest(symbol="B", price=100, signal_strength=1.0, atr=4.0)
        w1 = sizer.size(req1, portfolio_value=1_000_000)
        w2 = sizer.size(req2, portfolio_value=1_000_000)
        # Higher ATR -> smaller position.
        self.assertGreater(w1, w2)


class TestSizerFactory(unittest.TestCase):

    def test_get_sizer_known(self):
        sizer = get_sizer("kelly", kelly_fraction=0.5)
        self.assertIsInstance(sizer, KellySizer)

    def test_get_sizer_unknown_raises(self):
        with self.assertRaises(ValueError):
            get_sizer("magic_sizer")


# ------------------------------------------------------------------ #
# risk_overlay.py
# ------------------------------------------------------------------ #

class TestSectorConcentrationLimit(unittest.TestCase):

    def test_blocks_when_over_limit(self):
        sector_map = {"A": "BANKS", "B": "BANKS", "C": "IT"}
        limit = SectorConcentrationLimit(max_sector_weight=0.25, sector_map=sector_map)
        ctx = RiskContext(
            portfolio_value=1_000_000,
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000,
            positions={"A": 200_000},  # BANKS already 20%
            symbol="B",
            sector="BANKS",
            proposed_trade_value=100_000,  # would push BANKS to 30%
            is_opening=True,
        )
        result = limit.allow(ctx)
        self.assertFalse(result.allowed)

    def test_allows_when_under_limit(self):
        sector_map = {"A": "BANKS", "B": "BANKS", "C": "IT"}
        limit = SectorConcentrationLimit(max_sector_weight=0.30, sector_map=sector_map)
        ctx = RiskContext(
            portfolio_value=1_000_000,
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000,
            positions={"A": 200_000},
            symbol="B",
            sector="BANKS",
            proposed_trade_value=50_000,  # 25% total - under 30%
            is_opening=True,
        )
        result = limit.allow(ctx)
        self.assertTrue(result.allowed)


class TestDailyLossCircuitBreaker(unittest.TestCase):

    def test_trips_on_loss(self):
        cb = DailyLossCircuitBreaker(max_daily_loss_pct=0.02)
        ctx = RiskContext(
            portfolio_value=970_000,      # down 3%
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000,
            positions={},
            symbol="X",
            is_opening=True,
        )
        result = cb.allow(ctx, current_date="2024-01-02")
        self.assertFalse(result.allowed)
        self.assertTrue(cb._tripped)

    def test_resets_next_day(self):
        cb = DailyLossCircuitBreaker(max_daily_loss_pct=0.02)
        # Trip it
        ctx_bad = RiskContext(
            portfolio_value=970_000,
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000, positions={}, symbol="X", is_opening=True,
        )
        cb.allow(ctx_bad, current_date="2024-01-02")
        self.assertTrue(cb._tripped)

        # Next day, normal context
        ctx_ok = RiskContext(
            portfolio_value=980_000,
            peak_portfolio_value=1_000_000,
            day_start_value=980_000,  # day_start now 980k
            cash=500_000, positions={}, symbol="X", is_opening=True,
        )
        result = cb.allow(ctx_ok, current_date="2024-01-03")
        self.assertTrue(result.allowed)


class TestDrawdownDeleverager(unittest.TestCase):

    def test_multiplier_at_zero_drawdown(self):
        dd = DrawdownDeleverager(full_deleverage_dd=0.10, min_exposure=0.50)
        ctx = RiskContext(
            portfolio_value=1_000_000,
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000, positions={}, symbol="X", is_opening=True,
        )
        mult = dd.exposure_multiplier(ctx)
        self.assertEqual(mult, 1.0)

    def test_multiplier_at_full_drawdown(self):
        dd = DrawdownDeleverager(full_deleverage_dd=0.10, min_exposure=0.50)
        ctx = RiskContext(
            portfolio_value=900_000,     # 10% drawdown
            peak_portfolio_value=1_000_000,
            day_start_value=900_000,
            cash=500_000, positions={}, symbol="X", is_opening=True,
        )
        mult = dd.exposure_multiplier(ctx)
        self.assertAlmostEqual(mult, 0.50, places=5)

    def test_multiplier_interpolates(self):
        dd = DrawdownDeleverager(full_deleverage_dd=0.10, min_exposure=0.50)
        ctx = RiskContext(
            portfolio_value=950_000,     # 5% drawdown
            peak_portfolio_value=1_000_000,
            day_start_value=950_000,
            cash=500_000, positions={}, symbol="X", is_opening=True,
        )
        mult = dd.exposure_multiplier(ctx)
        self.assertAlmostEqual(mult, 0.75, places=5)


class TestRiskOverlayComposite(unittest.TestCase):

    def test_default_overlay_allows_normal(self):
        overlay = create_default_overlay()
        ctx = RiskContext(
            portfolio_value=1_000_000,
            peak_portfolio_value=1_000_000,
            day_start_value=1_000_000,
            cash=500_000,
            positions={},
            symbol="X",
            proposed_trade_value=50_000,
            is_opening=True,
        )
        result = overlay.check(ctx)
        self.assertTrue(result.allowed)


# ------------------------------------------------------------------ #
# BacktestEngine integration (smoke tests)
# ------------------------------------------------------------------ #

class TestBacktestEnginePhase3Integration(unittest.TestCase):

    def test_legacy_mode_still_works(self):
        """BacktestEngine without Phase 3 modules should run unchanged."""
        engine = BacktestEngine(initial_capital=100_000)
        prices = _make_prices(n=50)
        data_dict = {"TEST": prices}
        signals = prices[["Close"]].copy()
        signals["signal"] = 1  # always long
        signals_dict = {"TEST": signals}
        metrics = engine.run_backtest(data_dict, signals_dict)
        self.assertIn("total_return", metrics)

    def test_with_cost_model(self):
        """BacktestEngine with custom cost_model should run."""
        model = MarketImpactModel(spread_bps=10.0, impact_coeff=50.0)
        engine = BacktestEngine(
            initial_capital=100_000,
            cost_model=model,
            adv_data={"TEST": 5_000_000},
        )
        prices = _make_prices(n=50)
        data_dict = {"TEST": prices}
        signals = prices[["Close"]].copy()
        signals["signal"] = 1
        signals_dict = {"TEST": signals}
        metrics = engine.run_backtest(data_dict, signals_dict)
        self.assertIn("total_return", metrics)

    def test_with_kelly_sizer(self):
        sizer = KellySizer(kelly_fraction=0.25, max_weight=0.20)
        engine = BacktestEngine(initial_capital=100_000, sizer=sizer)
        prices = _make_prices(n=50)
        data_dict = {"TEST": prices}
        signals = prices[["Close"]].copy()
        signals["signal"] = 1
        signals_dict = {"TEST": signals}
        metrics = engine.run_backtest(data_dict, signals_dict)
        self.assertIn("total_return", metrics)

    def test_with_risk_overlay(self):
        overlay = create_default_overlay(max_daily_loss_pct=0.05)
        engine = BacktestEngine(initial_capital=100_000, risk_overlay=overlay)
        prices = _make_prices(n=50)
        data_dict = {"TEST": prices}
        signals = prices[["Close"]].copy()
        signals["signal"] = 1
        signals_dict = {"TEST": signals}
        metrics = engine.run_backtest(data_dict, signals_dict)
        self.assertIn("total_return", metrics)


if __name__ == "__main__":
    unittest.main()
