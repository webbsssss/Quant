"""
Tests for KillSwitch - inspired by quant-whisper risk guard.
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.risk_overlay import KillSwitch, RiskContext


class TestKillSwitch(unittest.TestCase):

    def setUp(self):
        self.ks = KillSwitch(
            max_drawdown_pct=0.05,
            max_trades_per_minute=3,
            max_position_size_pct=0.25,
        )

    def test_default_allows(self):
        ctx = RiskContext(
            portfolio_value=100000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=10000,
        )
        result = self.ks.allow(ctx)
        self.assertTrue(result.allowed)

    def test_drawdown_trigger(self):
        """Kill-switch triggers on 5%+ drawdown."""
        ctx = RiskContext(
            portfolio_value=94000,   # 6% drawdown
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        result = self.ks.allow(ctx)
        self.assertFalse(result.allowed)
        self.assertIn("drawdown", result.reason.lower())

    def test_halted_stays_halted(self):
        """Once halted, all subsequent trades are blocked."""
        # First trigger
        ctx = RiskContext(
            portfolio_value=94000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        self.ks.allow(ctx)

        # Normal context should still be blocked
        normal_ctx = RiskContext(
            portfolio_value=100000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        result = self.ks.allow(normal_ctx)
        self.assertFalse(result.allowed)
        self.assertIn("KILL-SWITCH ACTIVE", result.reason)

    def test_reset(self):
        """Manual reset clears the halt."""
        ctx = RiskContext(
            portfolio_value=94000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        self.ks.allow(ctx)
        self.assertTrue(self.ks._halted)

        self.ks.reset()
        self.assertFalse(self.ks._halted)

        normal_ctx = RiskContext(
            portfolio_value=100000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        result = self.ks.allow(normal_ctx)
        self.assertTrue(result.allowed)

    def test_position_size_trigger(self):
        """Kill-switch triggers on oversized position."""
        ctx = RiskContext(
            portfolio_value=100000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=30000,  # 30% of equity
        )
        result = self.ks.allow(ctx)
        self.assertFalse(result.allowed)
        self.assertIn("Position size exceeded", result.reason)

    def test_rate_limit_trigger(self):
        """Kill-switch triggers on too many trades per minute."""
        ctx = RiskContext(
            portfolio_value=100000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        # 4 trades in rapid succession
        for _ in range(4):
            self.ks.allow(ctx)

        result = self.ks.allow(ctx)
        self.assertFalse(result.allowed)
        self.assertIn("Rate limit", result.reason)

    def test_status(self):
        status = self.ks.status()
        self.assertIn("halted", status)
        self.assertIn("reason", status)
        self.assertIn("trades_in_last_minute", status)
        self.assertFalse(status["halted"])


class TestKillSwitchInRiskOverlay(unittest.TestCase):

    def test_overlay_includes_kill_switch(self):
        from src.risk_overlay import RiskOverlay
        overlay = RiskOverlay()
        self.assertIsNotNone(overlay.kill_switch)

    def test_overlay_status(self):
        from src.risk_overlay import RiskOverlay
        overlay = RiskOverlay()
        status = overlay.status()
        self.assertIn("kill_switch", status)
        self.assertFalse(status["kill_switch"]["halted"])

    def test_overlay_reset(self):
        from src.risk_overlay import RiskOverlay
        overlay = RiskOverlay()
        ctx = RiskContext(
            portfolio_value=94000,
            peak_portfolio_value=100000,
            day_start_value=100000,
            cash=50000,
            positions={},
            proposed_trade_value=1000,
        )
        overlay.check(ctx)
        self.assertTrue(overlay.kill_switch._halted)

        overlay.reset_kill_switch()
        self.assertFalse(overlay.kill_switch._halted)


if __name__ == "__main__":
    unittest.main()
