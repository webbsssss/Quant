"""
Tests for src/trade_logger.py - SQLite-backed trade logging.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.trade_logger import TradeLogger


class TestTradeLogger(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test_log.db")
        self.log = TradeLogger(self.db_path)

    def tearDown(self):
        # SQLite holds file lock on Windows; just close connections via GC
        import gc
        del self.log
        gc.collect()

    def test_log_decision(self):
        rid = self.log.log_decision("RELIANCE", "BUY", confidence=0.82, signal_strength=0.05)
        self.assertIsInstance(rid, int)
        self.assertGreater(rid, 0)

        decisions = self.log.get_decisions()
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["symbol"], "RELIANCE")
        self.assertEqual(decisions[0]["action"], "BUY")
        self.assertAlmostEqual(decisions[0]["confidence"], 0.82)

    def test_log_decision_with_features(self):
        features = {"rsi": 45.2, "sma_50": 2500.0}
        self.log.log_decision("TCS", "SELL", features=features)
        decisions = self.log.get_decisions("TCS")
        self.assertEqual(len(decisions), 1)
        self.assertIn("rsi", decisions[0]["features"])

    def test_log_trade(self):
        rid = self.log.log_trade("RELIANCE", "BUY", 10, 2500.0, broker="zerodha", mode="paper")
        self.assertIsInstance(rid, int)

        trades = self.log.get_trades()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["symbol"], "RELIANCE")
        self.assertEqual(trades[0]["quantity"], 10)
        self.assertAlmostEqual(trades[0]["notional"], 25000.0)

    def test_trade_summary(self):
        self.log.log_trade("A", "BUY", 10, 100.0, notional=1000.0)
        self.log.log_trade("A", "SELL", 10, 110.0, notional=1100.0)
        self.log.log_trade("B", "BUY", 5, 200.0, notional=1000.0)

        summary = self.log.get_trade_summary()
        self.assertEqual(summary["total_trades"], 3)
        self.assertEqual(summary["buy_notional"], 2000.0)
        self.assertEqual(summary["sell_notional"], 1100.0)

    def test_log_snapshot(self):
        rid = self.log.log_snapshot(
            portfolio_value=100000.0,
            cash=75000.0,
            drawdown_pct=0.02,
            num_positions=3,
        )
        self.assertIsInstance(rid, int)

        snapshots = self.log.get_snapshots()
        self.assertEqual(len(snapshots), 1)
        self.assertAlmostEqual(snapshots[0]["portfolio_value"], 100000.0)
        self.assertEqual(snapshots[0]["num_positions"], 3)

    def test_log_risk_event(self):
        rid = self.log.log_risk_event("kill_switch", "Max drawdown exceeded (5.2%)", portfolio_value=94800.0)
        self.assertIsInstance(rid, int)

        events = self.log.get_risk_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["event_type"], "kill_switch")
        self.assertIn("drawdown", events[0]["reason"])

    def test_filter_by_symbol(self):
        self.log.log_decision("RELIANCE", "BUY")
        self.log.log_decision("TCS", "SELL")
        self.log.log_decision("RELIANCE", "HOLD")

        rel_decisions = self.log.get_decisions(symbol="RELIANCE")
        self.assertEqual(len(rel_decisions), 2)

        tcs_decisions = self.log.get_decisions(symbol="TCS")
        self.assertEqual(len(tcs_decisions), 1)

    def test_limit(self):
        for _i in range(10):
            self.log.log_decision("SYM", "BUY")
        decisions = self.log.get_decisions(limit=5)
        self.assertEqual(len(decisions), 5)


if __name__ == "__main__":
    unittest.main()
