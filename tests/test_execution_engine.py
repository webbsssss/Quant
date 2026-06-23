import os
from datetime import datetime

import pandas as pd

from src.broker_adapter import (
    BrokerCredentials,
    Funds,
    OrderResult,
    OrderSide,
    Position,
)
from src.execution_engine import (
    ExecutionConfig,
    LiveExecutionEngine,
    is_market_open,
)


class FakeAdapter:
    """Minimal in-memory broker for testing (duck-typed BrokerAdapter)."""
    def __init__(self, cash=1_000_000.0, positions=None, prices=None):
        self._cash = cash
        self._positions = positions or {}      # symbol -> qty
        self._prices = prices or {}
        self.placed = []

    def get_positions(self, creds, token):
        return [Position(symbol=s, exchange="NSE", quantity=q, average_price=self._prices.get(s, 100.0),
                         product_type="CNC", last_price=self._prices.get(s, 100.0))
                for s, q in self._positions.items() if q != 0]

    def get_funds(self, creds, token):
        return Funds(available_cash=self._cash, used_margin=0.0, opening_balance=self._cash)

    def get_ltp(self, creds, token, symbol, exchange=None):
        return self._prices.get(symbol, 100.0)

    def place_order(self, creds, token, order):
        self.placed.append(order)
        return OrderResult(success=True, order_id=f"FAKE_{len(self.placed)}", status="COMPLETE")


CREDS = BrokerCredentials(api_key="x", api_secret="y", environment="paper")


def _engine(adapter, **cfg):
    base = dict(market_hours_only=False, dry_run=True)
    base.update(cfg)
    return LiveExecutionEngine(adapter, CREDS, "tok", config=ExecutionConfig(**base))


def test_market_hours():
    assert is_market_open(datetime(2026, 6, 19, 10, 0))      # Friday 10:00
    assert not is_market_open(datetime(2026, 6, 19, 8, 0))   # before open
    assert not is_market_open(datetime(2026, 6, 19, 16, 0))  # after close
    assert not is_market_open(datetime(2026, 6, 20, 10, 0))  # Saturday


def test_plan_orders_targets_and_exits():
    adapter = FakeAdapter(cash=1_000_000, positions={"OLD": 50},
                          prices={"A": 100, "B": 200, "OLD": 100})
    eng = _engine(adapter)
    tw = pd.Series({"A": 0.5, "B": 0.5})
    rep = eng.plan_orders(tw, capital=1_000_000, price_map={"A": 100, "B": 200, "OLD": 100})
    plan = {p.order.symbol: p.order for p in rep.planned}
    assert plan["A"].side == OrderSide.Buy and plan["A"].quantity == 5000   # 500k/100
    assert plan["B"].quantity == 2500                                       # 500k/200
    assert plan["OLD"].side == OrderSide.Sell and plan["OLD"].quantity == 50  # exit


def test_min_order_value_skipped():
    adapter = FakeAdapter(prices={"A": 100})
    eng = _engine(adapter, min_order_value=10_000)
    # Weight yields exactly 1 share (Rs 100), below the Rs 10k minimum.
    rep = eng.plan_orders(pd.Series({"A": 0.0001}), capital=1_000_000,
                          price_map={"A": 100})
    assert any("below min" in s for s in rep.skipped)
    assert not rep.planned


def test_kill_switch_halts(tmp_path):
    ks = os.path.join(str(tmp_path), "KILL_SWITCH")
    open(ks, "w").close()
    adapter = FakeAdapter(prices={"A": 100})
    eng = LiveExecutionEngine(adapter, CREDS, "tok",
                              config=ExecutionConfig(market_hours_only=False, dry_run=False),
                              kill_switch_path=ks)
    rep = eng.execute(pd.Series({"A": 1.0}), price_map={"A": 100})
    assert rep.halted_reason and "KILL_SWITCH" in rep.halted_reason
    assert not adapter.placed     # nothing placed


def test_max_order_value_halts():
    adapter = FakeAdapter(cash=10_000_000, prices={"A": 100})
    eng = _engine(adapter, dry_run=False, max_order_value=50_000)
    rep = eng.execute(pd.Series({"A": 1.0}), price_map={"A": 100})  # ~10M order
    assert rep.halted_reason and "max_order_value" in rep.halted_reason
    assert not adapter.placed


def test_dry_run_places_nothing_then_execute_places():
    # Rs 200k account -> two Rs 100k orders, under the Rs 200k per-order cap.
    adapter = FakeAdapter(cash=200_000, prices={"A": 100, "B": 100})
    tw = pd.Series({"A": 0.5, "B": 0.5})
    dry = _engine(adapter, dry_run=True)
    rep = dry.execute(tw, price_map={"A": 100, "B": 100})
    assert rep.planned and not adapter.placed and rep.dry_run

    live = _engine(adapter, dry_run=False)
    rep2 = live.execute(tw, price_map={"A": 100, "B": 100})
    assert adapter.placed and rep2.placed
    assert all(r["success"] for r in rep2.placed)
