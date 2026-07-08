import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cli.common import _mark_paper_to_market, _paper_equity
from src.broker_adapter import (
    BrokerCredentials,
    Order,
    OrderSide,
    PaperBrokerAdapter,
    ProductType,
)
from src.feature_engineering import FeatureEngineer


def _adapter_with_one_position(entry_price, qty=100):
    adapter = PaperBrokerAdapter(initial_balance=100_000.0)
    creds = BrokerCredentials(api_key="paper", api_secret="paper", environment="paper")
    token = adapter.authenticate(creds)
    adapter._get_price = lambda symbol: entry_price
    adapter.place_order(creds, token, Order(
        symbol="AAA", quantity=qty, side=OrderSide.Buy, product_type=ProductType.Delivery))
    return adapter


def test_mark_to_market_lifts_equity_when_price_rises(monkeypatch):
    # Buy 100 @ 100 (cost 10,000), then the cached close prints 120.
    adapter = _adapter_with_one_position(entry_price=100.0)
    equity_at_cost = _paper_equity(adapter)

    def fake_load(self, symbol):
        return pd.DataFrame({"Close": [110.0, 120.0]})

    monkeypatch.setattr(FeatureEngineer, "load_stock_data", fake_load)
    _mark_paper_to_market(adapter)

    pos = adapter.positions["AAA:NSE:CNC"]
    assert pos.last_price == 120.0
    assert pos.pnl == (120.0 - 100.0) * 100        # +2,000
    # Equity rises by the unrealised gain (100 shares * +20).
    assert _paper_equity(adapter) == equity_at_cost + 2_000.0


def test_mark_to_market_falls_when_price_drops(monkeypatch):
    adapter = _adapter_with_one_position(entry_price=100.0)

    def fake_load(self, symbol):
        return pd.DataFrame({"Close": [90.0]})

    monkeypatch.setattr(FeatureEngineer, "load_stock_data", fake_load)
    _mark_paper_to_market(adapter)

    pos = adapter.positions["AAA:NSE:CNC"]
    assert pos.last_price == 90.0
    assert pos.pnl == -1_000.0


def test_mark_to_market_keeps_cost_when_no_cached_data(monkeypatch):
    adapter = _adapter_with_one_position(entry_price=100.0)
    before = _paper_equity(adapter)

    monkeypatch.setattr(FeatureEngineer, "load_stock_data", lambda self, symbol: None)
    _mark_paper_to_market(adapter)

    # No data -> position stays marked at entry, equity unchanged.
    assert _paper_equity(adapter) == before
