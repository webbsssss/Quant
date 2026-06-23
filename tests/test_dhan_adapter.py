"""Tests for the Dhan broker adapter.

These run offline: the dhanhq client and the scrip-master lookup are replaced
with in-memory fakes, so no network or credentials are needed.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.broker_adapter import (
    BROKER_REGISTRY,
    BrokerCredentials,
    DhanAdapter,
    DhanScripMaster,
    Exchange,
    Funds,
    Order,
    OrderSide,
    OrderType,
    ProductType,
    get_broker_adapter,
)


class FakeDhan:
    """Stand-in for the dhanhq client with the constants and methods we use."""
    NSE = "NSE_EQ"
    BSE = "BSE_EQ"
    NSE_FNO = "NSE_FNO"
    BUY = "BUY"
    SELL = "SELL"
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    CNC = "CNC"
    INTRA = "INTRADAY"

    def __init__(self):
        self.placed = []

    def place_order(self, **kwargs):
        self.placed.append(kwargs)
        return {"status": "success", "data": {"orderId": "DH123", "orderStatus": "PENDING"}}

    def cancel_order(self, order_id):
        return {"status": "success", "data": {"orderId": order_id}}

    def get_order_list(self):
        return {"status": "success", "data": [{"orderId": "DH123", "orderStatus": "PENDING"}]}

    def get_positions(self):
        return {"status": "success", "data": [
            {"tradingSymbol": "HDFCBANK", "exchangeSegment": "NSE_EQ", "netQty": 10,
             "buyAvg": 1500.0, "productType": "CNC", "realizedProfit": 0.0,
             "unrealizedProfit": 250.0, "ltp": 1525.0},
        ]}

    def get_holdings(self):
        return {"status": "success", "data": [{"tradingSymbol": "TCS", "totalQty": 5}]}

    def get_fund_limits(self):
        return {"status": "success", "data": {"availabelBalance": 75000.0,
                                              "utilizedAmount": 25000.0, "sodLimit": 100000.0}}

    def ticker_data(self, securities=None):
        return {"status": "success", "data": {"NSE_EQ": {"1333": {"last_price": 1525.0}}}}


@pytest.fixture
def adapter():
    # Scrip master that resolves any symbol to a fixed id without touching disk/net.
    scrip = DhanScripMaster.__new__(DhanScripMaster)
    scrip._map = {("HDFCBANK", "NSE"): "1333", ("TCS", "NSE"): "11536"}
    a = DhanAdapter(scrip_master=scrip)
    a._dhan = FakeDhan()                 # inject fake client (skip lazy import)
    return a


LIVE = BrokerCredentials(api_key="tok", api_secret="", client_id="CLIENT1", environment="live")
PAPER = BrokerCredentials(api_key="paper", api_secret="paper", environment="paper")


def test_registered_in_factory():
    assert "dhan" in BROKER_REGISTRY
    assert isinstance(get_broker_adapter("dhan"), DhanAdapter)


def test_profile():
    a = DhanAdapter()
    assert a.profile.id == "dhan"
    assert a.profile.currency == "INR"
    assert "NSE" in a.profile.exchanges


def test_authenticate_paper_returns_dummy():
    assert DhanAdapter().authenticate(PAPER) == "paper_token"


def test_authenticate_live_requires_creds():
    with pytest.raises(ValueError):
        DhanAdapter().authenticate(BrokerCredentials(api_key="", api_secret="", environment="live"))


def test_enum_mapping(adapter):
    d = adapter._dhan
    assert adapter._exchange_segment(d, Exchange.NSE) == "NSE_EQ"
    assert adapter._transaction_type(d, OrderSide.Sell) == "SELL"
    assert adapter._order_type(d, OrderType.Market) == "MARKET"
    assert adapter._product_type(d, ProductType.Delivery) == "CNC"


def test_place_order_maps_symbol_to_security_id(adapter):
    order = Order(symbol="HDFCBANK", side=OrderSide.Buy, quantity=10,
                  order_type=OrderType.Market, product_type=ProductType.Delivery)
    res = adapter.place_order(LIVE, "tok", order)
    assert res.success
    assert res.order_id == "DH123"
    sent = adapter._dhan.placed[-1]
    assert sent["security_id"] == "1333"
    assert sent["transaction_type"] == "BUY"
    assert sent["product_type"] == "CNC"
    assert sent["quantity"] == 10


def test_place_order_unknown_symbol_fails_cleanly(adapter):
    order = Order(symbol="NOTREAL", side=OrderSide.Buy, quantity=1)
    res = adapter.place_order(LIVE, "tok", order)
    assert not res.success
    assert "security_id" in res.message


def test_get_positions_parses(adapter):
    positions = adapter.get_positions(LIVE, "tok")
    assert len(positions) == 1
    p = positions[0]
    assert p.symbol == "HDFCBANK"
    assert p.quantity == 10
    assert p.average_price == 1500.0
    assert p.pnl == 250.0


def test_get_funds_parses(adapter):
    funds = adapter.get_funds(LIVE, "tok")
    assert isinstance(funds, Funds)
    assert funds.available_cash == 75000.0
    assert funds.used_margin == 25000.0


def test_get_ltp(adapter):
    assert adapter.get_ltp(LIVE, "tok", "HDFCBANK", Exchange.NSE) == 1525.0


def test_paper_mode_short_circuits():
    a = DhanAdapter()
    assert a.place_order(PAPER, "paper_token", Order(symbol="HDFCBANK")).success
    assert a.get_positions(PAPER, "paper_token") == []
    assert a.get_funds(PAPER, "paper_token").available_cash > 0


def test_scrip_master_build_map(monkeypatch, tmp_path):
    import pandas as pd
    df = pd.DataFrame({
        "SEM_TRADING_SYMBOL": ["HDFCBANK", "TCS"],
        "SEM_SMST_SECURITY_ID": [1333, 11536],
        "SEM_EXM_EXCH_ID": ["NSE", "NSE"],
    })
    sm = DhanScripMaster(cache_path=str(tmp_path / "scrip.csv"))
    monkeypatch.setattr(sm, "_load_frame", lambda: df)
    assert sm.security_id("HDFCBANK", "NSE") == "1333"
    assert sm.security_id("tcs", "NSE") == "11536"
    assert sm.security_id("UNKNOWN", "NSE") is None
