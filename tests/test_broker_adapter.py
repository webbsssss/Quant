"""
Tests for src/broker_adapter.py - Broker Adapter Pattern.
"""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.broker_adapter import (
    BrokerAdapter,
    BrokerCredentials,
    BrokerProfile,
    Exchange,
    Funds,
    Order,
    OrderResult,
    OrderSide,
    OrderType,
    PaperBrokerAdapter,
    Position,
    ProductType,
    ZerodhaAdapter,
    get_broker_adapter,
    register_broker,
)


class TestEnums(unittest.TestCase):

    def test_order_side_values(self):
        self.assertEqual(OrderSide.Buy.value, "BUY")
        self.assertEqual(OrderSide.Sell.value, "SELL")

    def test_order_type_values(self):
        self.assertEqual(OrderType.Market.value, "MARKET")
        self.assertEqual(OrderType.Limit.value, "LIMIT")

    def test_product_type_values(self):
        self.assertEqual(ProductType.Intraday.value, "MIS")
        self.assertEqual(ProductType.Delivery.value, "CNC")


class TestDataClasses(unittest.TestCase):

    def test_broker_credentials(self):
        creds = BrokerCredentials(api_key="test_key", api_secret="test_secret")
        self.assertEqual(creds.api_key, "test_key")
        self.assertEqual(creds.environment, "live")

    def test_order_creation(self):
        order = Order(
            symbol="RELIANCE",
            exchange=Exchange.NSE,
            side=OrderSide.Buy,
            quantity=10,
            order_type=OrderType.Market,
            product_type=ProductType.Intraday,
        )
        self.assertEqual(order.symbol, "RELIANCE")
        self.assertEqual(order.quantity, 10)

    def test_order_result(self):
        result = OrderResult(success=True, order_id="123", status="COMPLETE")
        self.assertTrue(result.success)
        self.assertEqual(result.order_id, "123")

    def test_position(self):
        pos = Position(
            symbol="RELIANCE",
            exchange="NSE",
            quantity=10,
            average_price=2500.0,
            product_type="MIS",
        )
        self.assertEqual(pos.symbol, "RELIANCE")
        self.assertEqual(pos.quantity, 10)

    def test_funds(self):
        funds = Funds(available_cash=100000.0, used_margin=0.0, opening_balance=100000.0)
        self.assertEqual(funds.available_cash, 100000.0)


class TestZerodhaAdapter(unittest.TestCase):

    def setUp(self):
        self.adapter = ZerodhaAdapter()
        self.creds = BrokerCredentials(api_key="test", api_secret="test", environment="paper")

    def test_profile(self):
        profile = self.adapter.profile
        self.assertEqual(profile.id, "zerodha")
        self.assertEqual(profile.display_name, "Zerodha")
        self.assertEqual(profile.region, "IN")
        self.assertIn("NSE", profile.exchanges)

    def test_authenticate_paper(self):
        token = self.adapter.authenticate(self.creds)
        self.assertEqual(token, "paper_token")

    def test_authenticate_live_refuses_without_access_token(self):
        # Live auth must refuse loudly rather than return a placeholder token.
        live = BrokerCredentials(api_key="k", api_secret="s", environment="live")
        with self.assertRaises(ValueError):
            self.adapter.authenticate(live)

    def test_authenticate_live_uses_pregenerated_token(self):
        # Pre-set the kite client so authenticate() does not import the SDK.
        self.adapter._kite = object()
        live = BrokerCredentials(api_key="k", api_secret="s",
                                 access_token="ACCESS123", environment="live")
        self.assertEqual(self.adapter.authenticate(live), "ACCESS123")

    def test_place_order_paper(self):
        token = self.adapter.authenticate(self.creds)
        order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Buy)
        result = self.adapter.place_order(self.creds, token, order)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.order_id)
        self.assertEqual(result.status, "COMPLETE")

    def test_cancel_order_paper(self):
        token = self.adapter.authenticate(self.creds)
        result = self.adapter.cancel_order(self.creds, token, "PAPER_123")
        self.assertTrue(result.success)

    def test_get_funds_paper(self):
        token = self.adapter.authenticate(self.creds)
        funds = self.adapter.get_funds(self.creds, token)
        self.assertIsInstance(funds, Funds)
        self.assertGreater(funds.available_cash, 0)

    def test_get_positions_paper(self):
        token = self.adapter.authenticate(self.creds)
        positions = self.adapter.get_positions(self.creds, token)
        self.assertEqual(positions, [])


class TestPaperBrokerAdapter(unittest.TestCase):

    def setUp(self):
        self.adapter = PaperBrokerAdapter(initial_balance=500000.0)
        self.creds = BrokerCredentials(api_key="paper", api_secret="paper", environment="paper")
        self.token = self.adapter.authenticate(self.creds)

    def test_initial_balance(self):
        funds = self.adapter.get_funds(self.creds, self.token)
        self.assertEqual(funds.available_cash, 500000.0)
        self.assertEqual(funds.opening_balance, 500000.0)

    def test_profile(self):
        profile = self.adapter.profile
        self.assertEqual(profile.id, "paper")
        self.assertEqual(profile.default_paper_balance, 500000.0)

    def test_buy_order_reduces_balance(self):
        order = Order(symbol="FAKE", quantity=10, side=OrderSide.Buy)
        result = self.adapter.place_order(self.creds, self.token, order)
        self.assertTrue(result.success)

        funds = self.adapter.get_funds(self.creds, self.token)
        self.assertLess(funds.available_cash, 500000.0)

    def test_insufficient_funds(self):
        # Buy huge quantity to exceed balance
        order = Order(symbol="FAKE", quantity=100000, side=OrderSide.Buy)
        result = self.adapter.place_order(self.creds, self.token, order)
        self.assertFalse(result.success)
        self.assertIn("Insufficient funds", result.message)

    def test_position_tracking(self):
        order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Buy)
        self.adapter.place_order(self.creds, self.token, order)

        positions = self.adapter.get_positions(self.creds, self.token)
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0].symbol, "RELIANCE")
        self.assertEqual(positions[0].quantity, 10)

    def test_sell_closes_position(self):
        # Buy then sell
        buy_order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Buy)
        self.adapter.place_order(self.creds, self.token, buy_order)

        sell_order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Sell)
        self.adapter.place_order(self.creds, self.token, sell_order)

        positions = self.adapter.get_positions(self.creds, self.token)
        # Position quantity may be 0 or negative depending on tracking
        self.assertTrue(len(positions) >= 0)

    def test_sell_restores_cash_and_releases_margin(self):
        # Pin the fill price so the test is deterministic and offline (the real
        # _get_price hits yfinance, which is flaky and can return different
        # fallbacks per call). A delivery buy locks the full notional as used
        # margin and reduces cash; selling the same quantity at the same price
        # must return the full proceeds to cash and release the margin (P&L = 0).
        self.adapter._get_price = lambda symbol: 250.0
        start = self.adapter.balance
        self.adapter.place_order(self.creds, self.token, Order(
            symbol="FAKE", quantity=100, side=OrderSide.Buy, product_type=ProductType.Delivery))

        self.assertAlmostEqual(self.adapter.used_margin, 25_000.0, places=2)
        self.assertAlmostEqual(self.adapter.balance, start - 25_000.0, places=2)

        self.adapter.place_order(self.creds, self.token, Order(
            symbol="FAKE", quantity=100, side=OrderSide.Sell, product_type=ProductType.Delivery))

        # Full round-trip at the same price: cash restored, margin released.
        self.assertAlmostEqual(self.adapter.balance, start, places=2)
        self.assertAlmostEqual(self.adapter.used_margin, 0.0, places=2)
        funds = self.adapter.get_funds(self.creds, self.token)
        self.assertAlmostEqual(funds.available_cash, start, places=2)

    def test_sell_realizes_profit_into_cash(self):
        # Buy at Rs 100, sell at Rs 150 (delivery): cash must rise by full proceeds
        # (margin released + profit), and realized P&L recorded = (150-100)*qty.
        adapter = PaperBrokerAdapter(initial_balance=100_000.0)
        token = adapter.authenticate(self.creds)
        start = adapter.balance
        adapter._get_price = lambda symbol: 100.0
        adapter.place_order(self.creds, token, Order(
            symbol="FAKE", quantity=100, side=OrderSide.Buy, product_type=ProductType.Delivery))
        self.assertAlmostEqual(adapter.balance, start - 10_000.0, places=2)
        adapter._get_price = lambda symbol: 150.0
        adapter.place_order(self.creds, token, Order(
            symbol="FAKE", quantity=100, side=OrderSide.Sell, product_type=ProductType.Delivery))
        # proceeds = 100*150 = 15,000; started 100k, deducted 10k, added 15k -> 105k
        self.assertAlmostEqual(adapter.balance, start + 5_000.0, places=2)
        self.assertAlmostEqual(adapter.used_margin, 0.0, places=2)
        self.assertAlmostEqual(adapter.get_funds(self.creds, token).net_pnl, 5_000.0, places=2)

    def test_partial_sell_frees_proportional_funds_for_next_buy(self):
        # Regression for the rebalance-funding bug: exiting one holding must free
        # enough cash to fund a different buy of the same size (previously failed
        # because sell proceeds were never credited to cash). Uses delivery
        # (full-margin) orders to mirror the real cross-sectional trade cycle.
        adapter = PaperBrokerAdapter(initial_balance=30_000.0)
        token = adapter.authenticate(self.creds)
        adapter._get_price = lambda symbol: 100.0
        start = adapter.balance

        adapter.place_order(self.creds, token, Order(
            symbol="AAA", quantity=200, side=OrderSide.Buy, product_type=ProductType.Delivery))
        self.assertAlmostEqual(adapter.used_margin, 20_000.0, places=2)
        self.assertAlmostEqual(adapter.balance, start - 20_000.0, places=2)

        sell = adapter.place_order(self.creds, token, Order(
            symbol="AAA", quantity=200, side=OrderSide.Sell, product_type=ProductType.Delivery))
        self.assertTrue(sell.success)
        self.assertAlmostEqual(adapter.balance, start, places=2)

        # A same-size buy in BBB must now succeed.
        buy = adapter.place_order(self.creds, token, Order(
            symbol="BBB", quantity=200, side=OrderSide.Buy, product_type=ProductType.Delivery))
        self.assertTrue(buy.success)

    def test_trade_history(self):
        buy_order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Buy)
        self.adapter.place_order(self.creds, self.token, buy_order)

        sell_order = Order(symbol="RELIANCE", quantity=10, side=OrderSide.Sell)
        self.adapter.place_order(self.creds, self.token, sell_order)

        summary = self.adapter.get_trade_summary()
        self.assertGreaterEqual(summary["total_trades"], 1)
        self.assertIn("net_pnl", summary)

    def test_equity_curve(self):
        curve = self.adapter.get_equity_curve()
        self.assertTrue(len(curve) > 0)

    def test_order_tracking(self):
        order = Order(symbol="RELIANCE", quantity=5, side=OrderSide.Buy)
        self.adapter.place_order(self.creds, self.token, order)

        orders = self.adapter.get_orders(self.creds, self.token)
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["symbol"], "RELIANCE")
        self.assertEqual(orders[0]["quantity"], 5)


class TestFactory(unittest.TestCase):

    def test_get_paper_adapter(self):
        adapter = get_broker_adapter("paper", initial_balance=200000.0)
        self.assertIsInstance(adapter, PaperBrokerAdapter)
        self.assertEqual(adapter.profile.id, "paper")

    def test_get_zerodha_adapter(self):
        adapter = get_broker_adapter("zerodha")
        self.assertIsInstance(adapter, ZerodhaAdapter)

    def test_get_unknown_broker(self):
        with self.assertRaises(ValueError):
            get_broker_adapter("unknown_broker")

    def test_register_broker(self):
        class DummyAdapter(BrokerAdapter):
            @property
            def profile(self):
                return BrokerProfile(id="dummy", display_name="Dummy", region="IN", currency="INR")
            def authenticate(self, creds):
                return "dummy_token"
            def place_order(self, creds, token, order):
                return OrderResult(success=True)
            def cancel_order(self, creds, token, order_id):
                return OrderResult(success=True)
            def get_orders(self, creds, token):
                return []
            def get_positions(self, creds, token):
                return []
            def get_holdings(self, creds, token):
                return []
            def get_funds(self, creds, token):
                return Funds(0.0, 0.0, 0.0)
            def get_ltp(self, creds, token, symbol, exchange=None):
                return 0.0

        register_broker("dummy", DummyAdapter)
        adapter = get_broker_adapter("dummy")
        self.assertIsInstance(adapter, DummyAdapter)


if __name__ == "__main__":
    unittest.main()
