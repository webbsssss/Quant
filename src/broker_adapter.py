"""
Broker adapter for Indian equity brokers (Zerodha, paper).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Enums
# ------------------------------------------------------------------ #

class OrderSide(Enum):
    Buy = "BUY"
    Sell = "SELL"

class OrderType(Enum):
    Market = "MARKET"
    Limit = "LIMIT"
    SL = "SL"
    SLM = "SL-M"

class ProductType(Enum):
    Intraday = "MIS"
    Delivery = "CNC"
    Normal = "NRML"

class Exchange(Enum):
    NSE = "NSE"
    BSE = "BSE"
    NFO = "NFO"
    BFO = "BFO"
    CDS = "CDS"

# ------------------------------------------------------------------ #
# Data Classes
# ------------------------------------------------------------------ #

@dataclass
class BrokerCredentials:
    """API credentials for a broker account."""
    api_key: str
    api_secret: str
    totp_secret: Optional[str] = None  # For Zerodha auto-login
    client_id: Optional[str] = None    # For Angel One
    password: Optional[str] = None       # For login flow
    environment: str = "live"           # "live" or "paper"

@dataclass
class Order:
    """Unified order structure across all brokers."""
    symbol: str                          # e.g. "RELIANCE"
    exchange: Exchange = Exchange.NSE
    side: OrderSide = OrderSide.Buy
    quantity: int = 1
    order_type: OrderType = OrderType.Market
    product_type: ProductType = ProductType.Intraday
    price: Optional[float] = None        # For limit orders
    trigger_price: Optional[float] = None  # For SL orders
    tag: Optional[str] = None            # Strategy identifier

@dataclass
class OrderResult:
    """Result of placing an order."""
    success: bool
    order_id: Optional[str] = None
    status: Optional[str] = None
    message: Optional[str] = None
    timestamp: Optional[datetime] = None

@dataclass
class Position:
    """Open position in a symbol."""
    symbol: str
    exchange: str
    quantity: int                        # Positive = long, negative = short
    average_price: float
    product_type: str
    pnl: float = 0.0
    mtm: float = 0.0
    last_price: float = 0.0

@dataclass
class Funds:
    """Account balance information."""
    available_cash: float
    used_margin: float
    opening_balance: float
    net_pnl: float = 0.0

@dataclass
class BrokerProfile:
    """Broker capabilities and configuration."""
    id: str
    display_name: str
    region: str                          # "IN", "US", etc.
    currency: str                      # "INR", "USD"
    exchanges: List[str] = field(default_factory=list)
    supports_bracket_order: bool = False
    supports_cover_order: bool = False
    supports_gtt: bool = False
    default_paper_balance: float = 1_000_000.0

# ------------------------------------------------------------------ #
# Broker Adapter Interface
# ------------------------------------------------------------------ #

class BrokerAdapter(ABC):
    """
    Abstract base class for all broker integrations.
    
    New brokers implement this interface. Trading logic remains
    broker-agnostic.
    """
    
    @property
    @abstractmethod
    def profile(self) -> BrokerProfile:
        """Return broker capabilities and metadata."""
        ...
    
    @abstractmethod
    def authenticate(self, creds: BrokerCredentials) -> str:
        """
        Authenticate and return access token.
        
        Returns:
            Access token string for subsequent API calls
        """
        ...
    
    @abstractmethod
    def place_order(
        self,
        creds: BrokerCredentials,
        token: str,
        order: Order,
    ) -> OrderResult:
        """Place a new order."""
        ...
    
    @abstractmethod
    def cancel_order(
        self,
        creds: BrokerCredentials,
        token: str,
        order_id: str,
    ) -> OrderResult:
        """Cancel an existing order."""
        ...
    
    @abstractmethod
    def get_orders(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> List[Dict]:
        """Get all orders (open and completed)."""
        ...
    
    @abstractmethod
    def get_positions(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> List[Position]:
        """Get current open positions."""
        ...
    
    @abstractmethod
    def get_holdings(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> List[Dict]:
        """Get demat holdings."""
        ...
    
    @abstractmethod
    def get_funds(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> Funds:
        """Get available funds and margin."""
        ...
    
    @abstractmethod
    def get_ltp(
        self,
        creds: BrokerCredentials,
        token: str,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> float:
        """Get last traded price for a symbol."""
        ...
    
    # --- Optional: default implementations ---
    
    def close_all_positions(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> List[OrderResult]:
        """
        Close all open positions by placing counter-orders.
        Default implementation: override for broker-specific optimization.
        """
        results = []
        positions = self.get_positions(creds, token)
        for pos in positions:
            if pos.quantity == 0:
                continue
            counter = Order(
                symbol=pos.symbol,
                exchange=Exchange(pos.exchange),
                side=OrderSide.Sell if pos.quantity > 0 else OrderSide.Buy,
                quantity=abs(pos.quantity),
                order_type=OrderType.Market,
                product_type=ProductType(pos.product_type),
            )
            result = self.place_order(creds, token, counter)
            results.append(result)
        return results
    
    def cancel_all_orders(
        self,
        creds: BrokerCredentials,
        token: str,
    ) -> List[OrderResult]:
        """Cancel all open/pending orders."""
        results = []
        orders = self.get_orders(creds, token)
        for order in orders:
            status = order.get("status", "").lower()
            if status in ("open", "pending", "trigger pending"):
                result = self.cancel_order(creds, token, order["order_id"])
                results.append(result)
        return results

# ------------------------------------------------------------------ #
# Zerodha Implementation
# ------------------------------------------------------------------ #

class ZerodhaAdapter(BrokerAdapter):
    """
    Zerodha Kite Connect API adapter.
    
    Reference: https://kite.trade/docs/connect/v3/
    """
    
    def __init__(self):
        self._profile = BrokerProfile(
            id="zerodha",
            display_name="Zerodha",
            region="IN",
            currency="INR",
            exchanges=["NSE", "BSE", "NFO", "BFO", "CDS"],
            supports_gtt=True,
            default_paper_balance=1_000_000.0,
        )
        self._kite = None
    
    @property
    def profile(self) -> BrokerProfile:
        return self._profile
    
    def _get_kite(self, creds: BrokerCredentials):
        """Lazy import and initialize KiteConnect."""
        if self._kite is not None:
            return self._kite
        
        try:
            from kiteconnect import KiteConnect
        except ImportError:
            logger.error("kiteconnect library not installed. Run: pip install kiteconnect")
            raise ImportError("kiteconnect library required")
        
        self._kite = KiteConnect(api_key=creds.api_key)
        return self._kite
    
    def authenticate(self, creds: BrokerCredentials) -> str:
        """
        Authenticate with Zerodha.
        
        For production, this requires:
        1. User login via browser to get request token
        2. Exchange request token for access token
        
        Returns:
            Access token string
        """
        if creds.environment == "paper":
            logger.info("Paper mode: returning dummy token")
            return "paper_token"
        
        self._get_kite(creds)  # initialise client / validate credentials
        
        # In production, you would:
        # 1. Generate login URL: kite.login_url()
        # 2. User visits URL, gets request_token
        # 3. Exchange: kite.generate_session(request_token, api_secret=creds.api_secret)
        # 4. Store access_token
        
        logger.info("Zerodha authenticate: use login_url() for production")
        return "manual_auth_required"
    
    def place_order(
        self,
        creds: BrokerCredentials,
        token: str,
        order: Order,
    ) -> OrderResult:
        if creds.environment == "paper":
            logger.info(f"Paper order: {order.side.value} {order.quantity} {order.symbol}")
            return OrderResult(
                success=True,
                order_id=f"PAPER_{np.random.randint(1000000)}",
                status="COMPLETE",
                timestamp=datetime.now(),
            )
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        
        try:
            params = {
                "tradingsymbol": order.symbol,
                "exchange": order.exchange.value,
                "transaction_type": order.side.value,
                "quantity": order.quantity,
                "order_type": order.order_type.value,
                "product": order.product_type.value,
            }
            if order.price is not None:
                params["price"] = order.price
            if order.trigger_price is not None:
                params["trigger_price"] = order.trigger_price
            if order.tag:
                params["tag"] = order.tag
            
            response = kite.place_order(variety=kite.VARIETY_REGULAR, **params)
            return OrderResult(
                success=True,
                order_id=response["order_id"],
                status="PENDING",
                timestamp=datetime.now(),
            )
        except Exception as e:
            logger.error(f"Zerodha place_order failed: {e}")
            return OrderResult(success=False, message=str(e))
    
    def cancel_order(
        self,
        creds: BrokerCredentials,
        token: str,
        order_id: str,
    ) -> OrderResult:
        if creds.environment == "paper":
            return OrderResult(success=True, order_id=order_id, status="CANCELLED")
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        
        try:
            kite.cancel_order(variety=kite.VARIETY_REGULAR, order_id=order_id)
            return OrderResult(success=True, order_id=order_id, status="CANCELLED")
        except Exception as e:
            return OrderResult(success=False, order_id=order_id, message=str(e))
    
    def get_orders(self, creds: BrokerCredentials, token: str) -> List[Dict]:
        if creds.environment == "paper":
            return []
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        return kite.orders()
    
    def get_positions(self, creds: BrokerCredentials, token: str) -> List[Position]:
        if creds.environment == "paper":
            return []
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        
        positions = kite.positions()
        day_positions = positions.get("day", [])
        
        result = []
        for p in day_positions:
            result.append(Position(
                symbol=p["tradingsymbol"],
                exchange=p["exchange"],
                quantity=p["quantity"],
                average_price=p["average_price"],
                product_type=p["product"],
                pnl=p.get("pnl", 0.0),
                last_price=p.get("last_price", 0.0),
            ))
        return result
    
    def get_holdings(self, creds: BrokerCredentials, token: str) -> List[Dict]:
        if creds.environment == "paper":
            return []
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        return kite.holdings()
    
    def get_funds(self, creds: BrokerCredentials, token: str) -> Funds:
        if creds.environment == "paper":
            return Funds(
                available_cash=self._profile.default_paper_balance,
                used_margin=0.0,
                opening_balance=self._profile.default_paper_balance,
            )
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        
        margins = kite.margins()
        equity = margins.get("equity", {})
        return Funds(
            available_cash=equity.get("available", {}).get("cash", 0.0),
            used_margin=equity.get("utilised", {}).get("debits", 0.0),
            opening_balance=equity.get("available", {}).get("opening_balance", 0.0),
            net_pnl=equity.get("net", 0.0),
        )
    
    def get_ltp(
        self,
        creds: BrokerCredentials,
        token: str,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> float:
        if creds.environment == "paper":
            # Use yfinance for paper trading LTP
            try:
                import yfinance as yf
                ticker = yf.Ticker(f"{symbol}.NS")
                return ticker.info.get("regularMarketPrice", 0.0)
            except Exception:
                return 0.0
        
        kite = self._get_kite(creds)
        kite.set_access_token(token)
        
        instrument = f"{exchange.value}:{symbol}"
        ltp_data = kite.ltp([instrument])
        return ltp_data.get(instrument, {}).get("last_price", 0.0)

# ------------------------------------------------------------------ #
# Paper Trading Adapter
# ------------------------------------------------------------------ #

class PaperBrokerAdapter(BrokerAdapter):
    """
    Paper trading adapter that simulates fills against real market prices.
    
    Uses yfinance for price data. Tracks positions, P&L, and equity curve.
    """
    
    def __init__(self, initial_balance: float = 1_000_000.0):
        self._profile = BrokerProfile(
            id="paper",
            display_name="Paper Trading",
            region="IN",
            currency="INR",
            exchanges=["NSE", "BSE"],
            default_paper_balance=initial_balance,
        )
        self.balance = initial_balance
        self.used_margin = 0.0
        self.positions: Dict[str, Position] = {}
        self.orders: List[Dict] = []
        self.trade_history: List[Dict] = []
        self.order_counter = 0
    
    @property
    def profile(self) -> BrokerProfile:
        return self._profile
    
    def authenticate(self, creds: BrokerCredentials) -> str:
        return "paper_token"
    
    def _get_price(self, symbol: str) -> float:
        """Get current price from yfinance."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(f"{symbol}.NS")
            hist = ticker.history(period="1d")
            if not hist.empty:
                return float(hist["Close"].iloc[-1])
        except Exception as e:
            logger.debug(f"yfinance price fetch failed for {symbol}: {e}")
        return 100.0  # Fallback
    
    def place_order(
        self,
        creds: BrokerCredentials,
        token: str,
        order: Order,
    ) -> OrderResult:
        self.order_counter += 1
        order_id = f"PAPER_{self.order_counter:06d}"
        
        price = self._get_price(order.symbol)
        trade_value = price * order.quantity
        
        # Margin only gates BUYs (you need buying power to open/increase a long).
        # Selling raises cash and must never be blocked for "insufficient funds"
        # - applying the buy-side check to sells was a bug that blocked exits
        # during rebalances and starved subsequent buys of funds.
        if order.side == OrderSide.Buy:
            margin_required = (trade_value * 0.2
                               if order.product_type == ProductType.Intraday
                               else trade_value)
            if self.balance < margin_required:
                return OrderResult(
                    success=False,
                    message=f"Insufficient funds: need INR {margin_required:.2f}, have INR {self.balance:.2f}",
                )
            self.balance -= margin_required
            self.used_margin += margin_required
        
        # Track position
        key = f"{order.symbol}:{order.exchange.value}:{order.product_type.value}"
        if key not in self.positions:
            self.positions[key] = Position(
                symbol=order.symbol,
                exchange=order.exchange.value,
                quantity=0,
                average_price=0.0,
                product_type=order.product_type.value,
            )
        
        pos = self.positions[key]
        if order.side == OrderSide.Buy:
            # Update average price
            total_value = pos.quantity * pos.average_price + trade_value
            pos.quantity += order.quantity
            pos.average_price = total_value / pos.quantity if pos.quantity > 0 else 0
        else:
            # Selling: release the margin locked at purchase (the cost basis) and
            # credit the full sale proceeds back to cash. Realized P&L is simply
            # proceeds minus cost basis; crediting only the P&L (as an earlier
            # version did) silently destroyed the principal on every sell and
            # left the margin locked forever, starving later buys of funds.
            qty_closed = min(order.quantity, pos.quantity)
            cost_basis = pos.average_price * qty_closed
            pnl = (price - pos.average_price) * qty_closed
            self.balance += cost_basis + pnl          # == proceeds for the closed qty
            self.used_margin = max(0.0, self.used_margin - cost_basis)
            pos.quantity -= order.quantity
            self.trade_history.append({
                "symbol": order.symbol,
                "side": order.side.value,
                "quantity": order.quantity,
                "price": price,
                "pnl": pnl,
                "timestamp": datetime.now().isoformat(),
            })
        
        pos.last_price = price
        
        order_record = {
            "order_id": order_id,
            "symbol": order.symbol,
            "side": order.side.value,
            "quantity": order.quantity,
            "price": price,
            "status": "COMPLETE",
            "timestamp": datetime.now().isoformat(),
        }
        self.orders.append(order_record)
        
        logger.info(f"Paper trade: {order.side.value} {order.quantity} {order.symbol} @ Rs {price:.2f}")
        
        return OrderResult(
            success=True,
            order_id=order_id,
            status="COMPLETE",
            timestamp=datetime.now(),
        )
    
    def cancel_order(self, creds: BrokerCredentials, token: str, order_id: str) -> OrderResult:
        return OrderResult(success=True, order_id=order_id, status="CANCELLED")
    
    def get_orders(self, creds: BrokerCredentials, token: str) -> List[Dict]:
        return self.orders
    
    def get_positions(self, creds: BrokerCredentials, token: str) -> List[Position]:
        return list(self.positions.values())
    
    def get_holdings(self, creds: BrokerCredentials, token: str) -> List[Dict]:
        return []
    
    def get_funds(self, creds: BrokerCredentials, token: str) -> Funds:
        return Funds(
            available_cash=self.balance,
            used_margin=self.used_margin,
            opening_balance=self._profile.default_paper_balance,
            net_pnl=sum(t.get("pnl", 0) for t in self.trade_history),
        )
    
    def get_ltp(self, creds: BrokerCredentials, token: str, symbol: str, exchange: Exchange = Exchange.NSE) -> float:
        return self._get_price(symbol)
    
    def get_equity_curve(self) -> List[Dict]:
        """Return equity curve for analysis."""
        initial = self._profile.default_paper_balance
        current = self.balance + sum(
            p.quantity * p.last_price for p in self.positions.values()
        )
        return [
            {"timestamp": datetime.now().isoformat(), "equity": current},
            {"initial": initial},
        ]
    
    def get_trade_summary(self) -> Dict:
        """Return summary of paper trading performance."""
        if not self.trade_history:
            return {"total_trades": 0, "net_pnl": 0.0}
        
        pnls = [t["pnl"] for t in self.trade_history]
        wins = sum(1 for p in pnls if p > 0)
        
        return {
            "total_trades": len(self.trade_history),
            "winning_trades": wins,
            "losing_trades": len(self.trade_history) - wins,
            "win_rate": wins / len(self.trade_history) if self.trade_history else 0,
            "gross_profit": sum(p for p in pnls if p > 0),
            "gross_loss": sum(p for p in pnls if p < 0),
            "net_pnl": sum(pnls),
            "avg_pnl": np.mean(pnls) if pnls else 0,
        }

# ------------------------------------------------------------------ #
# Factory
# ------------------------------------------------------------------ #

BROKER_REGISTRY: Dict[str, type[BrokerAdapter]] = {
    "zerodha": ZerodhaAdapter,
    "paper": PaperBrokerAdapter,
}

def get_broker_adapter(broker_id: str, **kwargs) -> BrokerAdapter:
    """
    Factory function to get a broker adapter by ID.
    
    Args:
        broker_id: e.g. "zerodha", "paper"
        **kwargs: Additional arguments for adapter constructor
    
    Returns:
        Configured BrokerAdapter instance
    """
    adapter_class = BROKER_REGISTRY.get(broker_id)
    if adapter_class is None:
        raise ValueError(f"Unknown broker: {broker_id}. Available: {list(BROKER_REGISTRY.keys())}")
    return adapter_class(**kwargs)

def register_broker(broker_id: str, adapter_class: type[BrokerAdapter]) -> None:
    """Register a new broker adapter."""
    BROKER_REGISTRY[broker_id] = adapter_class
