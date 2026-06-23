"""
SQLite-backed trade and decision logging.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Schema
# ------------------------------------------------------------------ #

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,          -- BUY, SELL, HOLD
    confidence REAL,
    signal_strength REAL,
    model_name TEXT,
    features TEXT                  -- JSON dict
);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,            -- BUY, SELL
    quantity INTEGER,
    price REAL,
    notional REAL,
    broker TEXT,
    mode TEXT,                     -- paper, live
    order_id TEXT
);

CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    portfolio_value REAL,
    cash REAL,
    drawdown_pct REAL,
    num_positions INTEGER
);

CREATE TABLE IF NOT EXISTS risk_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,      -- kill_switch, circuit_breaker, etc.
    reason TEXT,
    portfolio_value REAL
);
"""

# ------------------------------------------------------------------ #
# Logger
# ------------------------------------------------------------------ #

class TradeLogger:
    """
    SQLite-backed logger for trading decisions, trades, snapshots, and risk events.

    Usage:
        log = TradeLogger("data/trading_log.db")
        log.log_decision("RELIANCE", "BUY", confidence=0.82, signal_strength=0.05)
        log.log_trade("RELIANCE", "BUY", 10, 2500.0, notional=25000.0)
        log.log_snapshot(portfolio_value=100000.0, cash=75000.0)
    """

    def __init__(self, db_path: str = "data/trading_log.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    # --- Decisions ---

    def log_decision(
        self,
        symbol: str,
        action: str,
        confidence: Optional[float] = None,
        signal_strength: Optional[float] = None,
        model_name: Optional[str] = None,
        features: Optional[Dict] = None,
    ) -> int:
        """Log a trading decision/signal. Returns row id."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO decisions (timestamp, symbol, action, confidence, signal_strength, model_name, features)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(),
                    symbol,
                    action,
                    confidence,
                    signal_strength,
                    model_name,
                    json.dumps(features) if features else None,
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_decisions(self, symbol: Optional[str] = None, limit: int = 100) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if symbol:
                rows = conn.execute(
                    "SELECT * FROM decisions WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?",
                    (symbol, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM decisions ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Trades ---

    def log_trade(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        notional: Optional[float] = None,
        broker: str = "paper",
        mode: str = "paper",
        order_id: Optional[str] = None,
    ) -> int:
        """Log an executed trade. Returns row id."""
        if notional is None:
            notional = quantity * price
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO trades (timestamp, symbol, side, quantity, price, notional, broker, mode, order_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(),
                    symbol,
                    side,
                    quantity,
                    price,
                    notional,
                    broker,
                    mode,
                    order_id,
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_trades(self, symbol: Optional[str] = None, limit: int = 100) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if symbol:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE symbol = ? ORDER BY timestamp DESC LIMIT ?",
                    (symbol, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trades ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_trade_summary(self) -> Dict:
        """Summary statistics of all trades."""
        with sqlite3.connect(self.db_path) as conn:
            total = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
            buy_notional = conn.execute(
                "SELECT COALESCE(SUM(notional), 0) FROM trades WHERE side = 'BUY'"
            ).fetchone()[0]
            sell_notional = conn.execute(
                "SELECT COALESCE(SUM(notional), 0) FROM trades WHERE side = 'SELL'"
            ).fetchone()[0]
            return {
                "total_trades": total,
                "buy_notional": buy_notional,
                "sell_notional": sell_notional,
                "net_notional": sell_notional - buy_notional,
            }

    # --- Snapshots ---

    def log_snapshot(
        self,
        portfolio_value: float,
        cash: float,
        drawdown_pct: Optional[float] = None,
        num_positions: int = 0,
    ) -> int:
        """Log a portfolio snapshot. Returns row id."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO snapshots (timestamp, portfolio_value, cash, drawdown_pct, num_positions)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(),
                    portfolio_value,
                    cash,
                    drawdown_pct,
                    num_positions,
                ),
            )
            conn.commit()
            return cursor.lastrowid

    def get_snapshots(self, limit: int = 100) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM snapshots ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Risk Events ---

    def log_risk_event(
        self,
        event_type: str,
        reason: str,
        portfolio_value: Optional[float] = None,
    ) -> int:
        """Log a risk event (kill-switch, circuit breaker, etc.)."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO risk_events (timestamp, event_type, reason, portfolio_value)
                VALUES (?, ?, ?, ?)
                """,
                (datetime.now().isoformat(), event_type, reason, portfolio_value),
            )
            conn.commit()
            return cursor.lastrowid

    def get_risk_events(self, limit: int = 100) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM risk_events ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
