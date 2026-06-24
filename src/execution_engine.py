"""
Live execution engine.

Converts strategy target weights into broker orders through the unified
BrokerAdapter interface, with multiple hard safety gates:

  * DRY-RUN by default - plans and logs orders but places nothing unless
    explicitly enabled.
  * File kill-switch - presence of a KILL_SWITCH file halts all trading.
  * Market-hours guard, per-order value cap, total-exposure cap, dust filter.
  * Long-only delivery (CNC) - no leverage, no shorting.

It is broker-agnostic: the same logic runs against the paper adapter (default)
or a live broker. Live order placement is gated separately in the CLI behind
explicit confirmation and credentials.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Dict, List, Optional

import pandas as pd

from .allocation import allocate_shares
from .broker_adapter import (
    BrokerAdapter,
    BrokerCredentials,
    Exchange,
    Order,
    OrderResult,
    OrderSide,
    OrderType,
    ProductType,
)

logger = logging.getLogger(__name__)


def is_market_open(now: Optional[datetime] = None) -> bool:
    """True during NSE cash-market hours (Mon-Fri 09:15-15:30 IST).

    Assumes the host clock is IST (the deployment target). Holidays are not
    checked here - the broker rejects holiday orders anyway.
    """
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    return time(9, 15) <= now.time() <= time(15, 30)


@dataclass
class ExecutionConfig:
    dry_run: bool = True                 # plan only; place nothing
    product_type: ProductType = ProductType.Delivery
    exchange: Exchange = Exchange.NSE
    max_order_value: float = 200_000.0   # per-order rupee cap (safety)
    max_total_exposure: float = 1.10     # fraction of capital (rebalance slack)
    min_order_value: float = 1_000.0     # skip dust trades
    market_hours_only: bool = True
    tag: str = "xsec"


@dataclass
class PlannedOrder:
    order: Order
    value: float
    reason: str


@dataclass
class ExecutionReport:
    planned: List[PlannedOrder] = field(default_factory=list)
    placed: List[dict] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    halted_reason: Optional[str] = None
    dry_run: bool = True
    capital: float = 0.0
    reconciliation: Optional[dict] = None


class LiveExecutionEngine:
    def __init__(self, adapter: BrokerAdapter, creds: BrokerCredentials, token: str,
                 config: Optional[ExecutionConfig] = None,
                 kill_switch_path: Optional[str] = None,
                 trade_logger=None):
        self.adapter = adapter
        self.creds = creds
        self.token = token
        self.cfg = config or ExecutionConfig()
        self.kill_switch_path = kill_switch_path
        self.trade_logger = trade_logger

    # ---- state ----
    def current_quantities(self) -> Dict[str, int]:
        """Net quantity per symbol across the broker's reported positions."""
        out: Dict[str, int] = {}
        for p in self.adapter.get_positions(self.creds, self.token):
            out[p.symbol] = out.get(p.symbol, 0) + int(p.quantity)
        return out

    def capital(self) -> float:
        """Total deployable equity = free cash + marked value of positions."""
        funds = self.adapter.get_funds(self.creds, self.token)
        positions_value = sum(
            p.quantity * (p.last_price or p.average_price)
            for p in self.adapter.get_positions(self.creds, self.token)
        )
        return float(funds.available_cash + positions_value)

    def _price(self, symbol: str, price_map: Optional[Dict[str, float]]) -> float:
        if price_map and symbol in price_map and price_map[symbol] > 0:
            return float(price_map[symbol])
        return float(self.adapter.get_ltp(self.creds, self.token, symbol, self.cfg.exchange))

    # ---- planning ----
    def plan_orders(self, target_weights: pd.Series, capital: float,
                    price_map: Optional[Dict[str, float]] = None) -> ExecutionReport:
        """Compute the buy/sell orders to move current positions to target.

        Long-only: negative target weights are ignored (delivery cannot short).
        Positions not in the target are sold down to zero.
        """
        report = ExecutionReport(dry_run=self.cfg.dry_run, capital=capital)
        current = self.current_quantities()
        tw = target_weights[target_weights > 0]
        target_syms = set(tw.index)

        # 1) Exits: hold something not (or no longer) in the target -> sell to 0.
        for sym, qty in current.items():
            if qty > 0 and sym not in target_syms:
                px = self._price(sym, price_map)
                report.planned.append(PlannedOrder(
                    Order(symbol=sym, exchange=self.cfg.exchange, side=OrderSide.Sell,
                          quantity=int(qty), order_type=OrderType.Market,
                          product_type=self.cfg.product_type, tag=self.cfg.tag),
                    value=qty * px, reason="exit (not in target)"))

        # 2) Entries / resizes toward target. Price every name, then size the
        #    whole book together with a budget-aware largest-remainder allocator
        #    (better whole-share fidelity than independent flooring, and it
        #    keeps the most expensive names instead of dropping them at low
        #    capital).
        prices: Dict[str, float] = {}
        for sym in tw.index:
            px = self._price(sym, price_map)
            if px <= 0:
                report.skipped.append(f"{sym}: no price")
                continue
            prices[sym] = px
        target_qty = allocate_shares(tw.to_dict(), prices, capital)
        for sym, w in tw.items():
            px = prices.get(sym)
            if not px:
                continue
            delta = int(target_qty.get(sym, 0)) - current.get(sym, 0)
            if delta == 0:
                continue
            value = abs(delta) * px
            if value < self.cfg.min_order_value:
                report.skipped.append(f"{sym}: below min order value (Rs {value:.0f})")
                continue
            side = OrderSide.Buy if delta > 0 else OrderSide.Sell
            report.planned.append(PlannedOrder(
                Order(symbol=sym, exchange=self.cfg.exchange, side=side,
                      quantity=abs(int(delta)), order_type=OrderType.Market,
                      product_type=self.cfg.product_type, tag=self.cfg.tag),
                value=value, reason=f"rebalance to {w:.4f}"))
        return report

    # ---- reconciliation ----
    def reconcile(self, target_weights: pd.Series, capital: float,
                  price_map: Optional[Dict[str, float]] = None) -> dict:
        """Compare broker-reported positions against the intended target.

        Read-only post-trade check: surfaces per-symbol drift (intended vs
        actual quantity and its rupee value) so unfilled, partially filled, or
        stale positions are caught after a live cycle. Uses the same target-qty
        formula as ``plan_orders`` so "matched" means the book equals the plan.
        """
        current = self.current_quantities()
        tw = target_weights[target_weights > 0]
        target_syms = set(tw.index)
        # Size the intended book with the same allocator plan_orders uses, so
        # "matched" means the broker book equals what the engine would place.
        tgt_prices: Dict[str, float] = {}
        for sym in target_syms:
            px = self._price(sym, price_map)
            if px > 0:
                tgt_prices[sym] = px
        intended_qty = allocate_shares(tw.to_dict(), tgt_prices, capital)
        rows: List[dict] = []
        total_abs_drift_value = 0.0
        for sym in sorted(set(current) | target_syms):
            px = tgt_prices.get(sym) or self._price(sym, price_map)
            held = int(current.get(sym, 0))
            intended = int(intended_qty.get(sym, 0)) if sym in target_syms else 0
            drift = held - intended
            drift_value = abs(drift) * px
            total_abs_drift_value += drift_value
            if drift != 0 or sym in target_syms:
                rows.append({"symbol": sym, "intended_qty": intended,
                             "actual_qty": held, "drift_qty": drift,
                             "drift_value": round(drift_value, 2)})
        n_mismatched = sum(1 for r in rows if r["drift_qty"] != 0)
        return {"matched": n_mismatched == 0,
                "n_mismatched": n_mismatched,
                "total_abs_drift_value": round(total_abs_drift_value, 2),
                "rows": rows}

    # ---- safety ----
    def preflight(self, report: ExecutionReport) -> Optional[str]:
        """Return a halt reason if any hard safety gate fails, else None."""
        if self.kill_switch_path and os.path.exists(self.kill_switch_path):
            return f"KILL_SWITCH present at {self.kill_switch_path}"
        if self.cfg.market_hours_only and not is_market_open():
            return "market closed (NSE 09:15-15:30 IST, Mon-Fri)"
        over = [p for p in report.planned if p.value > self.cfg.max_order_value]
        if over:
            return (f"{len(over)} order(s) exceed max_order_value "
                    f"Rs {self.cfg.max_order_value:,.0f} (e.g. {over[0].order.symbol} "
                    f"Rs {over[0].value:,.0f})")
        buy_value = sum(p.value for p in report.planned
                        if p.order.side == OrderSide.Buy)
        if report.capital > 0 and buy_value > self.cfg.max_total_exposure * report.capital:
            return (f"planned buys Rs {buy_value:,.0f} exceed exposure cap "
                    f"{self.cfg.max_total_exposure:.0%} of Rs {report.capital:,.0f}")
        return None

    # ---- execution ----
    def execute(self, target_weights: pd.Series,
                price_map: Optional[Dict[str, float]] = None) -> ExecutionReport:
        capital = self.capital()
        report = self.plan_orders(target_weights, capital, price_map)

        halt = self.preflight(report)
        if halt:
            report.halted_reason = halt
            logger.warning(f"[execution] HALTED: {halt}")
            return report

        if self.cfg.dry_run:
            logger.info(f"[execution] DRY-RUN: {len(report.planned)} orders planned, none placed.")
            return report

        # Sells first (free up cash), then buys.
        ordered = sorted(report.planned, key=lambda p: 0 if p.order.side == OrderSide.Sell else 1)
        for p in ordered:
            res: OrderResult = self.adapter.place_order(self.creds, self.token, p.order)
            rec = {"symbol": p.order.symbol, "side": p.order.side.value,
                   "quantity": p.order.quantity, "success": res.success,
                   "order_id": res.order_id, "message": res.message,
                   "value": p.value, "ts": datetime.now().isoformat()}
            report.placed.append(rec)
            if self.trade_logger is not None:
                try:
                    self.trade_logger.log_trade(rec)
                except Exception:
                    pass
            if not res.success:
                logger.error(f"[execution] order failed: {p.order.symbol} {res.message}")
        logger.info(f"[execution] placed {sum(1 for r in report.placed if r['success'])}"
                    f"/{len(report.placed)} orders.")

        # Post-trade reconciliation: verify the book now matches the target.
        report.reconciliation = self.reconcile(target_weights, capital, price_map)
        rec = report.reconciliation
        if rec["matched"]:
            logger.info("[execution] post-trade reconciliation OK: positions match target.")
        else:
            logger.warning(
                f"[execution] post-trade reconciliation: {rec['n_mismatched']} name(s) "
                f"off target (total drift Rs {rec['total_abs_drift_value']:,.0f}). "
                f"Review fills before the next cycle.")
        return report
