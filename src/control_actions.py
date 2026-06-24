"""Pure helpers for the control center UI.

The Streamlit page is hard to test headless, so the logic that decides *what*
would happen (rebalance orders, fund-movement steps, broker readiness) lives
here as plain functions with unit tests. The UI layer just renders these.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from .allocation import allocate_shares

# Dhan app deep links for the manual money-movement steps (no payout API exists).
DHAN_FUNDS_URL = "https://web.dhan.co"
DHAN_ADD_FUNDS_HELP = "https://dhan.co/support/payments-and-money/fund-addition/"


def dhan_credentials_present() -> bool:
    """True if both Dhan env credentials are set."""
    return bool(os.environ.get("DHAN_CLIENT_ID") and os.environ.get("DHAN_ACCESS_TOKEN"))


def broker_status() -> Dict[str, object]:
    """Summarise which execution path the control center will use."""
    live = dhan_credentials_present()
    return {
        "live_ready": live,
        "mode": "Dhan (live)" if live else "Paper",
        "detail": ("Dhan credentials detected; live order routing is available "
                   "behind an explicit confirmation."
                   if live else
                   "No Dhan credentials set. Running in paper mode. Set "
                   "DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN to enable live trading."),
    }


def compute_rebalance(target_weights: Dict[str, float],
                      current_qty: Dict[str, int],
                      prices: Dict[str, float],
                      capital: float,
                      min_order_value: float = 1000.0) -> List[Dict]:
    """Orders needed to move current holdings to the target weights.

    Long-only: positions not in the target are sold to zero; held names are
    resized to their target notional. Mirrors the execution engine's planning
    so the UI preview matches what the engine would actually do. Returns a list
    of {symbol, side, quantity, value, reason}, dust trades filtered out.
    """
    orders: List[Dict] = []
    targets = {s: w for s, w in target_weights.items() if w and w > 0}

    # Exits first: held but not in target.
    for sym, qty in current_qty.items():
        if qty > 0 and sym not in targets:
            px = prices.get(sym, 0.0)
            orders.append({"symbol": sym, "side": "SELL", "quantity": int(qty),
                           "value": round(qty * px, 2), "reason": "exit (not in target)"})

    # Entries / resizes toward target, sized with the same budget-aware
    # allocator the engine uses so the preview matches what would be placed.
    priced = {s: prices[s] for s in targets if prices.get(s, 0.0) > 0}
    target_qty = allocate_shares(targets, priced, capital)
    for sym, w in targets.items():
        px = prices.get(sym, 0.0)
        if px <= 0:
            continue
        delta = int(target_qty.get(sym, 0)) - int(current_qty.get(sym, 0))
        if delta == 0:
            continue
        value = abs(delta) * px
        if value < min_order_value:
            continue
        orders.append({"symbol": sym, "side": "BUY" if delta > 0 else "SELL",
                       "quantity": abs(delta), "value": round(value, 2),
                       "reason": f"rebalance to {w:.4f}"})
    return orders


def add_funds_steps(amount: Optional[float] = None) -> List[str]:
    """Manual steps to add money to the Dhan trading account."""
    amt = f"Rs {amount:,.0f}" if amount else "the amount"
    return [
        f"Open Dhan ({DHAN_FUNDS_URL}) -> Money tab -> Add Funds.",
        f"Transfer {amt} via UPI, Netbanking, or IMPS/NEFT/RTGS (free at Dhan).",
        "Funds usually reflect within a few minutes for UPI/Netbanking.",
        "Then refresh this page; the balance reads from the broker.",
    ]


def withdraw_funds_steps(amount: Optional[float] = None) -> List[str]:
    """Manual steps to withdraw money to the linked bank account."""
    amt = f"Rs {amount:,.2f}" if amount else "the amount"
    return [
        f"Open Dhan ({DHAN_FUNDS_URL}) -> Money tab -> Withdraw Money.",
        f"Enter {amt} (minimum Rs 100) and pick your linked bank account.",
        "Confirm the request; payouts settle to your bank by the next working day.",
        "Withdrawal is manual by regulation (brokers expose no payout API).",
        "Record it in the ledger: python main.py --withdraw <amount> "
        "--trade-universe <universe>.",
    ]
