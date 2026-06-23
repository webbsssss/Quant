"""
Treasury / capital accounting.

Brokers expose no API to move money to a bank account (a deliberate SEBI/AML
control), so "auto-transfer profits" is impossible by design. What we CAN do is
keep an honest ledger of money put in and taken out, mark the account to market,
and compute how much profit is withdrawable - then print the manual steps the
user performs in their broker app.

The ledger is a simple append-only JSON file per account.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CapitalLedger:
    path: str

    def _load(self) -> dict:
        if os.path.exists(self.path):
            with open(self.path) as f:
                return json.load(f)
        return {"deposits": [], "withdrawals": []}

    def _save(self, data: dict) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def deposit(self, amount: float, when: Optional[str] = None) -> None:
        if amount <= 0:
            raise ValueError("deposit amount must be positive")
        d = self._load()
        d["deposits"].append({"date": when or datetime.now().isoformat(timespec="seconds"),
                              "amount": round(float(amount), 2)})
        self._save(d)

    def withdraw(self, amount: float, when: Optional[str] = None) -> None:
        """Record a withdrawal you performed manually in the broker app."""
        if amount <= 0:
            raise ValueError("withdrawal amount must be positive")
        d = self._load()
        d["withdrawals"].append({"date": when or datetime.now().isoformat(timespec="seconds"),
                                "amount": round(float(amount), 2)})
        self._save(d)

    def total_deposited(self) -> float:
        return float(sum(x["amount"] for x in self._load()["deposits"]))

    def total_withdrawn(self) -> float:
        return float(sum(x["amount"] for x in self._load()["withdrawals"]))

    def net_invested(self) -> float:
        """Principal still in the account (deposits minus withdrawals)."""
        return self.total_deposited() - self.total_withdrawn()


def profit_report(equity: float, ledger: CapitalLedger,
                  keep_principal: bool = True) -> dict:
    """Mark-to-market profit and how much is withdrawable.

    By default principal is kept deployed and only profit above net-invested is
    flagged as withdrawable.
    """
    net_invested = ledger.net_invested()
    profit = equity - net_invested
    withdrawable = max(0.0, profit) if keep_principal else max(0.0, equity)
    return {
        "equity": round(equity, 2),
        "total_deposited": round(ledger.total_deposited(), 2),
        "total_withdrawn": round(ledger.total_withdrawn(), 2),
        "net_invested": round(net_invested, 2),
        "profit": round(profit, 2),
        "return_pct": (profit / net_invested if net_invested > 0 else 0.0),
        "withdrawable": round(withdrawable, 2),
    }


def withdrawal_instructions(amount: float, broker: str = "Zerodha") -> List[str]:
    """Manual steps to move money to the bank (no API exists for this)."""
    if amount <= 0:
        return ["No withdrawable profit above principal right now."]
    return [
        f"Withdraw Rs {amount:,.2f} to your verified bank account:",
        f"  1. Open {broker} Console -> Funds -> Withdraw.",
        f"  2. Enter Rs {amount:,.2f} (only your pre-linked bank account is allowed).",
        "  3. Confirm; payout settles by the next working day (T+1).",
        "  NOTE: brokers provide no withdrawal API - this step is manual by "
        "regulation (AML/anti-fraud). Record it with `--withdraw <amount>`.",
    ]
