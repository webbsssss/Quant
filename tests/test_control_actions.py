"""Tests for the control center pure helpers."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import control_actions as ca


def test_credentials_present(monkeypatch):
    monkeypatch.delenv("DHAN_CLIENT_ID", raising=False)
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    assert ca.dhan_credentials_present() is False
    monkeypatch.setenv("DHAN_CLIENT_ID", "C1")
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "TOK")
    assert ca.dhan_credentials_present() is True


def test_broker_status_paper_vs_live(monkeypatch):
    monkeypatch.delenv("DHAN_CLIENT_ID", raising=False)
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    s = ca.broker_status()
    assert s["live_ready"] is False
    assert s["mode"] == "Paper"

    monkeypatch.setenv("DHAN_CLIENT_ID", "C1")
    monkeypatch.setenv("DHAN_ACCESS_TOKEN", "TOK")
    s = ca.broker_status()
    assert s["live_ready"] is True
    assert "Dhan" in s["mode"]


def test_compute_rebalance_fresh_portfolio():
    # No current holdings: every target becomes a BUY sized to its weight.
    targets = {"AAA": 0.5, "BBB": 0.5}
    prices = {"AAA": 100.0, "BBB": 200.0}
    orders = ca.compute_rebalance(targets, current_qty={}, prices=prices, capital=100000)
    by_sym = {o["symbol"]: o for o in orders}
    assert by_sym["AAA"]["side"] == "BUY"
    assert by_sym["AAA"]["quantity"] == 500   # 50,000 / 100
    assert by_sym["BBB"]["quantity"] == 250   # 50,000 / 200


def test_compute_rebalance_exits_untargeted():
    # CCC is held but not in target -> full exit.
    targets = {"AAA": 1.0}
    prices = {"AAA": 100.0, "CCC": 50.0}
    orders = ca.compute_rebalance(targets, current_qty={"CCC": 20}, prices=prices, capital=100000)
    exits = [o for o in orders if o["symbol"] == "CCC"]
    assert exits and exits[0]["side"] == "SELL"
    assert exits[0]["quantity"] == 20
    assert "exit" in exits[0]["reason"]


def test_compute_rebalance_resizes_existing():
    # Hold 100 AAA, target wants 200 -> BUY 100 more.
    targets = {"AAA": 1.0}
    prices = {"AAA": 100.0}
    orders = ca.compute_rebalance(targets, current_qty={"AAA": 100}, prices=prices, capital=20000)
    assert len(orders) == 1
    assert orders[0]["side"] == "BUY"
    assert orders[0]["quantity"] == 100


def test_compute_rebalance_filters_dust():
    # A 1-share delta on a cheap stock is below the min order value.
    targets = {"AAA": 1.0}
    prices = {"AAA": 10.0}
    orders = ca.compute_rebalance(targets, current_qty={"AAA": 999}, prices=prices,
                                  capital=10000, min_order_value=1000.0)
    assert orders == []


def test_compute_rebalance_skips_missing_price():
    orders = ca.compute_rebalance({"AAA": 1.0}, current_qty={}, prices={}, capital=10000)
    assert orders == []


def test_fund_steps_mention_dhan_and_amount():
    add = ca.add_funds_steps(50000)
    assert any("Money tab" in s for s in add)
    assert any("50,000" in s for s in add)
    wd = ca.withdraw_funds_steps(12345.67)
    assert any("Withdraw Money" in s for s in wd)
    assert any("12,345" in s for s in wd)
    assert any("payout API" in s for s in wd)
