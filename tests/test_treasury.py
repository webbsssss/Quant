import os

import pytest

from src.treasury import CapitalLedger, profit_report, withdrawal_instructions


def test_ledger_deposit_withdraw_net(tmp_path):
    led = CapitalLedger(os.path.join(str(tmp_path), "ledger.json"))
    led.deposit(500_000)
    led.deposit(200_000)
    led.withdraw(100_000)
    assert led.total_deposited() == 700_000
    assert led.total_withdrawn() == 100_000
    assert led.net_invested() == 600_000


def test_ledger_rejects_nonpositive(tmp_path):
    led = CapitalLedger(os.path.join(str(tmp_path), "ledger.json"))
    with pytest.raises(ValueError):
        led.deposit(0)
    with pytest.raises(ValueError):
        led.withdraw(-5)


def test_profit_report(tmp_path):
    led = CapitalLedger(os.path.join(str(tmp_path), "ledger.json"))
    led.deposit(1_000_000)
    rep = profit_report(1_150_000, led)
    assert rep["net_invested"] == 1_000_000
    assert rep["profit"] == 150_000
    assert abs(rep["return_pct"] - 0.15) < 1e-9
    assert rep["withdrawable"] == 150_000   # principal kept, profit withdrawable

    loss = profit_report(900_000, led)
    assert loss["profit"] == -100_000
    assert loss["withdrawable"] == 0.0      # never "withdraw" into principal/loss


def test_withdrawal_instructions():
    assert "No withdrawable" in withdrawal_instructions(0)[0]
    steps = withdrawal_instructions(50_000, broker="Zerodha")
    assert any("Withdraw" in s for s in steps)
    assert any("manual" in s.lower() for s in steps)
