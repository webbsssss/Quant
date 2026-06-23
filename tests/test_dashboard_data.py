import json
import os

import pandas as pd

from src.dashboard_data import (
    available_universes,
    equity_frame,
    load_annual_returns,
    load_current_targets,
    load_evidence,
    load_survivorship_sweep,
    load_treasury,
    performance_table,
)


def _write_evidence(rd):
    payload = {
        "universe": "midsmall", "cost_tier": "mid",
        "start_date": "2019-01-01", "end_date": "2026-06-01",
        "performance": [
            {"name": "Cross-sectional (top 20%)", "cagr": 0.248, "sharpe": 1.25,
             "max_drawdown": -0.295, "volatility": 0.147},
            {"name": "Buy&Hold NIFTY 50", "cagr": 0.113, "sharpe": 0.27,
             "max_drawdown": -0.384, "volatility": 0.176},
        ],
        "deflated_sharpe": {"deflated_sharpe": 0.99, "psr": 0.998, "sharpe_annual": 1.25, "n_trials": 5},
        "pbo": {"pbo": 0.82, "n_combinations": 252, "n_configs": 5},
        "survivorship": {"breakeven_nifty_pct": 6.0, "breakeven_ew_pct": 3.0},
        "tearsheet": "tearsheet_midsmall.png",
        "equity_curves": {
            "Cross-sectional (top 20%)": {"2019-01-01": 1000000.0, "2019-01-02": 1010000.0},
            "Buy&Hold NIFTY 50": {"2019-01-01": 1000000.0, "2019-01-02": 1005000.0},
        },
    }
    with open(os.path.join(rd, "evidence_midsmall.json"), "w") as f:
        json.dump(payload, f)


def test_load_evidence_and_frames(tmp_path):
    rd = str(tmp_path)
    assert load_evidence("midsmall", results_dir=rd) is None  # missing
    _write_evidence(rd)
    ev = load_evidence("midsmall", results_dir=rd)
    assert ev["universe"] == "midsmall"
    assert "midsmall" in available_universes(results_dir=rd)

    perf = performance_table(ev)
    assert list(perf["name"])[0].startswith("Cross-sectional")

    eq = equity_frame(ev)
    assert eq.shape[1] == 2 and isinstance(eq.index, pd.DatetimeIndex)
    assert eq.index.is_monotonic_increasing


def test_annual_and_sweep(tmp_path):
    rd = str(tmp_path)
    pd.DataFrame({"Strat": [0.1, 0.2]}, index=[2019, 2020]).to_csv(
        os.path.join(rd, "annual_returns_midsmall.csv"))
    a = load_annual_returns("midsmall", results_dir=rd)
    assert list(a.index) == [2019, 2020]

    pd.DataFrame({"haircut_pct": [0, 3, 6], "excess_vs_NIFTY": [0.13, 0.09, 0.06]}).to_csv(
        os.path.join(rd, "survivorship_sweep.csv"), index=False)
    s = load_survivorship_sweep(results_dir=rd)
    assert "excess_vs_NIFTY" in s.columns and len(s) == 3


def test_ohlcv_and_symbols(tmp_path):
    base = str(tmp_path)
    sd = os.path.join(base, "data", "stocks")
    os.makedirs(sd, exist_ok=True)
    idx = pd.bdate_range("2024-01-01", periods=600)
    pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5,
                  "Volume": 1000}, index=idx).to_csv(os.path.join(sd, "ABC.csv"))
    from src.dashboard_data import available_symbols, load_ohlcv
    assert available_symbols(base=base) == ["ABC"]
    df = load_ohlcv("ABC", base=base, lookback_days=252)
    assert len(df) == 252
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert load_ohlcv("ZZZ", base=base).empty


def test_live_targets_and_treasury(tmp_path):
    base = str(tmp_path)
    live = os.path.join(base, "data", "live", "midsmall")
    os.makedirs(live, exist_ok=True)
    pd.DataFrame({
        "run_timestamp": ["2026-06-21T10:00", "2026-06-21T10:00", "2026-06-20T10:00"],
        "rebalance_date": ["2026-06-19", "2026-06-19", "2026-05-30"],
        "symbol": ["SBIN", "LT", "OLD"], "weight": [0.0435, 0.0435, 0.05],
    }).to_csv(os.path.join(live, "signals_log.csv"), index=False)
    tg = load_current_targets("midsmall", base=base)
    assert set(tg["symbol"]) == {"SBIN", "LT"}   # only latest run

    with open(os.path.join(live, "ledger.json"), "w") as f:
        json.dump({"deposits": [{"amount": 500000}], "withdrawals": []}, f)
    with open(os.path.join(live, "paper_state.json"), "w") as f:
        json.dump({"balance": 100000.0, "positions": {
            "SBIN:NSE:CNC": {"symbol": "SBIN", "quantity": 100, "average_price": 800,
                             "last_price": 850, "product_type": "CNC", "exchange": "NSE"}}}, f)
    t = load_treasury("midsmall", base=base)
    assert t["net_invested"] == 500000
    assert abs(t["equity"] - (100000 + 100 * 850)) < 1e-6
    assert t["profit"] == t["equity"] - 500000



# ------------------------------------------------------------------ #
# Live quotes
# ------------------------------------------------------------------ #

import src.dashboard_data as dd


def _reset_quotes():
    dd.clear_quote_cache()


def test_live_quotes_yfinance_path(monkeypatch):
    _reset_quotes()
    monkeypatch.setattr(dd, "_quotes_from_dhan", lambda syms: {})
    monkeypatch.setattr(dd, "_quotes_from_yfinance",
                        lambda syms: {s: {"ltp": 110.0, "prev_close": 100.0, "source": "yfinance"}
                                      for s in syms})
    q = dd.get_live_quotes(["RELIANCE"])
    assert q["RELIANCE"]["ltp"] == 110.0
    assert q["RELIANCE"]["change"] == 10.0
    assert q["RELIANCE"]["pct"] == 10.0
    assert q["RELIANCE"]["source"] == "yfinance"


def test_live_quotes_prefers_dhan(monkeypatch):
    _reset_quotes()
    monkeypatch.setattr(dd, "_quotes_from_dhan",
                        lambda syms: {s: {"ltp": 200.0, "source": "dhan"} for s in syms})
    # yfinance should not be consulted when Dhan covers all symbols.
    monkeypatch.setattr(dd, "_quotes_from_yfinance",
                        lambda syms: (_ for _ in ()).throw(AssertionError("should not be called")))
    monkeypatch.setattr(dd, "_cached_close", lambda sym, base=None: 190.0)
    q = dd.get_live_quotes(["HDFCBANK"])
    assert q["HDFCBANK"]["source"] == "dhan"
    assert q["HDFCBANK"]["ltp"] == 200.0
    assert q["HDFCBANK"]["pct"] == round((200.0 / 190.0 - 1) * 100, 2)


def test_live_quotes_cache_fallback(monkeypatch):
    _reset_quotes()
    monkeypatch.setattr(dd, "_quotes_from_dhan", lambda syms: {})
    monkeypatch.setattr(dd, "_quotes_from_yfinance", lambda syms: {})
    monkeypatch.setattr(dd, "_cached_close", lambda sym, base=None: 50.0)
    q = dd.get_live_quotes(["TCS"])
    assert q["TCS"]["ltp"] == 50.0
    assert q["TCS"]["source"] == "cache"


def test_live_quotes_caches(monkeypatch):
    _reset_quotes()
    calls = {"n": 0}

    def fake_yf(syms):
        calls["n"] += 1
        return {s: {"ltp": 1.0, "prev_close": 1.0, "source": "yfinance"} for s in syms}

    monkeypatch.setattr(dd, "_quotes_from_dhan", lambda syms: {})
    monkeypatch.setattr(dd, "_quotes_from_yfinance", fake_yf)
    dd.get_live_quotes(["INFY"])
    dd.get_live_quotes(["INFY"])
    assert calls["n"] == 1   # second call served from the TTL cache


def test_live_quotes_empty_input():
    _reset_quotes()
    assert dd.get_live_quotes([]) == {}


def test_dhan_creds_none_when_unset(monkeypatch):
    monkeypatch.delenv("DHAN_CLIENT_ID", raising=False)
    monkeypatch.delenv("DHAN_ACCESS_TOKEN", raising=False)
    assert dd._dhan_creds() is None
    # With no creds, the Dhan path returns an empty dict (never raises).
    assert dd._quotes_from_dhan(["RELIANCE"]) == {}
