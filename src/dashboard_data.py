"""
Dashboard data access layer.

Pure functions that read the artifacts produced by the CLI (evidence packs,
survivorship sweep, live signal logs, treasury ledgers). Kept separate from the
Streamlit rendering so they can be unit-tested without a UI. Every loader
tolerates missing files and returns None / empty rather than raising, so the
dashboard degrades gracefully before the pipelines have been run.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import pandas as pd


def _results_dir(base: Optional[str] = None) -> str:
    base = base or os.path.dirname(os.path.abspath(__file__))
    # src/ -> project root -> data/results
    root = os.path.dirname(base) if os.path.basename(base) == "src" else base
    return os.path.join(root, "data", "results")


def _live_dir(universe: str, base: Optional[str] = None) -> str:
    base = base or os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(base) if os.path.basename(base) == "src" else base
    return os.path.join(root, "data", "live", universe)


def load_evidence(universe: str, results_dir: Optional[str] = None) -> Optional[dict]:
    """Per-universe evidence summary (KPIs, diagnostics, survivorship, curves)."""
    rd = results_dir or _results_dir()
    path = os.path.join(rd, f"evidence_{universe}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def equity_frame(evidence: Optional[dict]) -> pd.DataFrame:
    """Wide DataFrame (date index, one column per curve) from an evidence dict."""
    if not evidence or "equity_curves" not in evidence:
        return pd.DataFrame()
    cols = {}
    for name, series in evidence["equity_curves"].items():
        s = pd.Series(series, dtype=float)
        s.index = pd.to_datetime(s.index)
        cols[name] = s.sort_index()
    return pd.DataFrame(cols).sort_index()


def performance_table(evidence: Optional[dict]) -> pd.DataFrame:
    if not evidence or "performance" not in evidence:
        return pd.DataFrame()
    return pd.DataFrame(evidence["performance"])


def load_annual_returns(universe: str, results_dir: Optional[str] = None) -> pd.DataFrame:
    rd = results_dir or _results_dir()
    path = os.path.join(rd, f"annual_returns_{universe}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0)
        df.index = df.index.astype(int)
        return df
    except Exception:
        return pd.DataFrame()


def load_survivorship_sweep(results_dir: Optional[str] = None) -> pd.DataFrame:
    rd = results_dir or _results_dir()
    path = os.path.join(rd, "survivorship_sweep.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def load_current_targets(universe: str, base: Optional[str] = None) -> pd.DataFrame:
    """Latest target weights from the forward signal log (most recent run)."""
    path = os.path.join(_live_dir(universe, base), "signals_log.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        if df.empty:
            return df
        latest = df[df["run_timestamp"] == df["run_timestamp"].max()]
        return latest[["symbol", "weight"]].sort_values("weight", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def load_live_equity(universe: str, base: Optional[str] = None) -> pd.Series:
    path = os.path.join(_live_dir(universe, base), "equity.csv")
    if not os.path.exists(path):
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(path, index_col=0)
        s = df.iloc[:, 0]
        s.index = pd.to_datetime(s.index)
        return s.sort_index()
    except Exception:
        return pd.Series(dtype=float)


def load_treasury(universe: str, base: Optional[str] = None) -> dict:
    """Ledger + paper equity summary for the treasury panel."""
    live = _live_dir(universe, base)
    out = {"total_deposited": 0.0, "total_withdrawn": 0.0, "net_invested": 0.0,
           "equity": 0.0, "profit": 0.0, "withdrawable": 0.0, "positions": []}
    led_path = os.path.join(live, "ledger.json")
    if os.path.exists(led_path):
        try:
            with open(led_path) as f:
                d = json.load(f)
            out["total_deposited"] = float(sum(x["amount"] for x in d.get("deposits", [])))
            out["total_withdrawn"] = float(sum(x["amount"] for x in d.get("withdrawals", [])))
            out["net_invested"] = out["total_deposited"] - out["total_withdrawn"]
        except Exception:
            pass
    paper_path = os.path.join(live, "paper_state.json")
    if os.path.exists(paper_path):
        try:
            with open(paper_path) as f:
                p = json.load(f)
            pos_value = sum(v.get("quantity", 0) * (v.get("last_price") or v.get("average_price") or 0)
                            for v in p.get("positions", {}).values())
            out["equity"] = float(p.get("balance", 0.0) + pos_value)
            out["positions"] = [
                {"symbol": v.get("symbol"), "quantity": v.get("quantity"),
                 "avg_price": v.get("average_price"), "last_price": v.get("last_price"),
                 "value": v.get("quantity", 0) * (v.get("last_price") or v.get("average_price") or 0)}
                for v in p.get("positions", {}).values() if v.get("quantity", 0) != 0
            ]
        except Exception:
            pass
    else:
        out["equity"] = out["net_invested"]
    out["profit"] = out["equity"] - out["net_invested"]
    out["withdrawable"] = max(0.0, out["profit"])
    return out


def available_universes(results_dir: Optional[str] = None) -> List[str]:
    rd = results_dir or _results_dir()
    found = []
    for u in ("midsmall", "extended"):
        if os.path.exists(os.path.join(rd, f"evidence_{u}.json")):
            found.append(u)
    return found


def _stocks_dir(base: Optional[str] = None) -> str:
    base = base or os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(base) if os.path.basename(base) == "src" else base
    return os.path.join(root, "data", "stocks")


def available_symbols(base: Optional[str] = None) -> List[str]:
    """Symbols with cached OHLCV (for the terminal ticker picker)."""
    d = _stocks_dir(base)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith(".csv"))


def load_ohlcv(symbol: str, base: Optional[str] = None,
               lookback_days: int = 504) -> pd.DataFrame:
    """Load a symbol's cached daily OHLCV (tz-naive), trimmed to lookback_days."""
    path = os.path.join(_stocks_dir(base), f"{symbol}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep].dropna()
        return df.tail(lookback_days)
    except Exception:
        return pd.DataFrame()


# ------------------------------------------------------------------ #
# Live quotes (Dhan when configured, else yfinance, else cached close)
# ------------------------------------------------------------------ #

_QUOTE_TTL_SECONDS = 20
_quote_cache: dict = {}


def _dhan_creds():
    """Return (client_id, access_token) from the environment, or None."""
    cid = os.environ.get("DHAN_CLIENT_ID")
    tok = os.environ.get("DHAN_ACCESS_TOKEN")
    return (cid, tok) if (cid and tok) else None


def _cached_close(symbol: str, base: Optional[str] = None) -> Optional[float]:
    df = load_ohlcv(symbol, base=base, lookback_days=2)
    if df.empty or "Close" not in df.columns:
        return None
    return float(df["Close"].iloc[-1])


def _quotes_from_dhan(symbols: List[str]) -> dict:
    """Live LTPs via the Dhan adapter. Empty dict if creds/SDK unavailable."""
    creds = _dhan_creds()
    if not creds:
        return {}
    try:
        from .broker_adapter import get_broker_adapter, BrokerCredentials, Exchange
        adapter = get_broker_adapter("dhan")
        bc = BrokerCredentials(api_key=creds[1], api_secret="", client_id=creds[0],
                               environment="live")
        token = adapter.authenticate(bc)
        out = {}
        for sym in symbols:
            ltp = adapter.get_ltp(bc, token, sym, Exchange.NSE)
            if ltp:
                out[sym] = {"ltp": float(ltp), "source": "dhan"}
        return out
    except Exception:
        return {}


def _quotes_from_yfinance(symbols: List[str]) -> dict:
    """Live-ish LTP + previous close via yfinance (no auth). Best-effort."""
    try:
        import yfinance as yf
    except Exception:
        return {}
    out = {}
    for sym in symbols:
        try:
            hist = yf.Ticker(f"{sym}.NS").history(period="2d")
            if hist.empty:
                continue
            ltp = float(hist["Close"].iloc[-1])
            prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else ltp
            out[sym] = {"ltp": ltp, "prev_close": prev, "source": "yfinance"}
        except Exception:
            continue
    return out


def get_live_quotes(symbols: List[str], base: Optional[str] = None) -> dict:
    """Latest quote per symbol: {symbol: {ltp, prev_close, change, pct, source}}.

    Tries Dhan (if DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN are set), then yfinance,
    then the last cached close. Cached briefly so rapid dashboard refreshes do
    not re-hit the data source. Returns only the symbols it could price.
    """
    import time
    symbols = [s for s in symbols if s]
    if not symbols:
        return {}

    key = ",".join(sorted(symbols))
    hit = _quote_cache.get(key)
    if hit and (time.time() - hit[0]) < _QUOTE_TTL_SECONDS:
        return hit[1]

    quotes = _quotes_from_dhan(symbols)
    missing = [s for s in symbols if s not in quotes]
    if missing:
        quotes.update(_quotes_from_yfinance(missing))

    # Anything still unpriced falls back to the last cached close.
    for sym in symbols:
        if sym not in quotes:
            close = _cached_close(sym, base=base)
            if close is not None:
                quotes[sym] = {"ltp": close, "source": "cache"}

    # Derive change / pct where a previous close is available.
    for sym, q in quotes.items():
        prev = q.get("prev_close")
        if prev is None:
            prev = _cached_close(sym, base=base)
        if prev:
            q["prev_close"] = prev
            q["change"] = round(q["ltp"] - prev, 2)
            q["pct"] = round((q["ltp"] / prev - 1) * 100, 2)

    _quote_cache[key] = (time.time(), quotes)
    return quotes


def clear_quote_cache() -> None:
    _quote_cache.clear()
