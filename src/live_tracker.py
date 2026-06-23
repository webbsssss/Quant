"""
Forward out-of-sample tracker.

Starts an un-fakeable live track record: each run generates the strategy's
current target weights from data available *as of that run* and appends them to
an append-only audit log (with the run timestamp). Because the log is written
forward in time and never rewritten, it is proof the positions were chosen
without hindsight - the single most convincing evidence for a skeptic.

The live equity curve itself is recomputed deterministically from inception to
the latest data each run (every weight is point-in-time by construction, so a
re-run reproduces the same path), while the signal log preserves the forward
provenance.

Pure logic is separated from network fetches so it can be tested offline.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

from .cross_sectional import (
    SECTOR_MAP,
    CrossSectionalConfig,
    backtest_weights,
    build_close_panel,
    build_target_weights,
    compute_adv,
    rebalance_dates,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Pure helpers (offline-testable)
# ------------------------------------------------------------------ #

def merge_price_update(existing: Optional[pd.DataFrame], fresh: pd.DataFrame) -> pd.DataFrame:
    """Merge freshly fetched OHLCV rows into an existing frame (dedupe by date).

    Both indices are coerced to tz-naive first - cached CSVs may have been
    saved tz-aware (+05:30) while freshly fetched frames are tz-naive, and
    pandas refuses to combine the two.
    """
    def _naive(df):
        if (df is not None and not df.empty
                and isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None):
            df = df.copy()
            df.index = df.index.tz_localize(None)
        return df

    existing, fresh = _naive(existing), _naive(fresh)
    if fresh is None or fresh.empty:
        return existing if existing is not None else pd.DataFrame()
    if existing is None or existing.empty:
        out = fresh.copy()
    else:
        out = pd.concat([existing, fresh])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def get_inception(live_dir: str, default_date: pd.Timestamp) -> pd.Timestamp:
    """Read the immutable inception date, creating it on first run."""
    os.makedirs(live_dir, exist_ok=True)
    path = os.path.join(live_dir, "inception.txt")
    if os.path.exists(path):
        with open(path) as f:
            return pd.Timestamp(f.read().strip())
    with open(path, "w") as f:
        f.write(pd.Timestamp(default_date).strftime("%Y-%m-%d"))
    return pd.Timestamp(default_date)


def append_signals_log(live_dir: str, run_ts: pd.Timestamp,
                       rebalance_date: pd.Timestamp, weights: pd.Series) -> None:
    """Append the current non-zero target weights to the immutable signal log."""
    os.makedirs(live_dir, exist_ok=True)
    path = os.path.join(live_dir, "signals_log.csv")
    rows = [{
        "run_timestamp": pd.Timestamp(run_ts).isoformat(),
        "rebalance_date": pd.Timestamp(rebalance_date).strftime("%Y-%m-%d"),
        "symbol": sym,
        "weight": round(float(w), 6),
    } for sym, w in weights.items() if abs(w) > 1e-9]
    if not rows:
        return
    df = pd.DataFrame(rows)
    header = not os.path.exists(path)
    df.to_csv(path, mode="a", header=header, index=False)


def compute_live_record(price_dict: Dict[str, pd.DataFrame], inception: pd.Timestamp,
                        asof: pd.Timestamp, cfg: CrossSectionalConfig,
                        market_close: Optional[pd.Series] = None,
                        rf_annual: float = 0.065,
                        initial_capital: float = 1_000_000,
                        cost_model=None):
    """Deterministic live equity from inception..asof plus the latest target weights.

    Returns (PortfolioResult, latest_target_weights, latest_rebalance_date).
    """
    close = build_close_panel(price_dict)
    if close.empty:
        raise ValueError("Empty price panel.")
    adv = compute_adv(price_dict)

    eval_close = close.loc[inception:asof]
    if eval_close.shape[0] < 2:
        raise ValueError("Not enough data since inception to track yet.")

    market_rets = None
    if cfg.use_residual_momentum:
        market_rets = (market_close.reindex(close.index).ffill().pct_change()
                       if market_close is not None else close.pct_change().mean(axis=1))
    sector_map = SECTOR_MAP if cfg.sector_neutral else None

    rebals = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, cfg.rebalance)]
    # Ensure the most recent date is a (latest) rebalance so we always emit a
    # current target, even mid-month.
    last = pd.Timestamp(eval_close.index[-1])
    if not rebals or rebals[-1] != last:
        rebals.append(last)

    tw = build_target_weights(close, rebals, cfg, market_rets=market_rets,
                              sector_map=sector_map)
    if tw.empty:
        raise ValueError("No tradeable rebalances yet (insufficient history/names).")

    res = backtest_weights(eval_close, tw, adv, cfg, rf_annual=rf_annual,
                           initial_capital=initial_capital, cost_model=cost_model)
    latest_date = tw.index[-1]
    latest_weights = tw.loc[latest_date]
    latest_weights = latest_weights[latest_weights.abs() > 1e-9]
    return res, latest_weights, latest_date


# ------------------------------------------------------------------ #
# Network: incremental price refresh
# ------------------------------------------------------------------ #

def refresh_prices(symbols: List[str], data_dir: str,
                   loader=None) -> Dict[str, pd.DataFrame]:
    """Incrementally fetch recent OHLCV per symbol and merge into the CSV cache.

    Returns the loaded (updated) price_dict. Network errors per symbol are
    logged and skipped; symbols already cached still load from disk.
    """
    import yfinance as yf
    stocks_dir = os.path.join(data_dir, "stocks")
    os.makedirs(stocks_dir, exist_ok=True)
    out: Dict[str, pd.DataFrame] = {}

    for sym in symbols:
        path = os.path.join(stocks_dir, f"{sym}.csv")
        existing = None
        if os.path.exists(path):
            try:
                existing = pd.read_csv(path, index_col=0, parse_dates=True)
            except Exception:
                existing = None
        try:
            start = None
            if existing is not None and not existing.empty:
                start = (existing.index.max() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            hist = yf.Ticker(f"{sym}.NS").history(start=start) if start else \
                yf.Ticker(f"{sym}.NS").history(period="2y")
            if hist is not None and not hist.empty:
                if hist.index.tz is not None:
                    hist.index = hist.index.tz_localize(None)
                merged = merge_price_update(existing, hist)
                merged.to_csv(path)
                out[sym] = merged
            elif existing is not None:
                out[sym] = existing
        except Exception as e:
            logger.warning(f"Price refresh failed for {sym}: {e}")
            if existing is not None:
                out[sym] = existing
    return out


def refresh_index(data_dir: str) -> Optional[pd.Series]:
    """Refresh the NIFTY 50 index cache and return its close series."""
    import yfinance as yf
    path = os.path.join(data_dir, "macro", "nifty50_index.csv")
    try:
        existing = (pd.read_csv(path, index_col=0, parse_dates=True)
                    if os.path.exists(path) else None)
        start = None
        if existing is not None and not existing.empty:
            start = (existing.index.max() - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        hist = yf.Ticker("^NSEI").history(start=start) if start else \
            yf.Ticker("^NSEI").history(period="10y")
        if hist is not None and not hist.empty:
            if hist.index.tz is not None:
                hist.index = hist.index.tz_localize(None)
            merged = merge_price_update(existing, hist)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            merged[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)
            return merged["Close"]
        if existing is not None and "Close" in existing.columns:
            return existing["Close"]
    except Exception as e:
        logger.warning(f"Index refresh failed: {e}")
    return None
