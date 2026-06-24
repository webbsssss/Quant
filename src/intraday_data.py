"""Intraday OHLCV data for the (experimental) intraday research track.

Free intraday history is limited: yfinance caps the lookback per interval
(roughly 1m -> 7 days; 2m/5m/15m/30m/90m -> 60 days; 60m/1h -> 730 days). Any
backtest on this track is therefore a short-window, indicative study only - a
production intraday strategy would need a paid, survivorship-clean intraday
feed. Bars are cached under data/intraday/ so research runs are reproducible and
can be re-run offline.

This module deliberately separates the network fetch (a thin yfinance wrapper)
from ``normalize_bars`` (pure, unit-tested), so the parsing/cleaning logic can
be validated without a live connection.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Free-data lookback ceiling per interval (calendar days), per yfinance limits.
INTERVAL_MAX_DAYS = {
    "1m": 7, "2m": 59, "5m": 59, "15m": 59, "30m": 59,
    "60m": 729, "90m": 59, "1h": 729,
}

_OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _default_cache_dir() -> str:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "data", "intraday")


def _yf_symbol(symbol: str) -> str:
    """NSE symbols need the .NS suffix for yfinance."""
    return symbol if symbol.endswith(".NS") else f"{symbol}.NS"


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise a raw intraday frame into clean OHLCV.

    - a sorted DatetimeIndex (named 'Datetime'),
    - exactly the Open/High/Low/Close/Volume columns (title-cased),
    - no NaN OHLC rows and no zero/negative-volume (non-trading) bars,
    - no duplicate timestamps.

    Pure and network-free so it can be unit-tested on synthetic frames.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=_OHLCV)
    out = df.copy()

    # Flatten a possible (field, ticker) MultiIndex from yf.download.
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    # Resolve the timestamp into the index.
    if not isinstance(out.index, pd.DatetimeIndex):
        for col in ("Datetime", "Date", "index", "timestamp"):
            if col in out.columns:
                out = out.set_index(col)
                break
    out.index = pd.to_datetime(out.index, utc=True, errors="coerce")
    out = out[~out.index.isna()]

    out.columns = [str(c).title() for c in out.columns]
    keep = [c for c in _OHLCV if c in out.columns]
    out = out[keep]
    for c in keep:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out.dropna(subset=[c for c in ("Open", "High", "Low", "Close") if c in out.columns])
    if "Volume" in out.columns:
        out = out[out["Volume"].fillna(0) > 0]
    out.index.name = "Datetime"
    return out


def _cache_path(cache_dir: str, symbol: str, interval: str) -> str:
    return os.path.join(cache_dir, f"{symbol}_{interval}.csv")


def load_intraday(symbol: str, interval: str = "15m",
                  cache_dir: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Load cached intraday bars for a symbol, or None if not cached."""
    cache_dir = cache_dir or _default_cache_dir()
    path = _cache_path(cache_dir, symbol, interval)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, index_col=0)
        return normalize_bars(df)
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to load cached %s: %s", path, e)
        return None


def fetch_intraday(symbols: List[str], interval: str = "15m",
                   lookback_days: Optional[int] = None,
                   cache_dir: Optional[str] = None,
                   refresh: bool = True) -> Dict[str, pd.DataFrame]:
    """Fetch (or load cached) intraday bars for symbols.

    The lookback is clamped to the interval's free-data ceiling. When refresh is
    False, cached bars are used and the network is not touched.
    """
    cache_dir = cache_dir or _default_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    if interval not in INTERVAL_MAX_DAYS:
        raise ValueError(f"Unsupported interval {interval!r}; "
                         f"choose from {sorted(INTERVAL_MAX_DAYS)}")
    cap = INTERVAL_MAX_DAYS[interval]
    days = min(lookback_days or cap, cap)
    if lookback_days and lookback_days > cap:
        logger.warning("Clamped lookback for %s bars to %d days (free-data limit).",
                       interval, cap)

    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        if not refresh:
            cached = load_intraday(sym, interval, cache_dir)
            if cached is not None and not cached.empty:
                out[sym] = cached
            continue
        try:
            import yfinance as yf
            raw = yf.Ticker(_yf_symbol(sym)).history(period=f"{days}d", interval=interval)
            bars = normalize_bars(raw)
            if bars.empty:
                logger.warning("No intraday bars returned for %s.", sym)
                continue
            bars.to_csv(_cache_path(cache_dir, sym, interval))
            out[sym] = bars
        except Exception as e:  # noqa: BLE001
            logger.warning("Intraday fetch failed for %s: %s", sym, e)
    return out
