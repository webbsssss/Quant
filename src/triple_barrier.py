"""
Triple-barrier labeling (Lopez de Prado).

Labels each entry by which of three barriers its forward path touches first:
an upper profit-take barrier and a lower stop-loss barrier (both set as
volatility-scaled return thresholds), and a vertical time barrier. This is a
path-dependent, risk-aware label - "did this bet make money before it lost a
comparable amount, within the horizon?" - which is a cleaner meta-label target
than a fixed-horizon endpoint sign.

Leakage-free: the path is read strictly AFTER the entry bar (next bar onward),
and the barrier widths use only trailing volatility known at the entry date.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def daily_vol(prices: pd.Series, span: int = 20) -> pd.Series:
    """EWM std of daily returns - the per-date volatility estimate."""
    return prices.pct_change(fill_method=None).ewm(span=span).std()


def triple_barrier_outcome(prices: pd.Series, t0, pt: float, sl: float,
                           max_days: int) -> Optional[dict]:
    """First-touched barrier for one entry on one (date-indexed) price series.

    `pt`/`sl` are positive return magnitudes: the upper barrier is +pt, the lower
    is -sl. Returns dict(t0, t_touch, barrier in {pt, sl, time}, ret, label,
    holding_days), where label = 1 if the realised return at first touch is > 0,
    else 0. Returns None if the entry or its forward path is unavailable.
    """
    t0 = pd.Timestamp(t0)
    if t0 not in prices.index:
        return None
    pos = prices.index.get_loc(t0)
    path = prices.iloc[pos + 1: pos + 1 + max_days]   # strictly after the entry bar
    if path.empty:
        return None
    p0 = float(prices.iloc[pos])
    rets = path / p0 - 1.0
    up = rets.index[rets.values >= pt]
    dn = rets.index[rets.values <= -sl]
    t_up = up[0] if len(up) else None
    t_dn = dn[0] if len(dn) else None
    if t_up is not None and t_dn is not None:
        barrier, t_touch = ("pt", t_up) if t_up <= t_dn else ("sl", t_dn)
    elif t_up is not None:
        barrier, t_touch = "pt", t_up
    elif t_dn is not None:
        barrier, t_touch = "sl", t_dn
    else:
        barrier, t_touch = "time", path.index[-1]
    ret = float(rets.loc[t_touch])
    return {"t0": t0, "t_touch": t_touch, "barrier": barrier, "ret": ret,
            "label": int(ret > 0),
            "holding_days": int(prices.index.get_loc(t_touch) - pos)}


def triple_barrier_labels(close: pd.DataFrame, events: Sequence[tuple],
                          pt_mult: float = 2.0, sl_mult: float = 2.0,
                          max_days: int = 21, vol_span: int = 20) -> pd.DataFrame:
    """Triple-barrier outcomes for many (symbol, t0) events.

    Barrier widths are volatility-scaled: pt = pt_mult * trailing daily vol at
    t0, sl = sl_mult * (same). Returns one row per resolvable event.
    """
    rows = []
    vol_cache: dict = {}
    for sym, t0 in events:
        if sym not in close.columns:
            continue
        prices = close[sym].dropna()
        t0 = pd.Timestamp(t0)
        if t0 not in prices.index:
            continue
        if sym not in vol_cache:
            vol_cache[sym] = daily_vol(prices, vol_span)
        v = float(vol_cache[sym].get(t0, np.nan))
        if not np.isfinite(v) or v <= 0:
            continue
        out = triple_barrier_outcome(prices, t0, pt_mult * v, sl_mult * v, max_days)
        if out is None:
            continue
        out["symbol"] = sym
        rows.append(out)
    cols = ["symbol", "t0", "t_touch", "barrier", "ret", "label", "holding_days"]
    return pd.DataFrame(rows, columns=cols)
