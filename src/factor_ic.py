"""
Factor information-coefficient (IC) analysis.

Quantifies how much a factor score actually predicts the cross-section of
forward returns - the honest "is this signal real?" test, separate from any
portfolio construction. For each rebalance date it computes the Spearman rank
correlation between the score known AS-OF that date and the subsequent forward
return, so it is leakage-free (the score uses only past data; the forward
return is the out-of-sample target being predicted).

Reports the mean IC, its volatility, the information ratio (mean/std), a
t-statistic, the hit rate (share of periods with IC > 0), the top-minus-bottom
quantile forward-return spread, and IC decay across horizons.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _forward_return(close: pd.DataFrame, t: pd.Timestamp, horizon_days: int) -> pd.Series:
    """Per-symbol return from date `t` to `t + horizon_days` rows, or empty."""
    pos = close.index.get_loc(t)
    fpos = pos + horizon_days
    if fpos >= len(close.index):
        return pd.Series(dtype=float)
    return (close.iloc[fpos] / close.loc[t]) - 1.0


def information_coefficient(close: pd.DataFrame, rebal_dates: Sequence[pd.Timestamp],
                            score_fn: Callable[[pd.Timestamp], pd.Series],
                            horizon_days: int = 21, min_names: int = 5) -> dict:
    """Spearman IC of `score_fn(asof)` vs the forward `horizon_days` return.

    `score_fn(asof)` must return a Series(symbol -> score) using only data up to
    `asof`. Returns IC summary stats plus the per-date IC series.
    """
    ics: dict[pd.Timestamp, float] = {}
    for t in rebal_dates:
        t = pd.Timestamp(t)
        if t not in close.index:
            continue
        scores = score_fn(t)
        if scores is None or scores.dropna().empty:
            continue
        scores = scores.dropna()
        fwd = _forward_return(close, t, horizon_days).dropna()
        common = scores.index.intersection(fwd.index)
        if len(common) < min_names:
            continue
        ic, _ = spearmanr(scores.reindex(common).values, fwd.reindex(common).values)
        if np.isfinite(ic):
            ics[t] = float(ic)

    s = pd.Series(ics, dtype=float).sort_index()
    n = int(s.size)
    out = {"n": n, "ic_mean": float("nan"), "ic_std": float("nan"),
           "ic_ir": float("nan"), "t_stat": float("nan"), "hit_rate": float("nan"),
           "horizon_days": horizon_days, "ic_series": s}
    if n >= 1:
        out["ic_mean"] = float(s.mean())
        out["hit_rate"] = float((s > 0).mean())
    if n >= 2:
        sd = float(s.std(ddof=1))
        out["ic_std"] = sd
        if sd > 0:
            out["ic_ir"] = out["ic_mean"] / sd
            out["t_stat"] = out["ic_mean"] / (sd / math.sqrt(n))
    return out


def quantile_spread(close: pd.DataFrame, rebal_dates: Sequence[pd.Timestamp],
                    score_fn: Callable[[pd.Timestamp], pd.Series],
                    horizon_days: int = 21, top_q: float = 0.2,
                    min_names: int = 10) -> dict:
    """Mean forward return of the top quantile minus the bottom quantile by score."""
    spreads, tops, bots = [], [], []
    for t in rebal_dates:
        t = pd.Timestamp(t)
        if t not in close.index:
            continue
        scores = score_fn(t)
        if scores is None or scores.dropna().size < min_names:
            continue
        scores = scores.dropna()
        fwd = _forward_return(close, t, horizon_days).dropna()
        common = scores.index.intersection(fwd.index)
        if len(common) < min_names:
            continue
        sc = scores.reindex(common).sort_values(ascending=False)
        k = max(1, int(round(top_q * len(sc))))
        top_r = float(fwd.reindex(sc.head(k).index).mean())
        bot_r = float(fwd.reindex(sc.tail(k).index).mean())
        tops.append(top_r)
        bots.append(bot_r)
        spreads.append(top_r - bot_r)
    if not spreads:
        return {"n": 0, "mean_spread": float("nan"), "top_mean": float("nan"),
                "bottom_mean": float("nan"), "hit_rate": float("nan")}
    arr = np.array(spreads)
    return {"n": len(spreads), "mean_spread": float(arr.mean()),
            "top_mean": float(np.mean(tops)), "bottom_mean": float(np.mean(bots)),
            "hit_rate": float((arr > 0).mean())}


def ic_decay(close: pd.DataFrame, rebal_dates: Sequence[pd.Timestamp],
             score_fn: Callable[[pd.Timestamp], pd.Series],
             horizons: Sequence[int] = (21, 42, 63, 126, 252)) -> dict:
    """Mean IC at several forward horizons (trading days) -> {horizon: ic_mean}."""
    return {int(h): information_coefficient(close, rebal_dates, score_fn,
                                            horizon_days=int(h))["ic_mean"]
            for h in horizons}
