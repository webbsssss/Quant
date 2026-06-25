"""Intraday statistical-arbitrage (pairs) research for the experimental track.

Pairs trading is the canonical relative-value, market-neutral approach and a
more defensible intraday alpha source than the directional retail strategies
(ORB, VWAP, EMA), which this project has already shown lose money net of costs.
The idea: two historically co-moving stocks occasionally diverge intraday; we
short the rich leg and long the cheap leg when the spread's z-score is extreme,
and close when it reverts. The book is market-neutral, so it is not a bet on
market direction.

Honest context from the literature: classic pairs trading produced real excess
returns, but its profitability has decayed as it became widely arbitraged, and
the high-Sharpe results are high-frequency (tick) studies, not 15-minute retail
data. This module tests the retail-accessible version honestly, net of a
two-leg intraday cost (both legs pay spread + charges + brokerage on entry and
exit).
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .benchmark import performance_stats
from .execution_costs import Segment
from .intraday_backtest import round_trip_cost_rate

IST = "Asia/Kolkata"


def _aligned_closes(bars_a: pd.DataFrame, bars_b: pd.DataFrame):
    idx = bars_a.index.intersection(bars_b.index)
    return bars_a["Close"].reindex(idx), bars_b["Close"].reindex(idx), idx


def select_pairs(bars_by_symbol: Dict[str, pd.DataFrame], top_n: int = 5,
                 min_obs: int = 200) -> List[Tuple[str, str, float]]:
    """Rank symbol pairs by the correlation of their intraday log returns and
    return the top_n most correlated, as (symbol_a, symbol_b, correlation)."""
    syms = [s for s, b in bars_by_symbol.items() if b is not None and not b.empty]
    rets = {s: np.log(bars_by_symbol[s]["Close"]).diff() for s in syms}
    scored = []
    for a, b in itertools.combinations(syms, 2):
        ra, rb = rets[a].align(rets[b], join="inner")
        common = ra.dropna().index.intersection(rb.dropna().index)
        if len(common) < min_obs:
            continue
        corr = ra.loc[common].corr(rb.loc[common])
        if corr == corr:                       # not NaN
            scored.append((float(corr), a, b))
    scored.sort(reverse=True)
    return [(a, b, round(c, 3)) for c, a, b in scored[:top_n]]


def spread_zscore(a_close: pd.Series, b_close: pd.Series, lookback: int = 20) -> pd.Series:
    """Causal rolling z-score of the log-price spread log(A) - log(B)."""
    spread = np.log(a_close) - np.log(b_close)
    mp = max(5, lookback // 2)
    m = spread.rolling(lookback, min_periods=mp).mean()
    sd = spread.rolling(lookback, min_periods=mp).std().replace(0.0, np.nan)
    return (spread - m) / sd


def pair_positions(a_close: pd.Series, b_close: pd.Series, days: pd.Series,
                   lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.5) -> pd.Series:
    """Per-bar spread position in {-1, 0, +1}, decided at each bar's close.

    +1 = long the spread (long A, short B); -1 = short the spread. Enter when the
    z-score is at least entry_z away from zero (fade the divergence), exit when it
    reverts inside exit_z, and go flat on the last bar of each day (intraday
    square-off). The backtester shifts by one bar, so the position is realised on
    the next bar (no look-ahead).
    """
    z = spread_zscore(a_close, b_close, lookback).to_numpy()
    out, pos = [], 0
    for i in range(len(z)):
        zi = z[i]
        if zi == zi:                           # not NaN
            if pos == 0:
                if zi >= entry_z:
                    pos = -1                   # spread too high -> short it
                elif zi <= -entry_z:
                    pos = 1                    # spread too low -> long it
            elif abs(zi) <= exit_z:
                pos = 0                        # reverted -> close
        out.append(float(pos))
    s = pd.Series(out, index=a_close.index)
    for _, idxs in days.groupby(days).groups.items():
        s.loc[idxs[-1]] = 0.0                  # intraday square-off
    return s


def backtest_pairs(bars_by_symbol: Dict[str, pd.DataFrame],
                   pairs: Optional[List[Tuple[str, str]]] = None, *,
                   top_n: int = 5, lookback: int = 20, entry_z: float = 2.0,
                   exit_z: float = 0.5, spread_bps: float = 10.0,
                   brokerage_rate: float = 0.0003, rf_annual: float = 0.065) -> dict:
    """Backtest the market-neutral intraday pairs strategy net of two-leg cost.

    Each spread position change trades both legs, so a full enter-and-exit pays
    four single-leg costs. Per-pair daily net returns are equal-weighted into the
    portfolio; GROSS is tracked alongside so the cost drag is visible.
    """
    one_side = round_trip_cost_rate(spread_bps, brokerage_rate, Segment.INTRADAY) / 2.0
    if pairs is None:
        pairs = [(a, b) for a, b, _ in select_pairs(bars_by_symbol, top_n=top_n)]
    if not pairs:
        return {"n_pairs": 0, "note": "no pairs found", "equity": pd.Series(dtype=float)}

    net_by_day: Dict = {}
    gross_by_day: Dict = {}
    all_days = set()
    n = len(pairs)
    n_trans = 0

    for a, b in pairs:
        ba, bb = bars_by_symbol.get(a), bars_by_symbol.get(b)
        if ba is None or bb is None or ba.empty or bb.empty:
            continue
        ca, cb, idx = _aligned_closes(ba, bb)
        if len(idx) < 50:
            continue
        days = pd.Series(idx.tz_convert(IST).date, index=idx)
        s = pair_positions(ca, cb, days, lookback, entry_z, exit_z)
        pos = s.shift(1).fillna(0.0)
        ra = ca.pct_change().fillna(0.0)
        rb = cb.pct_change().fillna(0.0)
        first = days.ne(days.shift(1)).values
        ra[first] = 0.0
        rb[first] = 0.0
        spread_ret = ra - rb                   # equal-dollar long/short legs
        dpos = pos.diff().abs().fillna(pos.abs())
        gross = pos * spread_ret
        net = gross - dpos * 2.0 * one_side    # both legs trade on every change
        n_trans += int((dpos > 0).sum())
        for d, ix in days.groupby(days).groups.items():
            all_days.add(d)
            gross_by_day[d] = gross_by_day.get(d, 0.0) + float((1 + gross.loc[ix]).prod() - 1) / n
            net_by_day[d] = net_by_day.get(d, 0.0) + float((1 + net.loc[ix]).prod() - 1) / n

    if not all_days:
        return {"n_pairs": len(pairs), "note": "insufficient overlap",
                "equity": pd.Series(dtype=float)}
    days_sorted = sorted(all_days)
    index = pd.to_datetime(days_sorted)
    net_dr = pd.Series([net_by_day.get(d, 0.0) for d in days_sorted], index=index)
    gross_dr = pd.Series([gross_by_day.get(d, 0.0) for d in days_sorted], index=index)
    ns = performance_stats(net_dr, rf_annual)
    gs = performance_stats(gross_dr, rf_annual)
    return {
        "n_pairs": len(pairs),
        "pairs": pairs,
        "n_transitions": n_trans,
        "n_days": len(days_sorted),
        "window": (str(days_sorted[0]), str(days_sorted[-1])),
        "round_trip_cost_bps_per_leg": one_side * 2.0 * 1e4,
        "net_sharpe": ns.get("sharpe"),
        "gross_sharpe": gs.get("sharpe"),
        "net_cagr": ns.get("cagr"),
        "gross_cagr": gs.get("cagr"),
        "net_max_drawdown": ns.get("max_drawdown"),
        "equity": (1 + net_dr).cumprod(),
        "net_daily": net_dr,
    }
