"""
Survivorship-bias sensitivity analysis.

The mid/small-cap universe is a set of *current survivors* - names that
crashed and delisted are missing, which inflates historical returns. We cannot
remove this bias with free data, but we can bound it two ways:

1. Return-haircut sweep: subtract a plausible annual "survivorship premium"
   from the strategy and find the breakeven where its edge over benchmarks
   disappears. Empirical estimates of small-cap survivorship bias are roughly
   1-4%/yr, so we sweep that range and beyond.

2. Phantom-delisting injection: add synthetic declining names ("would-be
   delistings") to the universe and re-measure. A momentum strategy should
   rank these at the bottom - never long them (long-only) and short them
   (long/short) - while an equal-weight book holds them. This isolates whether
   the *relative* selection edge is a survivorship artifact or robust to it.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


def apply_return_haircut(equity: pd.Series, annual_haircut: float,
                         periods: int = TRADING_DAYS) -> pd.Series:
    """Reduce an equity curve's daily returns by `annual_haircut`/periods."""
    equity = equity.astype(float).dropna()
    if equity.empty:
        return equity
    rets = equity.pct_change().fillna(0.0)
    adj = rets - annual_haircut / periods
    out = equity.iloc[0] * (1.0 + adj).cumprod()
    out.iloc[0] = equity.iloc[0]
    return out


def survivorship_sweep(strategy_eq: pd.Series, benchmarks: Dict[str, pd.Series],
                       rf_annual: float = 0.065,
                       haircuts: List[float] = None) -> pd.DataFrame:
    """Strategy stats after applying each annual haircut, vs benchmark CAGRs.

    Only the strategy is haircut (the conservative direction); benchmarks are
    left as-is. Columns include excess CAGR over each benchmark so the
    breakeven haircut is readable directly.
    """
    from .benchmark import equity_to_returns, performance_stats

    if haircuts is None:
        haircuts = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
    bench_cagr = {name: performance_stats(equity_to_returns(eq), rf_annual)["cagr"]
                  for name, eq in benchmarks.items()}

    rows = []
    for h in haircuts:
        s = performance_stats(equity_to_returns(apply_return_haircut(strategy_eq, h)), rf_annual)
        row = {"haircut_pct": round(h * 100, 1), "cagr": s["cagr"], "sharpe": s["sharpe"]}
        for name, bc in bench_cagr.items():
            row[f"excess_vs_{name}"] = s["cagr"] - bc
        rows.append(row)
    return pd.DataFrame(rows)


def breakeven_haircut(sweep: pd.DataFrame, benchmark_col: str) -> float:
    """Largest haircut (%) at which the strategy still beats the benchmark.

    Returns the highest swept haircut whose excess is still positive, or NaN if
    the strategy never beats it.
    """
    positive = sweep[sweep[benchmark_col] > 0]
    if positive.empty:
        return float("nan")
    return float(positive["haircut_pct"].max())


def phantom_delisting_panel(template_index: pd.DatetimeIndex, n: int,
                            seed: int = 0) -> Dict[str, pd.DataFrame]:
    """Synthetic 'would-be-delisted' names: steady decliners that flatline.

    Each has a strong negative drift and 'dies' (price frozen) partway through,
    mimicking a stock that fell and was removed. These are designed to be
    bottom-ranked by momentum.
    """
    rng = np.random.default_rng(seed)
    T = len(template_index)
    out: Dict[str, pd.DataFrame] = {}
    for i in range(n):
        drift = rng.uniform(-0.0050, -0.0025)        # persistent decline
        rets = rng.normal(drift, 0.020, T)
        close = 100.0 * np.exp(np.cumsum(rets))
        death = int(rng.integers(int(T * 0.35), T))  # delisting point
        close[death:] = close[death]
        vol = np.full(T, float(rng.integers(50_000, 300_000)))  # thin/illiquid
        out[f"PHANTOM_{i}"] = pd.DataFrame(
            {"Open": close, "High": close * 1.02, "Low": close * 0.98,
             "Close": close, "Volume": vol}, index=template_index)
    return out
