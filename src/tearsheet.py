"""
Tearsheet and reproducible-evidence helpers.

Turns the benchmark equity curves into the artefacts a reviewer expects: a
calendar-year return breakdown (so the edge can be checked for stability rather
than one lucky stretch), a rolling Sharpe series, and a multi-panel chart.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


def annual_returns_table(curves: Dict[str, pd.Series]) -> pd.DataFrame:
    """Calendar-year total return for each equity curve (rows=year, cols=name)."""
    out: Dict[str, pd.Series] = {}
    for name, eq in curves.items():
        eq = eq.astype(float).dropna()
        if eq.empty:
            continue
        by_year = {}
        for yr, grp in eq.groupby(eq.index.year):
            if len(grp) >= 2 and grp.iloc[0] != 0:
                by_year[int(yr)] = grp.iloc[-1] / grp.iloc[0] - 1.0
        out[name] = pd.Series(by_year)
    return pd.DataFrame(out).sort_index()


def rolling_sharpe(returns: pd.Series, window: int = TRADING_DAYS,
                   rf_annual: float = 0.065) -> pd.Series:
    """Rolling annualised Sharpe on excess returns."""
    returns = returns.astype(float).dropna()
    rf_pp = rf_annual / TRADING_DAYS
    excess = returns - rf_pp
    mean = excess.rolling(window).mean()
    sd = returns.rolling(window).std(ddof=1)
    return (mean / sd) * math.sqrt(TRADING_DAYS)


def subperiod_table(curves: Dict[str, pd.Series], rf_annual: float = 0.065,
                    n_periods: int = 2) -> pd.DataFrame:
    """Annualised Sharpe of each curve across `n_periods` equal time slices.

    A robust strategy should beat its benchmark in most slices, not just one.
    """
    from .benchmark import equity_to_returns, performance_stats
    # Common date span across curves.
    idxs = [c.dropna().index for c in curves.values() if not c.dropna().empty]
    if not idxs:
        return pd.DataFrame()
    common = idxs[0]
    for ix in idxs[1:]:
        common = common.union(ix)
    chunks = np.array_split(np.array(common), n_periods)

    rows = {}
    for name, eq in curves.items():
        eq = eq.astype(float).dropna()
        sl = {}
        for i, ch in enumerate(chunks):
            seg = eq.reindex(pd.DatetimeIndex(ch)).dropna()
            if len(seg) > 5:
                stats = performance_stats(equity_to_returns(seg), rf_annual)
                lo, hi = pd.Timestamp(ch[0]).date(), pd.Timestamp(ch[-1]).date()
                sl[f"Sharpe {lo}..{hi}"] = round(stats["sharpe"], 2)
        rows[name] = pd.Series(sl)
    return pd.DataFrame(rows).T


def build_tearsheet(curves: Dict[str, pd.Series], out_path: str,
                    rf_annual: float = 0.065,
                    title: str = "Strategy Tearsheet") -> Optional[str]:
    """Render equity / drawdown / rolling-Sharpe panels to `out_path` (PNG).

    Returns the path on success, or None if matplotlib is unavailable.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover - environment dependent
        logger.warning(f"matplotlib unavailable; skipping tearsheet ({e}).")
        return None

    from .benchmark import equity_to_returns

    names = list(curves.keys())
    primary = names[0]

    # Align all curves to a common start and normalise to 1.0.
    common_start = max(c.dropna().index.min() for c in curves.values())
    norm = {}
    for name, eq in curves.items():
        eq = eq.astype(float).dropna()
        eq = eq[eq.index >= common_start]
        if not eq.empty:
            norm[name] = eq / eq.iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), gridspec_kw={"height_ratios": [3, 1.5, 1.5]})
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 1) Equity curves (log scale).
    ax = axes[0]
    for name, eq in norm.items():
        ax.plot(eq.index, eq.values, label=name, linewidth=1.6 if name == primary else 1.0)
    ax.set_yscale("log")
    ax.set_title("Growth of 1.0 (net of costs; benchmarks gross)")
    ax.set_ylabel("Cumulative (log)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2) Drawdown of the primary strategy.
    ax = axes[1]
    eq = norm[primary]
    dd = (eq - eq.cummax()) / eq.cummax()
    ax.fill_between(dd.index, dd.values * 100, 0, color="firebrick", alpha=0.4)
    ax.set_title(f"Drawdown - {primary}")
    ax.set_ylabel("Drawdown (%)")
    ax.grid(True, alpha=0.3)

    # 3) Rolling 1-year Sharpe of the primary strategy.
    ax = axes[2]
    rs = rolling_sharpe(equity_to_returns(curves[primary]), TRADING_DAYS, rf_annual)
    ax.plot(rs.index, rs.values, color="navy", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Rolling 1-year Sharpe - {primary}")
    ax.set_ylabel("Sharpe")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
