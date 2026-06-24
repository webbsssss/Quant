"""
Capacity / liquidity analysis: how large can the book get before market-impact
costs erode the edge?

Runs the cross-sectional strategy at increasing AUM through the SAME square-root
market-impact + Indian regulatory cost model used everywhere else. Because the
backtester sizes each trade as a fraction of equity (notional = weight * equity)
and the impact model charges more as notional grows relative to a name's median
traded value (ADV), the net Sharpe/CAGR decay as AUM rises. The "capacity AUM"
is the largest book that still keeps most of the small-size edge. Built on the
existing backtester, so it is consistent with the headline results.
"""

from __future__ import annotations

from typing import Optional, Sequence

import pandas as pd

from .cross_sectional import CrossSectionalConfig, run_cross_sectional

DEFAULT_AUM_LEVELS = [1e6, 1e7, 2.5e7, 5e7, 1e8, 2.5e8, 5e8, 1e9]


def capacity_sweep(price_dict, start_date, end_date,
                   cfg: Optional[CrossSectionalConfig] = None,
                   aum_levels: Optional[Sequence[float]] = None,
                   rf_annual: float = 0.065, market_close=None, sector_map=None,
                   cost_model=None) -> pd.DataFrame:
    """Net performance of the strategy at each AUM level (rows ordered by AUM)."""
    from .benchmark import equity_to_returns, performance_stats
    cfg = cfg or CrossSectionalConfig()
    aum_levels = list(aum_levels or DEFAULT_AUM_LEVELS)
    rows = []
    for aum in aum_levels:
        res = run_cross_sectional(price_dict, start_date, end_date, cfg,
                                  rf_annual=rf_annual, market_close=market_close,
                                  sector_map=sector_map, cost_model=cost_model,
                                  initial_capital=float(aum))
        stats = performance_stats(equity_to_returns(res.equity), rf_annual)
        rows.append({
            "aum": float(aum),
            "cagr": stats["cagr"],
            "sharpe": stats["sharpe"],
            "max_drawdown": stats["max_drawdown"],
            "avg_turnover": res.avg_turnover,
            "total_cost_inr": res.total_cost_inr,
            "cost_drag_pct_of_aum": (res.total_cost_inr / float(aum)) if aum else float("nan"),
        })
    return pd.DataFrame(rows)


def capacity_estimate(sweep: pd.DataFrame, sharpe_retention: float = 0.8) -> dict:
    """Largest swept AUM whose net Sharpe is still >= retention * the base (smallest-AUM) Sharpe."""
    if sweep is None or sweep.empty:
        return {}
    base = sweep.iloc[0]
    base_sharpe = float(base["sharpe"])
    threshold = sharpe_retention * base_sharpe
    ok = sweep[sweep["sharpe"] >= threshold]
    capacity_aum = float(ok["aum"].max()) if not ok.empty else float(base["aum"])
    return {
        "base_aum": float(base["aum"]),
        "base_sharpe": base_sharpe,
        "sharpe_retention": sharpe_retention,
        "sharpe_threshold": threshold,
        "capacity_aum": capacity_aum,
    }
