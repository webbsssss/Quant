"""Tests for src/capacity.py - AUM sweep through the market-impact cost model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.capacity import capacity_estimate, capacity_sweep
from src.cross_sectional import CrossSectionalConfig


def _synthetic_prices(n_days=700, n_names=20, seed=1):
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    price_dict = {}
    drifts = np.linspace(-0.0004, 0.0010, n_names)
    for i, drift in enumerate(drifts):
        close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.012, n_days)))
        vol = np.full(n_days, 5_000.0)          # modest ADV so impact bites at high AUM
        price_dict[f"S{i}"] = pd.DataFrame(
            {"Open": close, "High": close * 1.01, "Low": close * 0.99,
             "Close": close, "Volume": vol}, index=idx)
    return price_dict


def test_capacity_sweep_degrades_with_size():
    pd_ = _synthetic_prices()
    cfg = CrossSectionalConfig(target_vol=None, top_quantile=0.25)
    start, end = "2021-02-01", "2022-09-01"
    sweep = capacity_sweep(pd_, start, end, cfg=cfg, aum_levels=[1e6, 5e7, 5e8])
    assert list(sweep.columns) == ["aum", "cagr", "sharpe", "max_drawdown",
                                   "avg_turnover", "total_cost_inr", "cost_drag_pct_of_aum"]
    assert len(sweep) == 3
    # Impact cost as a fraction of AUM is non-decreasing in AUM.
    drag = sweep["cost_drag_pct_of_aum"].values
    assert drag[1] >= drag[0] - 1e-9 and drag[2] >= drag[1] - 1e-9
    # Net Sharpe is non-increasing in AUM (costs only subtract).
    sh = sweep["sharpe"].values
    assert sh[2] <= sh[0] + 1e-9


def test_capacity_estimate_structure():
    sweep = pd.DataFrame({
        "aum": [1e6, 1e7, 1e8, 1e9],
        "sharpe": [1.20, 1.15, 0.90, 0.40],
        "cagr": [0.2, 0.19, 0.15, 0.07],
        "max_drawdown": [-0.3, -0.3, -0.31, -0.33],
        "avg_turnover": [0.5, 0.5, 0.5, 0.5],
        "total_cost_inr": [1e3, 2e4, 5e5, 2e7],
        "cost_drag_pct_of_aum": [0.001, 0.002, 0.005, 0.02],
    })
    est = capacity_estimate(sweep, sharpe_retention=0.8)
    # 0.8 * 1.20 = 0.96 -> only AUM with sharpe>=0.96 are 1e6 and 1e7 -> capacity 1e7.
    assert est["capacity_aum"] == 1e7
    assert est["base_sharpe"] == 1.20
    assert capacity_estimate(pd.DataFrame()) == {}
