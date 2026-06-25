"""Tests for the intraday statistical-arbitrage (pairs) module."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.intraday_pairs import backtest_pairs, pair_positions, select_pairs, spread_zscore


def _bars(closes, start="2026-06-22 09:15"):
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq="15min", tz="Asia/Kolkata")
    c = np.asarray(closes, float)
    return pd.DataFrame({"Open": c, "High": c + 0.1, "Low": c - 0.1,
                         "Close": c, "Volume": [1e5] * n}, index=idx)


def test_select_pairs_picks_correlated():
    rng = np.random.default_rng(0)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 80)))
    b = a * (1 + rng.normal(0, 0.0002, 80))                    # tracks A closely
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, 80)))      # independent
    ranked = select_pairs({"A": _bars(a), "B": _bars(b), "C": _bars(c)},
                          top_n=3, min_obs=20)
    assert ranked
    assert {ranked[0][0], ranked[0][1]} == {"A", "B"}          # the correlated pair ranks first


def test_spread_zscore_flags_divergence():
    a = _bars([100.0] * 37 + [101.5, 103.0, 104.5])["Close"]
    b = _bars([100.0] * 40)["Close"]
    z = spread_zscore(a, b, lookback=10)
    assert z.dropna().abs().max() > 2.0                        # the late divergence registers


def test_pair_positions_enters_and_squares_off():
    a = _bars([100.0] * 35 + [101.5, 103.0, 104.5, 102.0, 100.2])["Close"]
    b = _bars([100.0] * 40)["Close"]
    days = pd.Series(a.index.tz_convert("Asia/Kolkata").date, index=a.index)
    s = pair_positions(a, b, days, lookback=10, entry_z=2.0, exit_z=0.5)
    assert set(pd.unique(s)) <= {-1.0, 0.0, 1.0}
    assert (s != 0).any()                                      # a divergence triggers a position
    assert s.iloc[-1] == 0.0                                   # intraday square-off


def test_backtest_pairs_cost_drag():
    rng = np.random.default_rng(1)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, 80)))
    b = a * (1 + rng.normal(0, 0.001, 80))                     # correlated, wandering spread
    res = backtest_pairs({"A": _bars(a), "B": _bars(b)}, pairs=[("A", "B")],
                         lookback=10, entry_z=1.5, exit_z=0.5)
    assert res["n_pairs"] == 1
    assert res["round_trip_cost_bps_per_leg"] > 0
    assert res["gross_cagr"] >= res["net_cagr"]                # costs never help
