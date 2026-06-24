"""Tests for src/pit_universe.py - point-in-time membership resolution + filtering."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src.cross_sectional import CrossSectionalConfig, build_close_panel, build_target_weights
from src.pit_universe import (
    load_membership,
    members_asof,
    snapshot_dates,
)

MEMB = {"snapshots": [
    {"as_of_date": "2018-09-28", "members": ["A", "B", "C", "D"]},
    {"as_of_date": "2022-03-31", "members": ["A", "C", "D", "E"]},
]}


def _panel(n_names=20, n_days=400, seed=1):
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    cols = {}
    for i, d in enumerate(np.linspace(-0.0004, 0.0010, n_names)):
        close = 100 * np.exp(np.cumsum(d + rng.normal(0, 0.01, n_days)))
        cols[f"S{i}"] = pd.DataFrame(
            {"Open": close, "High": close * 1.01, "Low": close * 0.99,
             "Close": close, "Volume": np.full(n_days, 1e6)}, index=idx)
    return cols


def test_members_asof_resolution():
    assert members_asof(MEMB, "2019-01-01") == {"A", "B", "C", "D"}
    assert members_asof(MEMB, "2023-01-01") == {"A", "C", "D", "E"}
    assert members_asof(MEMB, "2022-03-31") == {"A", "C", "D", "E"}   # inclusive
    assert members_asof(MEMB, "2015-01-01") == {"A", "B", "C", "D"}   # before earliest


def test_members_asof_is_leakage_free():
    # E only joined in the 2022 snapshot -> a 2020 query must not see it.
    m2020 = members_asof(MEMB, "2020-06-01")
    assert "E" not in m2020 and "B" in m2020


def test_snapshot_dates_and_empty_inputs():
    assert snapshot_dates(MEMB) == [pd.Timestamp("2018-09-28"), pd.Timestamp("2022-03-31")]
    assert members_asof(None, "2020-01-01") == set()
    assert members_asof({}, "2020-01-01") == set()


def test_eligibility_filter_restricts_universe():
    close = build_close_panel(_panel(20))
    t = close.index[-1]
    elig = {f"S{i}" for i in range(6)}
    cfg = CrossSectionalConfig(top_quantile=0.5, max_weight=1.0, min_names=3)
    tw = build_target_weights(close, [t], cfg, eligibility_fn=lambda _d: elig)
    held = tw.iloc[-1]
    held = held[held > 0]
    assert len(held) >= 1 and set(held.index).issubset(elig)


def test_load_real_nifty_history():
    import pytest
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = load_membership(os.path.join(root, "data", "universe", "nifty_50_history.json"))
    if m is None:
        pytest.skip("nifty_50_history.json not present (data/universe is gitignored)")
    assert snapshot_dates(m)
    assert "RELIANCE" in members_asof(m, "2019-06-01")           # resolves to the 2018 snapshot
