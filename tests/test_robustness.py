"""Tests for src/robustness.py - stationary bootstrap CIs and White's Reality Check."""

from __future__ import annotations

import numpy as np

from src.robustness import (
    ann_sharpe,
    bootstrap_metric_ci,
    max_drawdown,
    reality_check,
    stationary_bootstrap_indices,
)


def test_bootstrap_indices_shape_range_and_determinism():
    rng = np.random.default_rng(0)
    idx = stationary_bootstrap_indices(50, expected_block=10, n_boot=20, rng=rng)
    assert idx.shape == (20, 50)
    assert idx.min() >= 0 and idx.max() < 50
    a = stationary_bootstrap_indices(30, 8, 5, np.random.default_rng(1))
    b = stationary_bootstrap_indices(30, 8, 5, np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_metric_helpers():
    rng = np.random.default_rng(3)
    up = rng.normal(0.001, 0.01, 500)
    assert ann_sharpe(up) > 0
    dd = max_drawdown(np.array([0.1, -0.5, 0.1]))
    assert dd < 0 and abs(dd + 0.5) < 1e-9


def test_bootstrap_ci_brackets_and_orders():
    rng = np.random.default_rng(5)
    r = rng.normal(0.0008, 0.012, 800)
    ci = bootstrap_metric_ci(r, ann_sharpe, n_boot=300, seed=11)
    assert np.isfinite(ci["lo"]) and np.isfinite(ci["hi"])
    assert ci["lo"] <= ci["hi"]
    assert ci["n_obs"] == 800
    # too-short series -> graceful NaN CI
    short = bootstrap_metric_ci(np.array([0.01, 0.02]), ann_sharpe)
    assert np.isnan(short["lo"])


def test_reality_check_detects_real_edge():
    rng = np.random.default_rng(7)
    strong = rng.normal(0.003, 0.01, (400, 1))      # clear positive excess
    res = reality_check(strong, n_boot=400, seed=2)
    assert res["n_strategies"] == 1 and res["n_obs"] == 400
    assert res["pvalue"] < 0.2                        # edge survives


def test_reality_check_zero_excess_is_insignificant():
    res = reality_check(np.zeros((120, 3)), n_boot=200, seed=2)
    assert res["pvalue"] == 1.0                       # no edge -> cannot reject H0


def test_reality_check_picks_best_of_many():
    rng = np.random.default_rng(9)
    cols = [rng.normal(0.0, 0.01, 400) for _ in range(4)]
    cols[2] = rng.normal(0.0025, 0.01, 400)           # one genuinely good config
    D = np.column_stack(cols)
    res = reality_check(D, n_boot=400, seed=3)
    assert res["n_strategies"] == 4 and res["pvalue"] < 0.3


def test_reality_check_is_deterministic():
    rng = np.random.default_rng(1)
    D = rng.normal(0.001, 0.01, (200, 3))
    assert reality_check(D, n_boot=200, seed=4) == reality_check(D, n_boot=200, seed=4)
