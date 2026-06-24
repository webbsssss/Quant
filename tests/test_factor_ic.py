"""Tests for src/factor_ic.py - Spearman IC, quantile spread, and IC decay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factor_ic import ic_decay, information_coefficient, quantile_spread


def _drift_panel(n_days=400, n_names=12):
    """No-noise, constant distinct drifts: trailing-return rank == forward-return rank."""
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    drifts = np.linspace(0.0002, 0.0015, n_names)
    cols = {f"S{i}": 100 * np.exp(np.cumsum(np.full(n_days, d))) for i, d in enumerate(drifts)}
    return pd.DataFrame(cols, index=idx)


def _trailing_score(close, lookback=21):
    def fn(asof):
        h = close.loc[:asof]
        if len(h) <= lookback:
            return pd.Series(dtype=float)
        return h.iloc[-1] / h.iloc[-1 - lookback] - 1.0
    return fn


def _rebals(close):
    return list(close.index[100:300:21])


def test_ic_perfect_positive_and_negative():
    close = _drift_panel()
    rebals = _rebals(close)
    base = _trailing_score(close)
    pos = information_coefficient(close, rebals, base, horizon_days=21)
    assert pos["n"] >= 3
    assert abs(pos["ic_mean"] - 1.0) < 1e-9
    assert pos["hit_rate"] == 1.0

    def neg(t):
        return -base(t)
    neg_res = information_coefficient(close, rebals, neg, horizon_days=21)
    assert abs(neg_res["ic_mean"] + 1.0) < 1e-9


def test_ic_std_zero_handled_gracefully():
    close = _drift_panel()
    res = information_coefficient(close, _rebals(close), _trailing_score(close), horizon_days=21)
    # All ICs are exactly 1.0 -> std 0 -> IR / t-stat are NaN (no division blow-up).
    assert np.isnan(res["ic_ir"]) and np.isnan(res["t_stat"])


def test_quantile_spread_positive_for_predictive_factor():
    close = _drift_panel()
    qs = quantile_spread(close, _rebals(close), _trailing_score(close),
                         horizon_days=21, top_q=0.25, min_names=8)
    assert qs["n"] >= 3
    assert qs["mean_spread"] > 0 and qs["top_mean"] > qs["bottom_mean"]


def test_ic_decay_returns_requested_horizons():
    close = _drift_panel()
    dec = ic_decay(close, _rebals(close), _trailing_score(close), horizons=(21, 42))
    assert set(dec.keys()) == {21, 42}
    assert abs(dec[21] - 1.0) < 1e-9


def test_empty_when_no_forward_window():
    close = _drift_panel(n_days=130)
    # Rebalance dates near the end leave no forward window -> no usable ICs.
    rebals = list(close.index[-3:])
    res = information_coefficient(close, rebals, _trailing_score(close), horizon_days=21)
    assert res["n"] == 0 and np.isnan(res["ic_mean"])
