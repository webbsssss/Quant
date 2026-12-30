"""Tests for src/triple_barrier.py - path-dependent triple-barrier labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.triple_barrier import daily_vol, triple_barrier_labels, triple_barrier_outcome

IDX = pd.bdate_range("2021-01-01", periods=10)


def _series(values):
    return pd.Series([float(v) for v in values], index=IDX)


def test_profit_take_touched_first():
    # entry at IDX[1] (p0=100); path rises +3% then +6% -> hits +5% pt at IDX[3].
    prices = _series([100, 100, 103, 106, 106, 106, 106, 106, 106, 106])
    out = triple_barrier_outcome(prices, IDX[1], pt=0.05, sl=0.05, max_days=5)
    assert out["barrier"] == "pt" and out["label"] == 1
    assert out["t_touch"] == IDX[3] and out["holding_days"] == 2


def test_stop_loss_touched_first():
    prices = _series([100, 100, 98, 94, 94, 94, 94, 94, 94, 94])
    out = triple_barrier_outcome(prices, IDX[1], pt=0.05, sl=0.05, max_days=5)
    assert out["barrier"] == "sl" and out["label"] == 0 and out["ret"] < 0


def test_time_barrier_when_no_horizontal_touch():
    prices = _series([100, 100, 101, 100, 101, 100, 101, 100, 101, 100])
    out = triple_barrier_outcome(prices, IDX[1], pt=0.05, sl=0.05, max_days=5)
    assert out["barrier"] == "time"
    # final path point is IDX[6]=101 -> +1% -> positive label.
    assert out["t_touch"] == IDX[6] and out["label"] == 1


def test_first_touch_ordering_sl_before_pt():
    # drops to -6% at IDX[2] (sl) before any +5% -> stop-loss wins.
    prices = _series([100, 100, 94, 110, 110, 110, 110, 110, 110, 110])
    out = triple_barrier_outcome(prices, IDX[1], pt=0.05, sl=0.05, max_days=5)
    assert out["barrier"] == "sl" and out["t_touch"] == IDX[2]


def test_path_excludes_entry_bar_and_needs_forward_window():
    prices = _series(range(100, 110))
    # entry on the last bar -> no forward path -> None.
    assert triple_barrier_outcome(prices, IDX[-1], pt=0.05, sl=0.05, max_days=5) is None
    # touch is always at least one bar after entry.
    out = triple_barrier_outcome(prices, IDX[0], pt=0.02, sl=0.02, max_days=5)
    assert out is not None and out["holding_days"] >= 1


def test_triple_barrier_labels_structure_and_vol_scaling():
    n = 60
    idx = pd.bdate_range("2021-01-01", periods=n)
    up = 100 * np.exp(np.cumsum(np.full(n, 0.004)))      # steady riser
    dn = 100 * np.exp(np.cumsum(np.full(n, -0.004)))     # steady faller
    close = pd.DataFrame({"UP": up, "DN": dn}, index=idx)
    t0 = idx[30]
    df = triple_barrier_labels(close, [("UP", t0), ("DN", t0)],
                               pt_mult=2.0, sl_mult=2.0, max_days=10, vol_span=10)
    assert list(df.columns) == ["symbol", "t0", "t_touch", "barrier", "ret",
                                "label", "holding_days"]
    assert set(df["label"]).issubset({0, 1})
    labels = dict(zip(df["symbol"], df["label"], strict=False))
    assert labels.get("UP") == 1 and labels.get("DN") == 0


def test_daily_vol_positive():
    prices = _series([100, 101, 99, 102, 98, 103, 97, 104, 96, 105])
    v = daily_vol(prices, span=5)
    assert v.dropna().gt(0).all()
