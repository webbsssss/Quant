"""Tests for financial_ml: frac-diff, sample weights, MDA, bet sizing."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.financial_ml import (
    average_uniqueness,
    bet_size_from_prob,
    ffd_weights,
    frac_diff_ffd,
    indicator_matrix,
    mda_feature_importance,
    num_concurrent_events,
    sequential_bootstrap,
    uniqueness_weights,
)


def test_ffd_weights_newest_is_one():
    w = ffd_weights(0.4)
    assert abs(w[-1] - 1.0) < 1e-12
    assert len(w) > 1


def test_frac_diff_d0_is_identity():
    idx = pd.date_range("2020-01-01", periods=50, freq="D")
    s = pd.Series(np.linspace(10, 20, 50), index=idx)
    pd.testing.assert_series_equal(frac_diff_ffd(s, d=0.0), s, check_names=False)


def test_frac_diff_d1_is_first_difference():
    idx = pd.date_range("2020-01-01", periods=50, freq="D")
    rng = np.random.default_rng(0)
    s = pd.Series(np.cumsum(rng.normal(0, 1, 50)) + 100, index=idx)
    fd = frac_diff_ffd(s, d=1.0).dropna()
    diff = s.diff().reindex(fd.index)
    assert (fd - diff).abs().max() < 1e-9


def test_frac_diff_preserves_more_memory_than_full_diff():
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    rng = np.random.default_rng(1)
    s = pd.Series(np.cumsum(rng.normal(0, 1, 400)) + 100, index=idx)
    fd_half = frac_diff_ffd(s, d=0.4).dropna()
    fd_full = frac_diff_ffd(s, d=1.0).dropna()
    corr_half = abs(s.reindex(fd_half.index).corr(fd_half))
    corr_full = abs(s.reindex(fd_full.index).corr(fd_full))
    assert corr_half > corr_full      # fractional diff keeps memory


def test_uniqueness_overlap():
    idx = pd.date_range("2020-01-01", periods=10, freq="D")
    u = average_uniqueness(idx, [idx[0], idx[0]], [idx[4], idx[4]])
    assert np.allclose(u, 0.5, atol=1e-9)             # fully overlapping
    u2 = average_uniqueness(idx, [idx[0], idx[5]], [idx[4], idx[9]])
    assert np.allclose(u2, 1.0, atol=1e-9)            # disjoint


def test_num_concurrent_and_weights_normalised():
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    conc = num_concurrent_events(idx, [idx[0], idx[0]], [idx[2], idx[5]])
    assert conc.iloc[0] == 2.0 and conc.iloc[5] == 1.0
    w = uniqueness_weights(idx, [idx[0], idx[3]], [idx[2], idx[5]])
    assert abs(w.sum() - len(w)) < 1e-9               # normalised to mean 1


def test_sequential_bootstrap_favours_unique():
    idx = pd.date_range("2020-01-01", periods=5, freq="D")
    t0s = [idx[0], idx[1], idx[1], idx[1], idx[1]]
    t1s = [idx[0], idx[4], idx[4], idx[4], idx[4]]
    m = indicator_matrix(idx, t0s, t1s)
    draws = sequential_bootstrap(m, n_samples=300, rng=np.random.default_rng(0))
    assert all(0 <= d < 5 for d in draws)
    assert draws.count(0) / len(draws) > 0.2          # unique label over-sampled


def test_mda_ranks_informative_feature():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(2)
    n = 240
    y = pd.Series(rng.integers(0, 2, n))
    X = pd.DataFrame({"signal": y.values + rng.normal(0, 0.3, n),
                      "noise": rng.normal(0, 1, n)})
    idxs = np.arange(n)
    splits = [(idxs[:120], idxs[120:180]), (idxs[:180], idxs[180:])]
    imp = mda_feature_importance(LogisticRegression(max_iter=500), X, y, splits)
    assert imp.loc["signal", "mda_mean"] > imp.loc["noise", "mda_mean"]


def test_bet_size_monotonic_and_signed():
    assert abs(bet_size_from_prob(0.5)) < 1e-9
    assert bet_size_from_prob(0.7) > bet_size_from_prob(0.6) > 0
    assert bet_size_from_prob(0.3) < 0
    arr = bet_size_from_prob(np.array([0.5, 0.9]))
    assert arr.shape == (2,) and arr[1] > arr[0]
    ser = bet_size_from_prob(pd.Series([0.5, 0.8], index=["a", "b"]))
    assert isinstance(ser, pd.Series) and list(ser.index) == ["a", "b"]
