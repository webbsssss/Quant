"""Integration: financial_ml sample weights + bet sizing in meta-labeling."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.financial_ml import uniqueness_weights
from src.meta_labeling import apply_meta_sizing, build_meta_dataset, walk_forward_meta


def _synth_close(n_days=400, n_sym=15, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=n_days)
    data = {}
    for i in range(n_sym):
        drift = 0.0004 * (i - n_sym / 2) / n_sym
        data[f"S{i}"] = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n_days)))
    return pd.DataFrame(data, index=idx)


def _score_fn(close):
    def fn(t):
        return close.loc[:t].pct_change(21, fill_method=None).iloc[-1]
    return fn


def test_build_meta_dataset_return_spans():
    close = _synth_close()
    rebals = list(close.index[280:360:10])
    X, y, dates, t1 = build_meta_dataset(close, rebals, _score_fn(close), top_quantile=0.4,
                                         horizon_days=21, min_names=5, return_spans=True)
    assert len(X) == len(y) == len(dates) == len(t1) > 0
    assert (pd.to_datetime(t1.values) >= pd.to_datetime(dates.values)).all()   # span ends after entry


def test_sample_weights_feed_walk_forward():
    close = _synth_close()
    rebals = list(close.index[280:360:10])
    X, y, dates, t1 = build_meta_dataset(close, rebals, _score_fn(close), top_quantile=0.5,
                                         horizon_days=21, min_names=5, return_spans=True)
    w = uniqueness_weights(close.index, dates.values, t1.values)
    assert len(w) == len(X) and (w >= 0).all()
    assert abs(w.sum() - len(w)) < 1e-6                      # normalised to mean 1
    res = walk_forward_meta(X, y, dates, n_folds=3, sample_weight=w)
    base = walk_forward_meta(X, y, dates, n_folds=3)
    assert res.base_rate == base.base_rate                   # weights do not change the data
    assert isinstance(res.n, int)


def test_apply_meta_bet_sizing_preserves_gross():
    w = pd.Series({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    proba = pd.Series({"A": 0.9, "B": 0.7, "C": 0.55, "D": 0.5})
    sized = apply_meta_sizing(w, proba, mode="bet_size")
    assert abs(sized.sum() - w[w > 0].sum()) < 1e-9          # renormalised to original gross
    assert sized["A"] > sized["D"]                           # higher prob -> more weight
