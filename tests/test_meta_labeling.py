"""Tests for src/meta_labeling.py - leakage-free meta-labeling overlay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.meta_labeling import (
    apply_meta_sizing,
    build_meta_dataset,
    price_features,
    walk_forward_meta,
)


def _pos_drift_panel(n_days=500, n_names=8):
    """No-noise, all-positive drifts -> every forward return is positive."""
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    cols = {f"S{i}": 100 * np.exp(np.cumsum(np.full(n_days, d)))
            for i, d in enumerate(np.linspace(0.0003, 0.0012, n_names))}
    return pd.DataFrame(cols, index=idx)


def _trailing_score(close, lookback=21):
    def fn(asof):
        h = close.loc[:asof]
        if len(h) <= lookback:
            return pd.Series(dtype=float)
        return h.iloc[-1] / h.iloc[-1 - lookback] - 1.0
    return fn


def test_walk_forward_auc_high_on_informative_feature():
    rng = np.random.default_rng(0)
    dates_u = pd.bdate_range("2020-01-01", periods=20)
    per = 20
    f = rng.normal(0, 1, len(dates_u) * per)
    y = pd.Series((f + rng.normal(0, 0.4, f.size) > 0).astype(int))
    X = pd.DataFrame({"f": f, "noise": rng.normal(0, 1, f.size)})
    dates = pd.Series(np.repeat(dates_u.values, per))
    res = walk_forward_meta(X, y, dates, n_folds=5, embargo=1)
    assert res.auc > 0.8                 # informative feature -> separable
    assert res.n < f.size                # fold 0 yields no out-of-sample preds
    assert res.n_folds_used >= 1
    assert 0.0 <= res.base_rate <= 1.0


def test_build_meta_dataset_labels_and_alignment():
    close = _pos_drift_panel()
    rebals = list(close.index[300:480:21])     # ample history -> consistent features
    X, y, dates = build_meta_dataset(close, rebals, _trailing_score(close),
                                     top_quantile=0.5, horizon_days=21, min_names=4)
    assert len(X) == len(y) == len(dates) and len(X) > 0
    assert set(y.unique()).issubset({0, 1})
    assert y.mean() == 1.0                      # all-positive drift -> all profitable
    assert "ret_21" in X.columns


def test_price_features_columns_and_clean():
    close = _pos_drift_panel(n_days=400, n_names=6)
    feats = price_features(close, close.index[-1])
    assert {"ret_21", "ret_63", "ret_126", "vol_63", "dist_high"}.issubset(feats.columns)
    assert feats.index.isin(close.columns).all()
    assert not feats.isna().any().any()


def test_apply_meta_sizing_filter_and_scale():
    w = pd.Series({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    p = pd.Series({"A": 0.9, "B": 0.8, "C": 0.3, "D": 0.2})

    filt = apply_meta_sizing(w, p, mode="filter", threshold=0.5)
    assert filt["C"] == 0.0 and filt["D"] == 0.0
    assert abs(filt.sum() - 1.0) < 1e-9         # renormalised to original gross
    assert abs(filt["A"] - 0.5) < 1e-9

    sc = apply_meta_sizing(w, p, mode="scale")
    assert abs(sc.sum() - 1.0) < 1e-9
    assert sc["A"] > sc["D"]                     # higher probability -> larger weight


def test_walk_forward_empty_inputs():
    res = walk_forward_meta(pd.DataFrame(), pd.Series(dtype=int), pd.Series(dtype="datetime64[ns]"))
    assert res.n == 0 and np.isnan(res.auc)



def _drift_noise_panel(n_days=500, n_names=8, drift=0.0015, vol=0.012, seed=3):
    """Positive drift WITH noise (so trailing volatility is > 0 for triple-barrier)."""
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    cols = {f"S{i}": 100 * np.exp(np.cumsum(rng.normal(drift, vol, n_days)))
            for i in range(n_names)}
    return pd.DataFrame(cols, index=idx)


def test_build_meta_dataset_triple_barrier_labeling():
    close = _drift_noise_panel()
    rebals = list(close.index[300:460:21])
    X, y, dates = build_meta_dataset(close, rebals, _trailing_score(close),
                                     top_quantile=0.5, horizon_days=21, min_names=4,
                                     labeling="triple_barrier", pt_mult=2.0, sl_mult=2.0)
    assert len(X) == len(y) == len(dates) and len(X) > 0
    assert set(y.unique()).issubset({0, 1})
    assert y.mean() > 0.5            # strong positive drift -> profit-take usually first
