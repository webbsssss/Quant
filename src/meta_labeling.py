"""
Meta-labeling (Lopez de Prado): a leakage-free secondary model that sizes/filters
the primary signal.

The primary strategy decides WHICH names to hold (the top-quantile longs). The
meta-model decides HOW MUCH to trust each of those bets: it is a binary
classifier trained to predict P(this long earns a positive forward return) from
causal, as-of features. The predicted probability then scales or filters the
position. Trained walk-forward with an embargo between train and test folds, so
it never sees the future it is trying to predict.

This is an optional sizing overlay on top of the existing book; it does not
change which names the primary factor selects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .factor_ic import _forward_return
from .financial_ml import bet_size_from_prob
from .triple_barrier import daily_vol, triple_barrier_outcome


@dataclass
class MetaResult:
    oos_proba: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    auc: float = float("nan")
    n: int = 0
    base_rate: float = float("nan")
    n_folds_used: int = 0


def price_features(close: pd.DataFrame, asof: pd.Timestamp, names: Optional[Sequence[str]] = None,
                   lookbacks: Sequence[int] = (21, 63, 126)) -> pd.DataFrame:
    """Causal per-name price features as-of `asof` (rows=names, cols=features)."""
    hist = close.loc[:asof]
    cols = list(names) if names is not None else list(close.columns)
    feats = {}
    for lb in lookbacks:
        if len(hist) > lb:
            feats[f"ret_{lb}"] = hist.iloc[-1] / hist.iloc[-1 - lb] - 1.0
    rets = hist.pct_change(fill_method=None)
    if len(rets) > 63:
        feats["vol_63"] = rets.iloc[-63:].std(ddof=0)
    if len(hist) > 252:
        feats["dist_high"] = hist.iloc[-1] / hist.iloc[-252:].max() - 1.0
    if not feats:
        return pd.DataFrame()
    return pd.DataFrame(feats).reindex(cols).dropna(how="any")


def build_meta_dataset(close: pd.DataFrame, rebal_dates: Sequence[pd.Timestamp],
                       score_fn: Callable[[pd.Timestamp], pd.Series],
                       feature_fn: Optional[Callable] = None, top_quantile: float = 0.2,
                       horizon_days: int = 21, min_names: int = 10,
                       labeling: str = "horizon", pt_mult: float = 2.0,
                       sl_mult: float = 2.0, vol_span: int = 20, return_spans: bool = False):
    """Build (X, y, dates) for the primary signal's longs.

    For each rebalance the top-`top_quantile` names by `score_fn` are the bets;
    features come from `feature_fn(asof)` (default `price_features`, causal). The
    label marks a "successful" bet: labeling="horizon" (default) labels 1 if the
    forward `horizon_days` return is positive; labeling="triple_barrier" labels by
    the path-dependent, volatility-scaled triple barrier (pt_mult/sl_mult over
    `horizon_days`). Returns aligned
    (X DataFrame, y Series of 0/1, dates Series of the rebalance date per row).
    """
    feature_fn = feature_fn or (lambda asof: price_features(close, asof))
    rows_x, ys, dts, t1s = [], [], [], []
    vol_cache: dict = {}
    for t in rebal_dates:
        t = pd.Timestamp(t)
        if t not in close.index:
            continue
        scores = score_fn(t)
        if scores is None or scores.dropna().size < min_names:
            continue
        scores = scores.dropna()
        k = max(1, int(round(top_quantile * scores.size)))
        longs = scores.sort_values(ascending=False).head(k).index
        feats = feature_fn(t)
        if feats is None or feats.empty:
            continue
        cand = longs.intersection(feats.index)
        if labeling == "triple_barrier":
            for s in cand:
                prices = close[s].dropna()
                if s not in vol_cache:
                    vol_cache[s] = daily_vol(prices, vol_span)
                v = float(vol_cache[s].get(t, float("nan")))
                if not np.isfinite(v) or v <= 0:
                    continue
                out = triple_barrier_outcome(prices, t, pt_mult * v, sl_mult * v, horizon_days)
                if out is None:
                    continue
                rows_x.append(feats.loc[s])
                ys.append(out["label"])
                dts.append(t)
                t1s.append(pd.Timestamp(out["t_touch"]))
        else:
            fwd = _forward_return(close, t, horizon_days).dropna()
            pos_t = close.index.get_loc(t)
            t1 = close.index[min(pos_t + horizon_days, len(close.index) - 1)]
            for s in cand.intersection(fwd.index):
                rows_x.append(feats.loc[s])
                ys.append(1 if fwd[s] > 0 else 0)
                dts.append(t)
                t1s.append(t1)
    if not rows_x:
        empty = (pd.DataFrame(), pd.Series(dtype=int), pd.Series(dtype="datetime64[ns]"))
        return (*empty, pd.Series(dtype="datetime64[ns]")) if return_spans else empty
    X = pd.DataFrame(rows_x).reset_index(drop=True)
    y = pd.Series(ys, dtype=int)
    dates = pd.Series(dts)
    if return_spans:
        return X, y, dates, pd.Series(t1s)
    return X, y, dates


def walk_forward_meta(X: pd.DataFrame, y: pd.Series, dates: pd.Series, n_folds: int = 5,
                      embargo: int = 1, model_fn: Optional[Callable] = None,
                      sample_weight: Optional[np.ndarray] = None) -> MetaResult:
    """Expanding-window walk-forward classification, by rebalance-date folds.

    For each test fold the model trains only on earlier dates, with the last
    `embargo` train dates dropped to break the label-overlap seam (leakage-free).
    Out-of-sample probabilities are collected for the test rows; fold 0 has none.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    if X.empty or y.empty:
        return MetaResult(base_rate=float("nan"))
    uniq = sorted(pd.unique(dates))
    n_folds = max(2, min(n_folds, len(uniq)))
    folds = [list(f) for f in np.array_split(np.array(uniq, dtype=object), n_folds)]

    proba = pd.Series(index=X.index, dtype=float)
    used = 0
    for k in range(1, len(folds)):
        train_dates = set().union(*folds[:k])
        if embargo > 0:
            for d in sorted(train_dates)[-embargo:]:
                train_dates.discard(d)
        test_dates = set(folds[k])
        tr = dates.isin(train_dates).values
        te = dates.isin(test_dates).values
        if tr.sum() < 20 or te.sum() < 1 or y[tr].nunique() < 2:
            continue
        mdl = model_fn() if model_fn else LogisticRegression(max_iter=500)
        sw = sample_weight[np.where(tr)[0]] if sample_weight is not None else None
        try:
            mdl.fit(X[tr].values, y[tr].values, sample_weight=sw)
        except TypeError:
            mdl.fit(X[tr].values, y[tr].values)
        proba.iloc[np.where(te)[0]] = mdl.predict_proba(X[te].values)[:, 1]
        used += 1

    oos = proba.dropna()
    auc = float("nan")
    if oos.size >= 10:
        yt = y.reindex(oos.index)
        if yt.nunique() == 2:
            auc = float(roc_auc_score(yt.values, oos.values))
    return MetaResult(oos_proba=oos, auc=auc, n=int(oos.size),
                      base_rate=float(y.mean()), n_folds_used=used)


def apply_meta_sizing(weights: pd.Series, proba: pd.Series, mode: str = "scale",
                      threshold: float = 0.5) -> pd.Series:
    """Resize long weights by meta probabilities, renormalised to the original gross.

    mode="scale": multiply each weight by its probability (missing -> mean P).
    mode="filter": zero weights whose probability is below `threshold`.
    """
    w = weights.astype(float).copy()
    p = proba.reindex(w.index)
    gross = float(w[w > 0].sum())
    if mode == "filter":
        w = w.where(p >= threshold, 0.0)
    elif mode == "bet_size":
        fill = float(p.mean()) if p.notna().any() else 0.5
        w = w * bet_size_from_prob(p.fillna(fill).clip(0.5, 1.0))
    else:
        fill = float(p.mean()) if p.notna().any() else 1.0
        w = w * p.fillna(fill)
    total = float(w.sum())
    if total > 0 and gross > 0:
        w = w / total * gross
    return w
