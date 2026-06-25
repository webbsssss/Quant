"""Financial machine-learning utilities (Lopez de Prado).

Four leakage-free building blocks that strengthen the meta-labeling layer
without touching the primary factor strategy:

  * Fractional differentiation (fixed-width window) - make a price series closer
    to stationary while preserving long memory, for better ML features.
  * Sample weighting for overlapping labels - concurrency, average uniqueness,
    and sequential bootstrap, so the meta-model is not fooled by the heavy label
    overlap that triple-barrier / horizon labels create.
  * Mean-Decrease-Accuracy (MDA) feature importance - permutation importance over
    purged cross-validation folds, an honest read of which features matter.
  * Probability bet sizing - turn a meta-model probability into a signed bet
    size in (-1, 1).

Everything here is causal: a value at time t uses only information up to t.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd


def ffd_weights(d: float, thresh: float = 1e-4, max_size: int = 10000) -> np.ndarray:
    """Fixed-width fractional-difference weights, truncated where |w| < thresh.

    Returned oldest-to-newest so a dot product with a trailing price window gives
    the differenced value. w[newest] = 1; w[k] = -w[k-1] * (d - k + 1) / k.
    """
    w = [1.0]
    k = 1
    while k < max_size:
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
        k += 1
    return np.array(w[::-1])


def frac_diff_ffd(series: pd.Series, d: float, thresh: float = 1e-4) -> pd.Series:
    """Fixed-width-window fractional differentiation of a (usually log-price) series.

    The result is closer to stationary than the level but keeps long memory
    (unlike a full first difference, which discards it). Causal: the value at t
    uses only the trailing window up to and including t.
    """
    s = series.astype(float)
    w = ffd_weights(d, thresh)
    width = len(w)
    out = pd.Series(index=s.index, dtype=float)
    vals = s.to_numpy()
    for i in range(width - 1, len(s)):
        window = vals[i - width + 1: i + 1]
        if np.isnan(window).any():
            continue
        out.iloc[i] = float(np.dot(w, window))
    return out


def _spans(t0s: Sequence, t1s: Sequence):
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in zip(t0s, t1s)]


def num_concurrent_events(bar_index, t0s: Sequence, t1s: Sequence) -> pd.Series:
    """Count, for each bar, how many label spans [t0, t1] overlap it."""
    idx = pd.DatetimeIndex(bar_index)
    count = pd.Series(0.0, index=idx)
    for t0, t1 in _spans(t0s, t1s):
        count.loc[(idx >= t0) & (idx <= t1)] += 1.0
    return count


def average_uniqueness(bar_index, t0s: Sequence, t1s: Sequence) -> np.ndarray:
    """Average uniqueness of each label = mean over its span of 1 / concurrency.

    A label that lives entirely alone scores 1.0; one that fully overlaps k-1
    others averages about 1/k. This is the core overlap correction.
    """
    idx = pd.DatetimeIndex(bar_index)
    conc = num_concurrent_events(idx, t0s, t1s).replace(0.0, np.nan)
    out = np.zeros(len(t0s))
    for i, (t0, t1) in enumerate(_spans(t0s, t1s)):
        span = conc.loc[(idx >= t0) & (idx <= t1)]
        out[i] = float((1.0 / span).mean()) if span.notna().any() else 0.0
    return out


def uniqueness_weights(bar_index, t0s: Sequence, t1s: Sequence) -> np.ndarray:
    """Sample weights proportional to average uniqueness, normalised to mean 1."""
    u = average_uniqueness(bar_index, t0s, t1s)
    total = u.sum()
    if total <= 0:
        return np.ones(len(u))
    return u * len(u) / total


def indicator_matrix(bar_index, t0s: Sequence, t1s: Sequence) -> np.ndarray:
    """Binary (bars x labels) matrix: 1 where a label span covers a bar."""
    idx = pd.DatetimeIndex(bar_index)
    m = np.zeros((len(idx), len(t0s)))
    for j, (t0, t1) in enumerate(_spans(t0s, t1s)):
        m[(idx >= t0) & (idx <= t1), j] = 1.0
    return m


def sequential_bootstrap(ind_m: np.ndarray, n_samples: Optional[int] = None,
                         rng: Optional[np.random.Generator] = None) -> List[int]:
    """Sequential bootstrap (Lopez de Prado): draw labels one at a time, each step
    favouring labels that least overlap those already drawn. Produces a sample of
    higher average uniqueness than an IID draw. ind_m is the bars x labels matrix.
    """
    rng = rng or np.random.default_rng()
    n_labels = ind_m.shape[1]
    n_samples = n_samples or n_labels
    conc = np.zeros(ind_m.shape[0])
    drawn: List[int] = []
    for _ in range(n_samples):
        avg_u = np.zeros(n_labels)
        for j in range(n_labels):
            span = ind_m[:, j] > 0
            if span.any():
                avg_u[j] = float(np.mean(1.0 / (conc[span] + 1.0)))
        ssum = avg_u.sum()
        pick = (int(rng.integers(n_labels)) if ssum <= 0
                else int(rng.choice(n_labels, p=avg_u / ssum)))
        drawn.append(pick)
        conc += ind_m[:, pick]
    return drawn


def mda_feature_importance(clf, X: pd.DataFrame, y: pd.Series, splits: Sequence,
                           sample_weight: Optional[np.ndarray] = None,
                           scoring: str = "neg_log_loss",
                           rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """Mean-Decrease-Accuracy importance over (train, test) splits.

    For each split: fit, score, then permute each feature in the test set and
    measure the score drop. Pass purged/embargoed folds for leakage safety.
    Returns mda_mean / mda_std per feature, sorted by mean importance.
    """
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, log_loss

    rng = rng or np.random.default_rng(0)
    feats = list(X.columns)
    imp = {f: [] for f in feats}
    Xv, yv = X.to_numpy(), np.asarray(y)

    for tr, te in splits:
        tr, te = np.asarray(tr), np.asarray(te)
        if len(tr) < 10 or len(te) < 5 or len(np.unique(yv[tr])) < 2:
            continue
        sw = sample_weight[tr] if sample_weight is not None else None
        mdl = clone(clf)
        try:
            mdl.fit(Xv[tr], yv[tr], sample_weight=sw)
        except TypeError:
            mdl.fit(Xv[tr], yv[tr])

        def _score(matrix, _mdl=mdl, _te=te):
            if scoring == "neg_log_loss" and hasattr(_mdl, "predict_proba"):
                proba = _mdl.predict_proba(matrix)
                return -log_loss(yv[_te], proba, labels=_mdl.classes_)
            return accuracy_score(yv[_te], _mdl.predict(matrix))

        base = _score(Xv[te])
        for j, f in enumerate(feats):
            permuted = Xv[te].copy()
            permuted[:, j] = rng.permutation(permuted[:, j])
            imp[f].append(base - _score(permuted))

    return pd.DataFrame({
        "mda_mean": {f: (np.mean(v) if v else 0.0) for f, v in imp.items()},
        "mda_std": {f: (np.std(v) if v else 0.0) for f, v in imp.items()},
    }).sort_values("mda_mean", ascending=False)


def bet_size_from_prob(prob, num_classes: int = 2):
    """Bet size in (-1, 1) from a predicted probability (Lopez de Prado).

    z = (prob - 1/num_classes) / sqrt(prob * (1 - prob)); size = 2 * Phi(z) - 1.
    For a long-only meta-model (prob = P(up)), size is 0 at prob 0.5 and rises to
    1 as prob approaches 1. Accepts a scalar, array, or Series.
    """
    from scipy.stats import norm

    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
    z = (p - 1.0 / num_classes) / np.sqrt(p * (1.0 - p))
    size = 2.0 * norm.cdf(z) - 1.0
    if isinstance(prob, pd.Series):
        return pd.Series(size, index=prob.index)
    if np.ndim(prob) == 0:
        return float(size)
    return size
