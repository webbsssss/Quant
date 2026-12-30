"""
Statistical robustness: bootstrap confidence intervals and a multiple-testing
control, built in-house (numpy/scipy) to match how this project already
computes DSR and PBO from scratch.

Two tools, both aimed at the same honesty goal - distinguishing genuine edge
from luck-amplified-by-search:

  * Stationary-bootstrap confidence intervals (Politis & Romano, 1994) for any
    return-series metric (Sharpe, CAGR, max drawdown). Resamples blocks of
    random geometric length so serial correlation in returns is preserved, so
    the intervals are not the (too-tight) i.i.d. ones.
  * White's Reality Check (2000): given the per-period excess returns of every
    configuration that was searched (e.g. the top-quantile grid) over a
    benchmark, it returns the probability that the BEST one is no better than
    the benchmark once the search itself is accounted for. A high p-value means
    the apparent outperformance could be a artefact of trying many configs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

TRADING_DAYS = 252


def stationary_bootstrap_indices(n: int, expected_block: float, n_boot: int,
                                 rng: np.random.Generator) -> np.ndarray:
    """Row-wise resample indices for the stationary bootstrap.

    Returns an (n_boot, n) integer array. Each row is built by drawing blocks
    whose length is Geometric(1/expected_block), wrapping around the series.
    """
    if n <= 0:
        return np.zeros((n_boot, 0), dtype=int)
    p = 1.0 / max(1e-9, float(expected_block))
    idx = np.empty((n_boot, n), dtype=int)
    for b in range(n_boot):
        i = int(rng.integers(0, n))
        for t in range(n):
            if t == 0 or rng.random() < p:
                i = int(rng.integers(0, n))
            else:
                i = (i + 1) % n
            idx[b, t] = i
    return idx


def ann_sharpe(r: np.ndarray, rf_annual: float = 0.065, ppy: int = TRADING_DAYS) -> float:
    """Annualised Sharpe of a return array (matches benchmark.performance_stats)."""
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return 0.0
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return 0.0
    cagr = growth ** (ppy / r.size) - 1.0
    vol = float(r.std(ddof=1)) * np.sqrt(ppy)
    return (cagr - rf_annual) / vol if vol > 0 else 0.0


def cagr(r: np.ndarray, ppy: int = TRADING_DAYS) -> float:
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 1:
        return 0.0
    growth = float(np.prod(1.0 + r))
    return growth ** (ppy / r.size) - 1.0 if growth > 0 else -1.0


def max_drawdown(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 1:
        return 0.0
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min() / peak[np.argmin(equity - peak)]) if peak.size else 0.0


def bootstrap_metric_ci(returns, metric_fn: Callable[[np.ndarray], float],
                        expected_block: float = 20.0, n_boot: int = 1000,
                        alpha: float = 0.05, seed: int = 7) -> dict:
    """Stationary-bootstrap (1-alpha) percentile CI for `metric_fn` on `returns`."""
    r = np.asarray(getattr(returns, "values", returns), dtype=float)
    r = r[~np.isnan(r)]
    out = {"point": float("nan"), "lo": float("nan"), "hi": float("nan"),
           "mean": float("nan"), "n_boot": int(n_boot), "n_obs": int(r.size)}
    if r.size < 8:
        return out
    point = float(metric_fn(r))
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(r.size, expected_block, n_boot, rng)
    samples = np.array([metric_fn(r[ix]) for ix in idx], dtype=float)
    samples = samples[np.isfinite(samples)]
    out["point"] = point
    if samples.size:
        lo, hi = np.percentile(samples, [100 * alpha / 2.0, 100 * (1.0 - alpha / 2.0)])
        out.update(lo=float(lo), hi=float(hi), mean=float(samples.mean()))
    return out


def reality_check(excess_matrix, expected_block: float = 20.0, n_boot: int = 1000,
                  seed: int = 7) -> dict:
    """White's Reality Check p-value over candidate strategies.

    `excess_matrix`: rows = periods, columns = candidate configs, values = each
    config's return in EXCESS of the benchmark. Returns the bootstrap p-value
    for H0: the best config does not beat the benchmark. Low p-value = the best
    config's edge survives the multiple-configs search.
    """
    D = np.asarray(getattr(excess_matrix, "values", excess_matrix), dtype=float)
    if D.ndim == 1:
        D = D.reshape(-1, 1)
    D = D[~np.isnan(D).any(axis=1)]
    res = {"stat": float("nan"), "pvalue": float("nan"),
           "n_strategies": int(D.shape[1] if D.ndim == 2 else 0),
           "n_boot": int(n_boot), "n_obs": int(D.shape[0])}
    if D.shape[0] < 16 or D.shape[1] < 1:
        return res
    t_obs = D.shape[0]
    means = D.mean(axis=0)
    v_stat = float(np.sqrt(t_obs) * means.max())
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(t_obs, expected_block, n_boot, rng)
    v_boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        mb = D[idx[b]].mean(axis=0)
        v_boot[b] = np.sqrt(t_obs) * (mb - means).max()
    res.update(stat=v_stat, pvalue=float((v_boot >= v_stat).mean()))
    return res
