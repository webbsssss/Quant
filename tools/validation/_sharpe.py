"""Ledoit-Wolf (2008) test of the difference of two Sharpe ratios, with Newey-West errors."""

import math

import numpy as np
import pandas as pd
from scipy import stats


def nw_cov(Y, lags):
    """Newey-West (Bartlett kernel) long-run covariance of the rows of Y."""
    Y = Y - Y.mean(axis=0)
    T = Y.shape[0]
    S = Y.T @ Y / T
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        G = Y[lag:].T @ Y[:-lag] / T
        S += w * (G + G.T)
    return S


def sharpe_diff(r1, r2, lags, ppy):
    """Sharpe(r1) - Sharpe(r2) on excess returns (delta method); one-sided p-value for > 0.

    ppy annualises the difference and its standard error (periods per year).
    """
    d = pd.concat([r1, r2], axis=1).dropna().values
    x1, x2 = d[:, 0], d[:, 1]
    T = len(x1)
    m1, m2, g1, g2 = x1.mean(), x2.mean(), (x1 ** 2).mean(), (x2 ** 2).mean()
    s1, s2 = math.sqrt(g1 - m1 ** 2), math.sqrt(g2 - m2 ** 2)
    diff = m1 / s1 - m2 / s2
    grad = np.array([g1 / s1 ** 3, -g2 / s2 ** 3, -m1 / (2 * s1 ** 3), m2 / (2 * s2 ** 3)])
    Y = np.column_stack([x1, x2, x1 ** 2, x2 ** 2])
    se = math.sqrt(grad @ nw_cov(Y, lags) @ grad / T)
    z = diff / se
    return {"sr_diff_ann": diff * math.sqrt(ppy), "se_ann": se * math.sqrt(ppy), "z": z,
            "p_one_sided": float(1 - stats.norm.cdf(z))}
