"""Check the Sharpe-difference test on simulated data.

    python tools/validation/check_sharpe_test.py

1. With no autocorrelation correction, its standard error should match the iid normal formula
   (Jobson-Korkie with Memmel's correction).
2. When the two Sharpe ratios are equal, a one-sided 5% test should reject about 5% of the time.
"""

import math

import numpy as np
import pandas as pd
from _sharpe import sharpe_diff

rng = np.random.default_rng(0)
T, rho = 1800, 0.85
mu1, s1, s2 = 0.0006, 0.009, 0.012
mu2 = mu1
cov = [[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]]

x = rng.multivariate_normal([mu1, mu2], cov, size=T)
res = sharpe_diff(pd.Series(x[:, 0]), pd.Series(x[:, 1]), lags=0, ppy=1)
sr1, sr2 = mu1 / s1, mu2 / s2
v = (2 - 2 * rho + 0.5 * (sr1 ** 2 + sr2 ** 2 - 2 * sr1 * sr2 * rho ** 2)) / T
print(f"standard error: test {res['se_ann']:.5f}, iid formula {math.sqrt(v):.5f}")

mu2_null = mu1 / s1 * s2
rejected = 0
for _ in range(1000):
    x = rng.multivariate_normal([mu1, mu2_null], cov, size=T)
    if sharpe_diff(pd.Series(x[:, 0]), pd.Series(x[:, 1]), lags=20, ppy=1)["p_one_sided"] < 0.05:
        rejected += 1
print(f"equal Sharpe ratios, one-sided 5% test: rejected {rejected / 10:.1f}% of 1,000 samples")
