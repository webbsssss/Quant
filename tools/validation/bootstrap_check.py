"""Second check of the main Sharpe comparisons with a paired stationary bootstrap (no HAC formula).

    python tools/validation/bootstrap_check.py --run holdout --run insample:before:2026-06-02 \
        --run insample:after:2026-06-30

Each --run is <tag>[:before|after:<date>], reading <tag>_returns.csv from --dir. Needs arch.
"""

import argparse
import math

import numpy as np
import pandas as pd
from _shared import DEFAULT_OUT
from arch.bootstrap import StationaryBootstrap

PAIRS = [("ENS", "EW_overlay"), ("ENS", "EW_plain"), ("ENS_plain", "EW_plain"), ("ENS", "ENS_plain"),
         ("EW_overlay", "EW_plain")]
RF_D = 0.065 / 252


def sr(x, ppy):
    return x.mean() / x.std(ddof=1) * math.sqrt(ppy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_OUT)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--reps", type=int, default=4000)
    args = ap.parse_args()
    for spec in args.run:
        tag, *rest = spec.split(":")
        R = pd.read_csv(f"{args.dir}/{tag}_returns.csv", index_col=0, parse_dates=True).iloc[1:]
        if rest:
            side, date = rest
            R = R.loc[R.index > pd.Timestamp(date)] if side == "after" else R.loc[R.index <= pd.Timestamp(date)]
        ppy = len(R) / ((R.index[-1] - R.index[0]).days / 365.25 + 1 / 252)
        print(f"== {spec}: {len(R)} days")
        for a, b in PAIRS:
            if a not in R or b not in R:
                continue
            X = (R[[a, b]] - RF_D).dropna().values
            obs = sr(pd.Series(X[:, 0]), ppy) - sr(pd.Series(X[:, 1]), ppy)
            bs = StationaryBootstrap(20, X, seed=5)
            draws = np.array([sr(pd.Series(d[0][0][:, 0]), ppy) - sr(pd.Series(d[0][0][:, 1]), ppy)
                              for d in bs.bootstrap(args.reps)])
            lo, hi = np.percentile(draws, [5, 95])
            p = float((draws - obs >= obs).mean())  # centred draws at least as large as observed
            print(f"   {a:10s} vs {b:10s}: dSR {obs:+.2f}, bootstrap 90% CI [{lo:+.2f}, {hi:+.2f}], "
                  f"z~{obs / draws.std(ddof=1):+.2f}, one-sided p~{p:.3f}")


if __name__ == "__main__":
    main()
