"""Statistics for one period's returns file written by run_period.py.

    python tools/validation/period_stats.py --tag holdout --rc --rc-light
    python tools/validation/period_stats.py --tag insample --after 2026-06-30   # forward slice
    python tools/validation/period_stats.py --tag insample --before 2026-06-02  # design sample

Performance (CAGR over actual calendar days; Sharpe = mean daily excess return / std x
sqrt(trading days per year in the data); max drawdown) and, for each comparison pair:
Ledoit-Wolf (2008) test of the Sharpe difference with Newey-West errors (20 and 63 lags,
daily; 3 lags, monthly), HAC mean of the return difference, and a HAC CAPM alpha.
--rc adds White's Reality Check over the five single configs (the repo's implementation
plus arch's White RC and Hansen SPA), against three equal-weight benchmarks, raw and at equal
risk. Needs `pip install arch statsmodels`. Writes <tag>[_after_X][_before_Y]_stats.json.
"""

import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from _shared import DEFAULT_OUT, REPO
from _sharpe import sharpe_diff as _sharpe_diff
from arch.bootstrap import SPA, optimal_block_length
from scipy import stats

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--dir", default=DEFAULT_OUT, help="folder with run_period.py outputs")
ap.add_argument("--rc", action="store_true", help="multiple-testing checks over the 5 configs")
ap.add_argument("--rc-light", action="store_true", help="with --rc: skip the seed and block sweeps")
ap.add_argument("--after", default=None, help="only use returns after this date")
ap.add_argument("--before", default=None, help="only use returns on or before this date")
args = ap.parse_args()

sys.path.insert(0, REPO)
from src.robustness import reality_check as repo_rc  # noqa: E402

R = pd.read_csv(os.path.join(args.dir, f"{args.tag}_returns.csv"), index_col=0, parse_dates=True)
if args.after:
    R = R.loc[R.index > pd.Timestamp(args.after)]
if args.before:
    R = R.loc[R.index <= pd.Timestamp(args.before)]
R = R.iloc[1:] if R.iloc[0].isna().all() else R
RF_D = 0.065 / 252
years = (R.index[-1] - R.index[0]).days / 365.25 + 1 / 252
PPY = len(R) / years
LAGS = 20


def perf(r):
    r = r.dropna()
    g = float((1 + r).prod())
    n = len(r)
    yrs = n / PPY
    ex = r - RF_D
    eq = (1 + r).cumprod()
    return {"cagr": g ** (1 / yrs) - 1, "cagr_repo252": g ** (252 / n) - 1, "period_return": g - 1,
            "vol": float(r.std(ddof=1) * math.sqrt(PPY)),
            "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(PPY)),
            "maxdd": float((eq / eq.cummax() - 1).min()), "n": n}


def sharpe_diff(r1, r2, lags=LAGS, ppy=None):
    """Ledoit-Wolf (2008) HAC test of Sharpe(r1) - Sharpe(r2) on excess returns; one-sided p for > 0."""
    return _sharpe_diff(r1, r2, lags, ppy or PPY)


def hac_mean(x, lags=LAGS, ppy=None):
    ppy = ppy or PPY
    x = x.dropna()
    res = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"mean_ann": float(res.params[0] * ppy), "t": float(res.tvalues[0]),
            "p_one_sided": float(1 - stats.norm.cdf(res.tvalues[0]))}


def alpha(rs, rb, lags=LAGS, ppy=None):
    ppy = ppy or PPY
    d = pd.concat([rs - RF_D, rb - RF_D], axis=1).dropna()
    res = sm.OLS(d.iloc[:, 0].values, sm.add_constant(d.iloc[:, 1].values)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_ann": float(res.params[0] * ppy), "t": float(res.tvalues[0]), "beta": float(res.params[1]),
            "p_one_sided": float(1 - stats.norm.cdf(res.tvalues[0]))}


def monthly(r):
    r = r.dropna()
    g = (1 + r).groupby([r.index.year, r.index.month])
    m = g.prod() - 1
    n = g.size()
    rf = (1 + RF_D) ** n - 1
    return m, rf


def compare(a, b):
    ra, rb = R[a], R[b]
    out = {"daily": {"sharpe": sharpe_diff(ra - RF_D, rb - RF_D),
                     "sharpe_lag63": sharpe_diff(ra - RF_D, rb - RF_D, lags=63),
                     "raw_excess": hac_mean(ra - rb), "alpha": alpha(ra, rb)}}
    ma, rfa = monthly(ra)
    mb, _ = monthly(rb)
    if len(ma) >= 12:
        ea, eb = ma - rfa, mb - rfa
        out["monthly"] = {"sharpe": sharpe_diff(ea, eb, lags=3, ppy=12),
                          "raw_excess": hac_mean(ma - mb, lags=3, ppy=12),
                          "n_months": int(len(ma))}
    return out


report = {"tag": args.tag, "first": str(R.index[0].date()), "last": str(R.index[-1].date()),
          "n_days": len(R), "ppy": PPY, "perf": {c: perf(R[c]) for c in R.columns if R[c].notna().sum() > 20}}

pairs = [("ENS", "EW_overlay", "H1 selection: strategy vs equal weight with the same overlay"),
         ("ENS", "EW_plain", "H2 strategy vs holding the eligible universe"),
         ("ENS", "EW_BH_repo", "strategy vs the repo's buy-and-hold equal weight"),
         ("ENS_plain", "EW_plain", "H3 selection without any overlay"),
         ("EW_overlay", "EW_plain", "overlay alone, on equal weight"),
         ("ENS", "ENS_plain", "overlay on the strategy"),
         ("ENS_fixed", "EW_fixed", "selection under the fixed overlay"),
         ("ENS_fixed", "ENS", "fixed overlay vs original overlay"),
         ("ENS", "NIFTYBEES_tr", "strategy vs NIFTY total-return proxy"),
         ("ENS_momonly", "EW_overlay", "diagnostic: momentum only"),
         ("ENS_lowvolonly", "EW_overlay", "diagnostic: low volatility only"),
         ("ENS", "ENS_gross", "cost drag"),
         ("TOP8", "EW_plain", "exploratory: live top-8 vs holding the eligible universe"),
         ("TOP8_plain", "EW_plain", "exploratory: top-8 without overlay vs the universe"),
         ("TOP8", "ENS", "exploratory: live top-8 vs the evidence-pack strategy"),
         ("TOP8_plain", "ENS_plain", "exploratory: top-8 vs ensemble, both without overlay"),
         ("TOP8", "TOP8_plain", "exploratory: overlay on top-8"),
         ("TOP8", "NIFTYBEES_tr", "exploratory: live top-8 vs NIFTY total-return proxy")]
report["comparisons"] = {}
for a, b, label in pairs:
    if a in R and b in R and R[a].notna().sum() > 20 and R[b].notna().sum() > 20:
        report["comparisons"][f"{a} vs {b}"] = {"label": label, **compare(a, b)}

# Overlay diagnostics.
ov = {}
for tag in ("ENS", "ENS_fixed", "EW_overlay", "EW_fixed", "q0.20", "TOP8"):
    p = os.path.join(args.dir, f"{args.tag}_overlay_{tag}.csv")
    if os.path.exists(p):
        o = pd.read_csv(p, parse_dates=["date"])
        if args.after:
            o = o[o["date"] > pd.Timestamp(args.after)]
        if args.before:
            o = o[o["date"] <= pd.Timestamp(args.before)]
        s = o[o["rv"].notna()]
        ov[tag] = {"k_mean": float(s["k"].mean()), "share_levered": float((s["k"] > 1).mean()),
                   "share_at_1.5": float((s["k"] >= 1.5 - 1e-9).mean()),
                   "realized_vol": report["perf"].get(tag, {}).get("vol")}
report["overlay"] = ov

if args.rc:
    qs = [c for c in ["q0.10", "q0.15", "q0.20", "q0.25", "q0.30"] if c in R]
    rc = {}
    for bench in ("EW_BH_repo", "EW_overlay", "EW_plain"):
        X = R[qs].sub(R[bench], axis=0).dropna()
        s_b = R[bench].loc[X.index].std()
        # Equal risk: each config against the benchmark scaled to the config's volatility.
        dil = pd.DataFrame({q: (R[q].loc[X.index] - RF_D) - (R[q].loc[X.index].std() / s_b) *
                            (R[bench].loc[X.index] - RF_D) for q in qs})
        entry = {}
        for name, M in (("raw", X), ("equal_risk", dil)):
            e = {"repo_seed7_n1000": repo_rc(M, n_boot=1000)["pvalue"],
                 "repo_seed7_n10000": repo_rc(M, n_boot=10000)["pvalue"]}
            if args.rc_light:
                seeds = [e["repo_seed7_n1000"]]
                e["repo_by_block"] = {}
            else:
                seeds = [repo_rc(M, n_boot=1000, seed=s)["pvalue"] for s in range(20)]
                e["repo_by_block"] = {b: repo_rc(M, expected_block=b, n_boot=4000)["pvalue"]
                                      for b in (5, 10, 20, 40, 63, 126)}
            e["repo_20_seeds_min_max"] = [min(seeds), max(seeds)]
            spa_rc = SPA(np.zeros(len(M)), -M.values, block_size=20, reps=10000, seed=11, studentize=False)
            spa_rc.compute()
            spa_h = SPA(np.zeros(len(M)), -M.values, block_size=20, reps=10000, seed=11, studentize=True)
            spa_h.compute()
            e["arch_white_rc_upper"] = float(spa_rc.pvalues["upper"])
            e["arch_hansen_spa_consistent"] = float(spa_h.pvalues["consistent"])
            obl = optimal_block_length(M.iloc[:, 2].values)
            e["politis_white_block_q0.20"] = float(obl["stationary"].iloc[0])
            entry[name] = e
        rc[bench] = entry
    report["reality_check"] = rc

suffix = (f"_after_{args.after}" if args.after else "") + (f"_before_{args.before}" if args.before else "")
path = os.path.join(args.dir, f"{args.tag}{suffix}_stats.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=1, default=float)

print(f"== {args.tag}{suffix}: {report['first']} to {report['last']}, {report['n_days']} days, {PPY:.1f} days/yr")
cols = ["ENS", "q0.20", "ENS_plain", "ENS_fixed", "EW_overlay", "EW_plain", "EW_fixed", "EW_BH_repo",
        "NIFTY_price", "NIFTYBEES_tr", "ENS_momonly", "ENS_lowvolonly", "ENS_gross", "TOP8", "TOP8_plain"]
print(f"{'series':16s} {'CAGR':>7s} {'CAGR252':>8s} {'period':>8s} {'vol':>6s} {'Sharpe':>7s} {'maxDD':>7s}")
for c in cols:
    if c in report["perf"]:
        p = report["perf"][c]
        print(f"{c:16s} {p['cagr']:7.2%} {p['cagr_repo252']:8.2%} {p['period_return']:8.2%} {p['vol']:6.1%} "
              f"{p['sharpe']:7.2f} {p['maxdd']:7.1%}")
print()
for k, v in report["comparisons"].items():
    d = v["daily"]
    line = (f"{k:28s} dSR {d['sharpe']['sr_diff_ann']:+.2f} (z {d['sharpe']['z']:+.2f}, p {d['sharpe']['p_one_sided']:.3f}; "
            f"lag63 z {d['sharpe_lag63']['z']:+.2f}) | raw {d['raw_excess']['mean_ann']:+.2%} t {d['raw_excess']['t']:+.2f} | "
            f"alpha {d['alpha']['alpha_ann']:+.2%} t {d['alpha']['t']:+.2f} b {d['alpha']['beta']:.2f}")
    if "monthly" in v:
        m = v["monthly"]
        line += f" | monthly dSR z {m['sharpe']['z']:+.2f} raw t {m['raw_excess']['t']:+.2f}"
    print(line)
print()
for k, v in ov.items():
    print(f"overlay {k}: mean k {v['k_mean']:.2f}, levered {v['share_levered']:.0%} of rebalances, "
          f"at 1.5x {v['share_at_1.5']:.0%}, realized vol {v['realized_vol']:.1%}")
if args.rc:
    print()
    for bench, entry in report["reality_check"].items():
        for name, e in entry.items():
            print(f"RC vs {bench:11s} {name:10s}: repo p {e['repo_seed7_n1000']:.3f} (n10k {e['repo_seed7_n10000']:.3f}, "
                  f"seeds {e['repo_20_seeds_min_max'][0]:.3f}-{e['repo_20_seeds_min_max'][1]:.3f}) | arch RC "
                  f"{e['arch_white_rc_upper']:.3f} | Hansen SPA {e['arch_hansen_spa_consistent']:.3f} | by block "
                  + " ".join(f"{b}:{p:.3f}" for b, p in e["repo_by_block"].items())
                  + f" | PW block {e['politis_white_block_q0.20']:.0f}")
print("saved", os.path.relpath(path, REPO) if path.startswith(REPO) else path)
