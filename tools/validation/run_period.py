"""Run the frozen strategy, comparison portfolios and variants for one period; save daily returns.

    python tools/validation/run_period.py --data-dir <folder> --start 2009-01-01 --end 2018-12-31 \
        --tag holdout --clean --top8

<folder> holds stocks/ and macro/ as written by fetch_data.py. Outputs go to --out (default
data/validation/, git-ignored): <tag>_returns.csv (daily returns of every series),
<tag>_meta.json (names used, cleaning log, run details) and <tag>_overlay_<series>.csv (the
volatility overlay's scale factor at each rebalance).

Series: q0.10 ... q0.30 (single top-quantile configs), ENS (the June 2026 evidence-pack
strategy: ensemble of the five, 12% overlay), ENS_plain (no overlay), EW_overlay / EW_plain
(equal weight over every eligible name, rebalanced monthly, net of costs, with / without the
overlay), ENS_fixed / EW_fixed (overlay that measures the unscaled target book's volatility),
ENS_momonly / ENS_lowvolonly (one factor only), ENS_gross (no costs), EW_BH_repo (the evidence
pack's buy-and-hold equal weight), NIFTY_price (^NSEI) and NIFTYBEES_tr (total-return proxy).
With --top8: TOP8 / TOP8_plain (the live/paper book: top-20% config capped at 8 names, with /
without the overlay).

The backtester is swapped, in memory only, for an instrumented copy of
src.cross_sectional.backtest_weights that also records the overlay; the run stops if the copy
does not reproduce the repo's backtester exactly.
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from _shared import DEFAULT_OUT, RENAMED, REPO

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True, help="folder with stocks/ and macro/")
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", default=DEFAULT_OUT)
ap.add_argument("--no-renamed", action="store_true", help="use the old tickers in src/config.py as-is")
ap.add_argument("--exclude-jumps", type=float, default=0.0,
                help="drop names with a one-day move larger than this (e.g. 0.30)")
ap.add_argument("--clean", action="store_true", help="treat runs of 5+ identical closes as missing")
ap.add_argument("--top8", action="store_true", help="also run the live top-8 book")
ap.add_argument("--quick", action="store_true", help="only q0.20 and ENS")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
sys.path.insert(0, REPO)
logging.disable(logging.CRITICAL)

import src.cross_sectional as cs  # noqa: E402
from src import config as cfgmod  # noqa: E402
from src.benchmark import equal_weight_equity, equity_to_returns  # noqa: E402
from src.cross_sectional import (  # noqa: E402
    CrossSectionalConfig,
    run_cross_sectional,
    run_cross_sectional_ensemble,
)
from src.execution_costs import TIER_MID_CAP, Segment, model_for_tier  # noqa: E402
from src.feature_engineering import FeatureEngineer  # noqa: E402

START, END = args.start, args.end
TD = cs.TRADING_DAYS
ORIG_BT = cs.backtest_weights
RECORD = {}

# ---------------------------------------------------------------- data
names = [s if args.no_renamed else RENAMED.get(s, s) for s in cfgmod.STOCK_UNIVERSE_MIDSMALL]
eng = FeatureEngineer(data_dir=args.data_dir)
price_dict = {}
for s in names:
    df = eng.load_stock_data(s)
    if df is not None and not df.empty:
        price_dict[s] = df
excluded = []
frozen_removed = {}
if args.clean:
    # A run of 5+ identical closes is a stale feed, not a price: keep its first day only.
    for s, df in price_dict.items():
        c = df["Close"]
        same = c.eq(c.shift(1))
        run_id = (~same).cumsum()
        run_len = same.groupby(run_id).transform("sum") + 1
        mask = same & (run_len >= 5)
        if mask.any():
            df = df.copy()
            cols = [col for col in ("Open", "High", "Low", "Close", "Volume") if col in df.columns]
            df.loc[mask, cols] = np.nan
            price_dict[s] = df
            frozen_removed[s] = int(mask.sum())
if args.exclude_jumps > 0:
    lo = pd.Timestamp(START) - pd.Timedelta(days=400)
    for s in list(price_dict):
        r = price_dict[s]["Close"].loc[lo:END].pct_change(fill_method=None)
        if r.abs().max() > args.exclude_jumps:
            excluded.append(s)
            del price_dict[s]
mdf = pd.read_csv(os.path.join(args.data_dir, "macro", "nifty50_index.csv"), index_col=0, parse_dates=True)
market_close = mdf["Close"].dropna()
if getattr(market_close.index, "tz", None) is not None:
    market_close.index = market_close.index.tz_localize(None)
rf = float(getattr(cfgmod, "RISK_FREE_RATE", 0.065))
cost_model = model_for_tier(TIER_MID_CAP, brokerage_rate=0.0003, segment=Segment.DELIVERY)
# The June 2026 evidence-pack configuration (12% overlay), frozen for these tests.
base = CrossSectionalConfig(w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=0.20,
                            long_short=False, target_vol=0.12, use_residual_momentum=True,
                            sector_neutral=False, w_sentiment=0.0)


class ZeroCost:
    def estimate_cost_inr(self, *a, **k):
        return 0.0


# ---------------------------------------------------------------- instrumented backtester
def make_bt(mode, tag):
    """Copy of src.cross_sectional.backtest_weights that also records the overlay.

    mode "original": the repo's overlay (volatility of the already-scaled equity curve).
    mode "fixed": volatility of the current unscaled target book over the same 63-day window.
    """
    rec = []
    RECORD[tag] = rec

    def bt(close_eval, target_weights, adv, cfg, cost_model=None, rf_annual=0.065,
           initial_capital=1_000_000):
        if cost_model is None:
            cost_model = model_for_tier(cs.TIER_LARGE_CAP, brokerage_rate=0.0003,
                                        segment=Segment.DELIVERY)
        syms = list(close_eval.columns)
        rets = close_eval.pct_change(fill_method=None).fillna(0.0)
        dates = close_eval.index
        rf_d = rf_annual / TD
        tw = target_weights.reindex(columns=syms).fillna(0.0)
        rebal_dates = [d for d in tw.index if d in set(dates)]
        rebal_lookup = {d: tw.loc[d] for d in rebal_dates}
        equity = pd.Series(index=dates, dtype=float)
        turnover = pd.Series(0.0, index=dates, dtype=float)
        w = pd.Series(0.0, index=syms)
        eq = float(initial_capital)
        total_cost = 0.0
        holdings_counts = []
        for i, t in enumerate(dates):
            if i > 0:
                r = rets.loc[t]
                invested = float(w.sum())
                port_ret = float((w * r).sum()) + (1.0 - invested) * rf_d
                eq *= (1.0 + port_ret)
                denom = 1.0 + port_ret
                if denom != 0:
                    w = (w * (1.0 + r)) / denom
            if t in rebal_lookup:
                target = rebal_lookup[t].copy()
                k, rv = 1.0, float("nan")
                if cfg.target_vol:
                    if mode == "original":
                        eq_hist = equity.loc[:t].dropna()
                        eq_ret = eq_hist.pct_change().dropna()
                        if len(eq_ret) >= cfg.vol_est_window:
                            rv = eq_ret.iloc[-cfg.vol_est_window:].std(ddof=1) * math.sqrt(TD)
                            if rv > 0:
                                k = min(max(cfg.target_vol / rv, cfg.vt_min), cfg.vt_max)
                                target = target * k
                    elif mode == "fixed":
                        if i >= cfg.vol_est_window + 1:
                            window = rets.iloc[i - cfg.vol_est_window:i]
                            pr = (window * target).sum(axis=1)
                            rv = pr.std(ddof=1) * math.sqrt(TD)
                            if rv > 0:
                                k = min(max(cfg.target_vol / rv, cfg.vt_min), cfg.vt_max)
                                target = target * k
                    else:
                        raise ValueError(mode)
                if cfg.no_trade_band and cfg.no_trade_band > 0:
                    within = (target - w).abs() < cfg.no_trade_band
                    target = target.where(~within, w)
                trade = (target - w).abs()
                turn = float(trade.sum())
                cost_inr = 0.0
                for s in syms:
                    d = float(trade[s])
                    if d > 0:
                        notional = d * eq
                        cost_inr += cost_model.estimate_cost_inr(
                            notional, adv.get(s, 0.0), is_buy=(target[s] >= w[s]))
                if eq > 0:
                    eq *= (1.0 - cost_inr / eq)
                total_cost += cost_inr
                turnover.loc[t] = turn
                w = target
                holdings_counts.append(int((target.abs() > 1e-9).sum()))
                rec.append({"date": str(t.date()), "k": k, "rv": rv, "invested": float(target.sum()),
                            "names": holdings_counts[-1], "turnover": turn, "cost_inr": cost_inr})
            equity.loc[t] = eq
        equity = equity.ffill()
        realized_turn = turnover[turnover > 0]
        return cs.PortfolioResult(
            equity=equity, turnover=turnover,
            avg_turnover=float(realized_turn.mean()) if not realized_turn.empty else 0.0,
            avg_holdings=float(np.mean(holdings_counts)) if holdings_counts else 0.0,
            total_cost_inr=float(total_cost), rebalances=len(holdings_counts))

    return bt


def run(tag, cfg, ensemble=False, mode="original", cost=None, instrument=True):
    cost = cost or cost_model
    if instrument:
        cs.backtest_weights = make_bt(mode, tag)
    try:
        if ensemble:
            res = run_cross_sectional_ensemble(price_dict, START, END, base_cfg=cfg, rf_annual=rf,
                                               market_close=market_close, sector_map=None,
                                               cost_model=cost)
        else:
            res = run_cross_sectional(price_dict, START, END, cfg, rf_annual=rf,
                                      market_close=market_close, sector_map=None, cost_model=cost)
    finally:
        cs.backtest_weights = ORIG_BT
    return res


t0 = time.time()
results, meta_runs = {}, {}

# The instrumented copy must reproduce the repo's backtester exactly.
ref = run("check_ref", replace(base, top_quantile=0.20), instrument=False)
chk = run("q0.20", replace(base, top_quantile=0.20))
max_rel = float((chk.equity / ref.equity - 1).abs().max())
assert max_rel < 1e-12, f"instrumented backtester differs from the repo: {max_rel}"
results["q0.20"] = chk

plan = []
if not args.quick:
    plan += [(f"q{q:.2f}", replace(base, top_quantile=q), False, "original", None)
             for q in (0.10, 0.15, 0.25, 0.30)]
plan += [("ENS", base, True, "original", None)]
if not args.quick:
    plan += [
        ("ENS_plain", replace(base, target_vol=None), True, "original", None),
        ("EW_overlay", replace(base, top_quantile=1.0), False, "original", None),
        ("EW_plain", replace(base, top_quantile=1.0, target_vol=None), False, "original", None),
        ("ENS_fixed", base, True, "fixed", None),
        ("EW_fixed", replace(base, top_quantile=1.0), False, "fixed", None),
        ("ENS_momonly", replace(base, w_lowvol=0.0), True, "original", None),
        ("ENS_lowvolonly", replace(base, w_momentum=0.0), True, "original", None),
        ("ENS_gross", base, True, "original", ZeroCost()),
    ]
if args.top8:
    # The live/paper book (cli.common._strategy_profile("midsmall", max_holdings=8) as of June
    # 2026): the top-20% config capped to the 8 best scores at 12.5% each.
    top8 = replace(base, max_holdings=8, max_weight=max(0.10, 1.0 / 8 + 1e-9))
    plan += [("TOP8", top8, False, "original", None),
             ("TOP8_plain", replace(top8, target_vol=None), False, "original", None)]
for tag, cfg, ens, mode, cost in plan:
    results[tag] = run(tag, cfg, ensemble=ens, mode=mode, cost=cost)

series = {tag: equity_to_returns(res.equity) for tag, res in results.items()}
ew_prices = {s: d["Close"].loc[START:END] for s, d in price_dict.items() if "Close" in d.columns}
ew_prices = {s: px for s, px in ew_prices.items() if not px.empty}
series["EW_BH_repo"] = equity_to_returns(equal_weight_equity(ew_prices, 1_000_000))
series["NIFTY_price"] = market_close.loc[START:END].pct_change(fill_method=None)
bees_path = os.path.join(args.data_dir, "macro", "niftybees.csv")
bees_repaired = None
if os.path.exists(bees_path):
    b = pd.read_csv(bees_path, index_col=0, parse_dates=True)["Close"]
    if getattr(b.index, "tz", None) is not None:
        b.index = b.index.tz_localize(None)
    rb = b.pct_change(fill_method=None)
    rn = market_close.reindex(b.index).pct_change(fill_method=None)
    bad = (rb - rn).abs() > 0.05  # bad ticks in the ETF feed: use the index's return that day
    rb[bad] = rn[bad]
    series["NIFTYBEES_tr"] = rb.loc[START:END]
    bees_repaired = int(bad.loc[START:END].sum())

idx = series["ENS"].index
out = pd.DataFrame({k: v.reindex(idx) for k, v in series.items()})
out.to_csv(os.path.join(args.out, f"{args.tag}_returns.csv"))

for tag, res in results.items():
    rec = pd.DataFrame(RECORD.get(tag, []))
    m = {"avg_turnover": res.avg_turnover, "avg_holdings": res.avg_holdings,
         "total_cost_inr": res.total_cost_inr, "rebalances": res.rebalances,
         "final_equity": float(res.equity.iloc[-1])}
    if not rec.empty and rec["rv"].notna().any():
        scaled = rec[rec["rv"].notna()]
        m.update({"k_mean": float(scaled["k"].mean()), "k_min": float(scaled["k"].min()),
                  "k_max": float(scaled["k"].max()), "k_share_above_1": float((scaled["k"] > 1).mean()),
                  "k_share_at_cap": float((scaled["k"] >= 1.5 - 1e-9).mean()),
                  "k_share_at_floor": float((scaled["k"] <= 0.3 + 1e-9).mean())})
    meta_runs[tag] = m
    if not rec.empty:
        rec.to_csv(os.path.join(args.out, f"{args.tag}_overlay_{tag}.csv"), index=False)

meta = {"tag": args.tag, "start": START, "end": END,
        "data_dir": (os.path.basename(os.path.normpath(args.data_dir)) if os.path.isabs(args.data_dir)
                     else args.data_dir.replace("\\", "/")),
        "options": {"clean": args.clean, "exclude_jumps": args.exclude_jumps, "no_renamed": args.no_renamed,
                    "top8": args.top8, "quick": args.quick},
        "names_requested": len(names), "names_loaded": len(price_dict),
        "names_missing": sorted(set(names) - set(price_dict) - set(excluded)),
        "excluded_for_jumps": excluded, "frozen_days_removed": frozen_removed,
        "niftybees_days_repaired": bees_repaired,
        "instrumented_vs_repo_max_rel_diff": max_rel,
        "n_days": int(len(idx)), "first_day": str(idx[0].date()), "last_day": str(idx[-1].date()),
        "rf": rf, "minutes": round((time.time() - t0) / 60, 1), "runs": meta_runs}
with open(os.path.join(args.out, f"{args.tag}_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=1)
print(json.dumps({k: v for k, v in meta.items() if k not in ("runs", "frozen_days_removed")}, indent=1))
