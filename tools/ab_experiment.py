"""
A/B experiment harness for the cross-sectional factor strategy (Track B).

Runs one or more ``CrossSectionalConfig`` variants over a universe on the SAME
cached price data and reports net-of-cost CAGR/Sharpe/Sortino/MaxDD/Calmar plus
turnover/holdings/cost, alongside the equal-weight and NIFTY benchmarks - so
portfolio-construction ideas can be compared apples-to-apples before any change
is promoted into the default strategy.

    python tools/ab_experiment.py --universe midsmall
    python tools/ab_experiment.py --universe extended --start 2019-01-01 --end 2026-06-01

Deterministic given the cached data in data/stocks/ and data/macro/. This is a
research tool: it does not modify the strategy or write into data/results/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config as cfg_mod  # noqa: E402
from src.benchmark import (  # noqa: E402
    buy_and_hold_equity,
    cscv_pbo,
    deflated_sharpe_ratio,
    equal_weight_equity,
    equity_to_returns,
    per_period_sharpe,
    performance_stats,
)
from src.cross_sectional import (  # noqa: E402
    SECTOR_MAP,
    CrossSectionalConfig,
    run_cross_sectional,
    run_cross_sectional_ensemble,
)
from src.execution_costs import (  # noqa: E402
    TIER_LARGE_CAP,
    TIER_MID_CAP,
    Segment,
    model_for_tier,
)
from src.feature_engineering import FeatureEngineer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RF = float(getattr(cfg_mod, "RISK_FREE_RATE", 0.065))


def load_universe(universe: str):
    """Return (price_dict, market_close, sector_map, cost_model) for a universe."""
    if universe == "midsmall":
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_MIDSMALL", [])
        tier = TIER_MID_CAP
    else:
        syms = getattr(cfg_mod, "STOCK_UNIVERSE_EXTENDED", cfg_mod.STOCK_UNIVERSE)
        tier = TIER_LARGE_CAP

    eng = FeatureEngineer()
    price_dict = {}
    for s in syms:
        df = eng.load_stock_data(s)
        if df is not None and not df.empty:
            price_dict[s] = df

    market_close = None
    mpath = os.path.join(BASE, "data", "macro", "nifty50_index.csv")
    if os.path.exists(mpath):
        mdf = pd.read_csv(mpath, index_col=0, parse_dates=True)
        if "Close" in mdf.columns:
            market_close = mdf["Close"].dropna()

    # Large-cap sector map, extended with the midcap GICS map when present.
    sector_map = dict(SECTOR_MAP)
    mid_path = os.path.join(BASE, "data", "universe", "sector_map_midsmall.json")
    if os.path.exists(mid_path):
        try:
            with open(mid_path) as fh:
                sector_map.update(json.load(fh))
        except Exception:
            pass

    cost_model = model_for_tier(tier, brokerage_rate=0.0003, segment=Segment.DELIVERY)
    return price_dict, market_close, sector_map, cost_model


def evaluate(cfg, price_dict, market_close, sector_map, cost_model, start, end):
    """Run one config and return (metrics dict, equity curve)."""
    res = run_cross_sectional(
        price_dict, start, end, cfg, rf_annual=RF, market_close=market_close,
        sector_map=sector_map, cost_model=cost_model,
    )
    stats = performance_stats(equity_to_returns(res.equity), RF)
    stats.update(
        avg_turnover=res.avg_turnover,
        avg_holdings=res.avg_holdings,
        total_cost_inr=res.total_cost_inr,
        rebalances=res.rebalances,
    )
    return stats, res.equity


def benchmark_rows(price_dict, start, end):
    """Equal-weight and NIFTY buy-and-hold benchmark metrics (gross of costs)."""
    rows = {}
    ew_prices = {
        s: d["Close"].loc[start:end]
        for s, d in price_dict.items()
        if d is not None and not d.empty and "Close" in d.columns
    }
    ew_prices = {s: px for s, px in ew_prices.items() if not px.empty}
    if ew_prices:
        eq = equal_weight_equity(ew_prices, 1_000_000)
        rows["EqualWeight B&H"] = performance_stats(equity_to_returns(eq), RF)

    npath = os.path.join(BASE, "data", "macro", "nifty50_index.csv")
    if os.path.exists(npath):
        ndf = pd.read_csv(npath, index_col=0, parse_dates=True)
        if "Close" in ndf.columns:
            nser = ndf["Close"].loc[start:end].dropna()
            if not nser.empty:
                eq = buy_and_hold_equity(nser, 1_000_000)
                rows["NIFTY50 B&H"] = performance_stats(equity_to_returns(eq), RF)
    return rows


def base_config(universe: str) -> CrossSectionalConfig:
    """The canonical evidence-pack config for a universe (the 'baseline')."""
    return CrossSectionalConfig(
        w_momentum=1.0, w_lowvol=1.0, w_reversal=0.0, top_quantile=0.20,
        long_short=False, target_vol=0.12, use_residual_momentum=True,
        sector_neutral=(universe != "midsmall"),
    )


def make_configs(universe: str) -> dict[str, CrossSectionalConfig]:
    """Named single-config variants to compare against 'baseline'. These use
    only EXISTING knobs plus the new weighting/no-trade-band fields; the
    factor-config ensemble is evaluated separately (it is not a single config).
    """
    base = base_config(universe)
    return {
        "baseline": base,
        "inv_vol": replace(base, weighting="inverse_vol"),
        "score_wt": replace(base, weighting="score"),
        "hrp": replace(base, weighting="hrp"),
        "band0.005": replace(base, no_trade_band=0.005),
        "band0.01": replace(base, no_trade_band=0.01),
        "band0.02": replace(base, no_trade_band=0.02),
    }


def evaluate_ensemble(base_cfg, member_quantiles, price_dict, market_close,
                      sector_map, cost_model, start, end):
    """Run the quantile ensemble and return (metrics dict, equity curve)."""
    res = run_cross_sectional_ensemble(
        price_dict, start, end, base_cfg=base_cfg, member_quantiles=member_quantiles,
        rf_annual=RF, market_close=market_close, sector_map=sector_map,
        cost_model=cost_model,
    )
    stats = performance_stats(equity_to_returns(res.equity), RF)
    stats.update(
        avg_turnover=res.avg_turnover,
        avg_holdings=res.avg_holdings,
        total_cost_inr=res.total_cost_inr,
        rebalances=res.rebalances,
    )
    return stats, res.equity


def main():
    ap = argparse.ArgumentParser(description="Cross-sectional A/B experiment harness")
    ap.add_argument("--universe", default="midsmall", choices=["midsmall", "extended"])
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-06-01")
    args = ap.parse_args()

    price_dict, market_close, sector_map, cost_model = load_universe(args.universe)
    print(f"Universe={args.universe}  symbols={len(price_dict)}  "
          f"window={args.start}..{args.end}  rf={RF:.3f}")
    if len(price_dict) < 20:
        print("Need >= 20 symbols; run `python main.py --collect-data` first.")
        return

    rows = {}
    for name, cfg in make_configs(args.universe).items():
        try:
            stats, _ = evaluate(cfg, price_dict, market_close, sector_map,
                                cost_model, args.start, args.end)
            rows[name] = stats
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: skipped ({e})")
    rows.update(benchmark_rows(price_dict, args.start, args.end))

    df = pd.DataFrame(rows).T
    show = ["cagr", "volatility", "sharpe", "sortino", "max_drawdown", "calmar",
            "avg_turnover", "avg_holdings", "total_cost_inr"]
    show = [c for c in show if c in df.columns]
    disp = df[show].copy()
    for c in ("cagr", "volatility", "max_drawdown"):
        if c in disp:
            disp[c] = (disp[c] * 100).map(lambda v: f"{v:6.1f}%" if pd.notna(v) else "-")
    for c in ("sharpe", "sortino", "calmar", "avg_turnover"):
        if c in disp:
            disp[c] = disp[c].map(lambda v: f"{v:6.2f}" if pd.notna(v) else "-")
    if "avg_holdings" in disp:
        disp["avg_holdings"] = disp["avg_holdings"].map(
            lambda v: f"{v:4.0f}" if pd.notna(v) else "-")
    if "total_cost_inr" in disp:
        disp["total_cost_inr"] = disp["total_cost_inr"].map(
            lambda v: f"{v:,.0f}" if pd.notna(v) else "-")
    print()
    print(disp.to_string())

    # --- Factor-config ensemble & the selection risk (PBO) it removes --------
    base = base_config(args.universe)
    member_qs = (0.10, 0.15, 0.20, 0.25, 0.30)
    member_rets, member_sharpe = {}, {}
    for q in member_qs:
        try:
            st, eq = evaluate(replace(base, top_quantile=q), price_dict, market_close,
                              sector_map, cost_model, args.start, args.end)
            member_rets[f"q{q:.2f}"] = equity_to_returns(eq)
            member_sharpe[q] = st["sharpe"]
        except Exception as e:  # noqa: BLE001
            print(f"  member q={q}: skipped ({e})")
    ens_stats, ens_eq = evaluate_ensemble(base, member_qs, price_dict, market_close,
                                          sector_map, cost_model, args.start, args.end)

    mat = pd.DataFrame(member_rets).dropna(how="any")
    pbo = cscv_pbo(mat, n_splits=10)
    rf_pp = RF / 252.0
    grid_trials = [per_period_sharpe(r.values, rf_pp) for r in member_rets.values()]
    dsr = deflated_sharpe_ratio(equity_to_returns(ens_eq), sr_trials=grid_trials, rf_annual=RF)

    print()
    print("Factor-config ensemble (equal blend of top-quantiles "
          f"{', '.join(f'{q:.2f}' for q in member_qs)}):")
    sh = [member_sharpe[q] for q in member_qs if q in member_sharpe]
    if sh:
        print(f"  single-config Sharpe range : {min(sh):.2f} .. {max(sh):.2f} "
              f"(you must pick one; spread {max(sh) - min(sh):.2f})")
    print(f"  ENSEMBLE Sharpe            : {ens_stats['sharpe']:.2f}   "
          f"CAGR {ens_stats['cagr'] * 100:.1f}%   MaxDD {ens_stats['max_drawdown'] * 100:.1f}%   "
          f"turnover {ens_stats['avg_turnover']:.2f}")
    pval = pbo.get("pbo")
    if pval is not None and pval == pval:  # not NaN
        print(f"  PBO over the quantile grid  : {pval:.1%}  "
              f"(selection overfitting you AVOID by blending instead of picking; "
              f"{pbo.get('n_configs')} configs, {pbo.get('n_combinations')} CSCV splits)")
    print(f"  ensemble DSR vs best-of-grid: {dsr.get('deflated_sharpe', 0):.1%}")


if __name__ == "__main__":
    main()
