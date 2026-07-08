"""Low-capital concentration sweep for the cross-sectional strategy.

Compares the validated top-quantile strategy against top-N (``max_holdings``)
concentrations on the SAME cached data, reporting net-of-cost performance, the
Deflated Sharpe (so concentration's effect on the overfitting-adjusted edge is
visible), and the affordability of each at a given small capital (how many of
the selected names a small account can actually hold in whole shares, using the
budget-aware allocator and the last cached close as the price).

    python tools/low_capital_sweep.py --capital 10000 --universe midsmall

Research-only: it does not modify the strategy or write into data/results/.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.allocation import allocate_shares  # noqa: E402
from src.benchmark import (  # noqa: E402
    deflated_sharpe_ratio,
    equity_to_returns,
    per_period_sharpe,
)
from src.cross_sectional import (  # noqa: E402
    build_close_panel,
    build_target_weights,
    rebalance_dates,
)
from tools.ab_experiment import RF, base_config, evaluate, load_universe  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Low-capital concentration sweep")
    ap.add_argument("--universe", default="midsmall", choices=["midsmall", "extended"])
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-06-01")
    ap.add_argument("--capital", type=float, default=10000.0)
    ap.add_argument("--n", default="5,8,10,15")
    args = ap.parse_args()

    price_dict, market_close, sector_map, cost_model = load_universe(args.universe)
    print(f"universe={args.universe}  symbols={len(price_dict)}  "
          f"window={args.start}..{args.end}  capital=Rs {args.capital:,.0f}")
    base = base_config(args.universe)
    ns = [int(x) for x in args.n.split(",")]

    configs = {"full (top-quantile)": base}
    for n in ns:
        configs[f"top{n}"] = replace(base, max_holdings=n,
                                     max_weight=max(base.max_weight, 1.0 / n + 1e-9))

    stats, equities = {}, {}
    for name, cfg in configs.items():
        st, eq = evaluate(cfg, price_dict, market_close, sector_map, cost_model,
                          args.start, args.end)
        stats[name], equities[name] = st, eq

    # Deflated Sharpe with the trial set = every config tried in this sweep.
    rf_pp = RF / 252.0
    trials = [per_period_sharpe(equity_to_returns(eq).values, rf_pp)
              for eq in equities.values()]
    for name, eq in equities.items():
        d = deflated_sharpe_ratio(equity_to_returns(eq), sr_trials=trials, rf_annual=RF)
        stats[name]["dsr"] = d.get("deflated_sharpe") if isinstance(d, dict) else d

    # Affordability at the target capital: latest target weights, last close.
    close = build_close_panel(price_dict)
    mkt = (market_close.reindex(close.index).ffill().pct_change()
           if market_close is not None else close.pct_change().mean(axis=1))
    eval_close = close.loc[args.start:args.end]
    rebals = [pd.Timestamp(d) for d in rebalance_dates(eval_close.index, base.rebalance)]

    print(
        "\n{:<20} {:>8} {:>7} {:>8} {:>8} {:>6} {:>6} | held/sel  deployed   idle  tradable".format(
            "config", "CAGR", "Sharpe", "Sortino", "MaxDD", "holds", "DSR"))
    for name, cfg in configs.items():
        st = stats[name]
        tw = build_target_weights(
            close, rebals, cfg,
            market_rets=(mkt if cfg.use_residual_momentum else None),
            sector_map=sector_map)
        last = tw.iloc[-1]
        last = last[last > 0]
        prices = {s: float(close[s].dropna().iloc[-1]) for s in last.index
                  if not close[s].dropna().empty}
        q = allocate_shares(last.to_dict(), prices, args.capital)
        held = {s: n for s, n in q.items() if n > 0}
        spent = sum(n * prices[s] for s, n in q.items())
        tradable = sum(1 for s, n in held.items() if n * prices[s] >= 1000)
        print("{:<20} {:7.1f}% {:7.2f} {:8.2f} {:7.1f}% {:6.0f} {:5.0f}% |  {:2d}/{:<2d}  Rs{:7d}  Rs{:5d}   {:d}".format(
            name, st["cagr"] * 100, st["sharpe"], st["sortino"],
            st["max_drawdown"] * 100, st["avg_holdings"], (st.get("dsr") or 0) * 100,
            len(held), len(last), round(spent), round(args.capital - spent), tradable))


if __name__ == "__main__":
    main()
