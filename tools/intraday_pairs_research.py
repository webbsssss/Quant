"""Intraday statistical-arbitrage (pairs) research harness (EXPERIMENTAL).

    python tools/intraday_pairs_research.py --no-refresh
    python tools/intraday_pairs_research.py --top-n 5 --entry-z 2 --exit-z 0.5

Selects the most correlated pairs from a liquid universe, runs a market-neutral
spread z-score mean-reversion strategy, and reports NET vs GROSS so the two-leg
cost drag is explicit. Research-only, not wired to live; the free 15-minute
window is short, so treat results as indicative rather than a verdict.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.intraday_data import fetch_intraday  # noqa: E402
from src.intraday_pairs import backtest_pairs, select_pairs  # noqa: E402

LIQUID = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
          "SBIN", "ITC", "LT", "AXISBANK", "BHARTIARTL"]


def main():
    ap = argparse.ArgumentParser(description="Intraday pairs (stat-arb) research (experimental)")
    ap.add_argument("--symbols", default=",".join(LIQUID))
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--entry-z", type=float, default=2.0)
    ap.add_argument("--exit-z", type=float, default=0.5)
    ap.add_argument("--spread-bps", type=float, default=10.0)
    ap.add_argument("--no-refresh", action="store_true", help="use cached bars only (no network)")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"Fetching intraday bars: {len(syms)} symbols, interval={args.interval} "
          f"(refresh={not args.no_refresh})...")
    bars = fetch_intraday(syms, interval=args.interval, refresh=not args.no_refresh)
    if not bars:
        print("No intraday bars available. Run without --no-refresh (needs internet).")
        return

    ranked = select_pairs(bars, top_n=args.top_n)
    if not ranked:
        print("No pairs with sufficient overlap.")
        return
    print("Most correlated pairs (intraday log-return correlation):")
    for a, b, c in ranked:
        print(f"  {a:<11} / {b:<11}  corr {c:+.2f}")

    res = backtest_pairs(bars, pairs=[(a, b) for a, b, _ in ranked],
                         lookback=args.lookback, entry_z=args.entry_z,
                         exit_z=args.exit_z, spread_bps=args.spread_bps)
    if res.get("n_days") is None:
        print(res.get("note", "no result"))
        return

    w = res["window"]
    print(f"\nPairs: {res['n_pairs']}   transitions: {res['n_transitions']}   "
          f"window: {w[0]} -> {w[1]}  ({res['n_days']} days)")
    print(f"Two-leg cost: about {res['round_trip_cost_bps_per_leg']:.1f} bps per leg "
          f"round-trip (both legs trade on every spread change)")
    print()
    print(f"{'metric':18}{'GROSS':>10}{'NET':>10}")
    print(f"{'Sharpe (ann)':18}{res['gross_sharpe']:>10.2f}{res['net_sharpe']:>10.2f}")
    print(f"{'CAGR':18}{res['gross_cagr'] * 100:>9.1f}%{res['net_cagr'] * 100:>9.1f}%")
    print(f"{'Net max drawdown':18}{'':>10}{res['net_max_drawdown'] * 100:>9.1f}%")
    print()
    print("HONEST READ: market-neutral relative value is more defensible than the "
          "directional retail strategies, but pairs profitability has decayed with "
          "arbitrage and the strong results in the literature are high-frequency. "
          "Short free-data window; no walk-forward/DSR here. Research only.")


if __name__ == "__main__":
    main()
