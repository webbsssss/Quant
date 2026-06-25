"""Intraday research harness (EXPERIMENTAL - validate-first).

Fetches (or loads cached) intraday bars for a few liquid names and runs the
opening-range-breakout baseline through the leakage-free intraday backtester,
reporting NET vs GROSS so the cost drag is explicit.

    python tools/intraday_research.py --interval 15m --range-minutes 15
    python tools/intraday_research.py --interval 60m --no-refresh

This is a research probe to find out whether any intraday edge exists. It is NOT
wired to live trading, the free-data window is short, and intraday costs are
punishing - treat any positive result with deep skepticism until it survives a
longer, paid-data, walk-forward study with DSR/PBO controls.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.execution_costs import Segment  # noqa: E402
from src.intraday_backtest import backtest_intraday, backtest_intraday_positions  # noqa: E402
from src.intraday_data import fetch_intraday  # noqa: E402
from src.intraday_signals import (  # noqa: E402
    ema_crossover,
    intraday_momentum,
    opening_range_breakout,
    vwap_reversion,
)

LIQUID = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
          "SBIN", "ITC", "LT", "AXISBANK", "BHARTIARTL"]


def main():
    ap = argparse.ArgumentParser(description="Intraday ORB research harness (experimental)")
    ap.add_argument("--symbols", default=",".join(LIQUID))
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--range-minutes", type=int, default=15)
    ap.add_argument("--lookback-days", type=int, default=None)
    ap.add_argument("--spread-bps", type=float, default=10.0)
    ap.add_argument("--signal", default="orb", choices=["orb", "momentum", "vwap", "ema"])
    ap.add_argument("--rvol-min", type=float, default=0.0,
                    help="trade only names whose opening relative volume >= this "
                         "(stocks-in-play filter; 0 = off)")
    ap.add_argument("--sl-mult", type=float, default=0.0, help="ATR stop multiple (0 = EOD exit)")
    ap.add_argument("--tp-mult", type=float, default=0.0, help="ATR target multiple (0 = none)")
    ap.add_argument("--atr-window", type=int, default=14)
    ap.add_argument("--segment", default="intraday",
                    choices=["intraday", "futures", "delivery"],
                    help="cost segment (futures = lower charges, index-futures-like)")
    ap.add_argument("--allow-short", action="store_true")
    ap.add_argument("--no-refresh", action="store_true", help="use cached bars only (no network)")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"Fetching intraday bars: {len(syms)} symbols, interval={args.interval} "
          f"(refresh={not args.no_refresh})...")
    bars = fetch_intraday(syms, interval=args.interval, lookback_days=args.lookback_days,
                          refresh=not args.no_refresh)
    if not bars:
        print("No intraday bars available. Run without --no-refresh (needs internet), "
              "or try a longer-history interval like 60m.")
        return

    seg = {"intraday": Segment.INTRADAY, "futures": Segment.FUTURES,
           "delivery": Segment.DELIVERY}[args.segment]
    sig_map = {"orb": opening_range_breakout, "momentum": intraday_momentum,
               "vwap": vwap_reversion, "ema": ema_crossover}
    signal_fn = sig_map[args.signal]
    pos_mode = args.signal in ("vwap", "ema")        # signals that flip intraday

    if pos_mode:
        res = backtest_intraday_positions(bars, signal_fn, spread_bps=args.spread_bps,
                                          segment=seg, long_only=not args.allow_short)
    else:
        res = backtest_intraday(bars, signal_fn=signal_fn, range_minutes=args.range_minutes,
                                long_only=not args.allow_short, spread_bps=args.spread_bps,
                                rvol_min=args.rvol_min, sl_mult=args.sl_mult, tp_mult=args.tp_mult,
                                atr_window=args.atr_window, segment=seg)

    count = res.get("n_trades", res.get("n_transitions", 0))
    print(f"signal={args.signal}  segment={args.segment}  "
          f"{'transitions' if pos_mode else 'trades'}={count}")
    if count == 0:
        print("No trades/signals in the window.")
        return

    w = res["window"]
    print(f"Window: {w[0]} -> {w[1]}  ({res['n_days']} trading days)")
    print(f"Round-trip cost: {res['round_trip_cost_bps']:.1f} bps   "
          f"(spread {args.spread_bps:.0f} bps + {args.segment} charges)")
    print()
    print(f"{'metric':18}{'GROSS':>10}{'NET':>10}")
    print(f"{'Sharpe (ann)':18}{res['gross_sharpe']:>10.2f}{res['net_sharpe']:>10.2f}")
    print(f"{'CAGR':18}{res['gross_cagr'] * 100:>9.1f}%{res['net_cagr'] * 100:>9.1f}%")
    if "win_rate_gross" in res:
        print(f"{'Win rate':18}{res['win_rate_gross'] * 100:>9.1f}%{res['win_rate_net'] * 100:>9.1f}%")
        print(f"{'Avg trade (bps)':18}{res['avg_gross_trade'] * 1e4:>10.1f}"
              f"{res['avg_net_trade'] * 1e4:>10.1f}")
    print(f"{'Net max drawdown':18}{'':>10}{res['net_max_drawdown'] * 100:>9.1f}%")
    print()
    print("HONEST READ: research only. Short free-data window, no walk-forward, no "
          "DSR/PBO yet. Intraday costs dominate - a positive NET Sharpe here is "
          "necessary but FAR from sufficient to risk real money.")


if __name__ == "__main__":
    main()
