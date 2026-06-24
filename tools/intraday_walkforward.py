"""Walk-forward + DSR/PBO validation for the intraday research bench (EXPERIMENTAL).

Sweeps a small intraday parameter grid, then applies the same overfitting
controls used for the positional strategy:
  * Deflated Sharpe Ratio (trials-adjusted) on the best in-sample config;
  * CSCV Probability of Backtest Overfitting across the grid;
  * a sequential walk-forward: pick the best config on each training block and
    measure its out-of-sample net Sharpe on the next block.

WARNING: free intraday history is only ~57 days, so statistical power here is
very low - this machinery checks method correctness, not truth. Treat results as
directional and re-run on a longer, paid-data series.

    python tools/intraday_walkforward.py --no-refresh
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.benchmark import (  # noqa: E402
    cscv_pbo,
    deflated_sharpe_ratio,
    per_period_sharpe,
    performance_stats,
)
from src.execution_costs import Segment  # noqa: E402
from src.intraday_backtest import backtest_intraday  # noqa: E402
from src.intraday_data import fetch_intraday  # noqa: E402
from src.intraday_signals import intraday_momentum, opening_range_breakout  # noqa: E402

LIQUID = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
          "SBIN", "ITC", "LT", "AXISBANK", "BHARTIARTL"]
RF = 0.065


def _grid():
    """Small intraday parameter grid: signal x range x (stop, target) x RVOL."""
    out = []
    for name, fn in (("orb", opening_range_breakout), ("mom", intraday_momentum)):
        ranges = [15, 30] if name == "orb" else [60]
        rvols = [0.0, 1.5] if name == "orb" else [0.0]
        for rm in ranges:
            for sl, tp in [(0.0, 0.0), (1.0, 2.0), (1.5, 3.0)]:
                for rv in rvols:
                    out.append((f"{name}_rm{rm}_sl{sl}_tp{tp}_rv{rv}", fn, rm, sl, tp, rv))
    return out


def main():
    ap = argparse.ArgumentParser(description="Intraday walk-forward + DSR/PBO (experimental)")
    ap.add_argument("--symbols", default=",".join(LIQUID))
    ap.add_argument("--interval", default="15m")
    ap.add_argument("--segment", default="intraday", choices=["intraday", "futures", "delivery"])
    ap.add_argument("--spread-bps", type=float, default=10.0)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    bars = fetch_intraday(syms, interval=args.interval, refresh=not args.no_refresh)
    if not bars:
        print("No intraday bars available. Run without --no-refresh (needs internet).")
        return
    seg = {"intraday": Segment.INTRADAY, "futures": Segment.FUTURES,
           "delivery": Segment.DELIVERY}[args.segment]

    # Run every config once on the full sample -> net daily return series.
    rets, sharpes = {}, {}
    for name, fn, rm, sl, tp, rv in _grid():
        r = backtest_intraday(bars, signal_fn=fn, range_minutes=rm, spread_bps=args.spread_bps,
                              rvol_min=rv, sl_mult=sl, tp_mult=tp, segment=seg)
        nd = r.get("net_daily")
        if nd is None or len(nd) < 10 or r.get("n_trades", 0) < 10:
            continue
        rets[name], sharpes[name] = nd, r["net_sharpe"]

    if len(rets) < 2:
        print("Not enough configs produced usable return series (need more data).")
        return

    mat = pd.DataFrame(rets).fillna(0.0).sort_index()
    best = max(sharpes, key=sharpes.get)
    print(f"segment={args.segment}  configs={len(rets)}  test_days={len(mat)}")
    print(f"best in-sample config: {best}  (net Sharpe {sharpes[best]:.2f})")

    rf_pp = RF / 252.0
    trials = [per_period_sharpe(r.values, rf_pp) for r in rets.values()]
    dsr = deflated_sharpe_ratio(mat[best], sr_trials=trials, rf_annual=RF)
    dsr_v = dsr.get("deflated_sharpe") if isinstance(dsr, dict) else dsr
    print(f"Deflated Sharpe (best, {len(rets)} trials): {(dsr_v or 0) * 100:.1f}%  "
          f"(low = edge likely a fluke)")

    try:
        pbo = cscv_pbo(mat, n_splits=max(4, args.folds * 2))
        pbo_v = pbo.get("pbo") if isinstance(pbo, dict) else pbo
        print(f"PBO (CSCV): {(pbo_v or 0) * 100:.1f}%  (>50% = in-sample winner is overfit)")
    except Exception as e:  # noqa: BLE001
        print(f"PBO: skipped ({e})")

    # Walk-forward: choose the best config on each training block, score OOS next.
    dates = mat.index
    fold_sz = max(5, len(dates) // (args.folds + 1))
    oos = []
    for k in range(1, args.folds + 1):
        tr_end, te_end = fold_sz * k, min(len(dates), fold_sz * (k + 1))
        if te_end <= tr_end:
            break
        train, test = mat.iloc[:tr_end], mat.iloc[tr_end:te_end]
        tr_sh = {c: (performance_stats(train[c], RF).get("sharpe") or 0.0) for c in mat.columns}
        pick = max(tr_sh, key=tr_sh.get)
        oos.append(test[pick])
    if oos:
        oos_r = pd.concat(oos)
        oos_sh = performance_stats(oos_r, RF).get("sharpe")
        print(f"Walk-forward OOS net Sharpe (pick-best-on-train): {oos_sh:.2f}  "
              f"over {len(oos_r)} test days")
    print()
    print("HONEST READ: ~57 days is very low power - this checks the method, not the "
          "truth. A negative OOS Sharpe with high PBO says 'no edge / overfit', which "
          "is the expected outcome until a longer, paid-data series is used.")


if __name__ == "__main__":
    main()
