"""Leakage-free intraday backtester for the (experimental) intraday track.

Trade-based and deliberately conservative:
  * a breakout is confirmed at a bar's CLOSE; the trade is FILLED at the NEXT
    bar's open (no look-ahead) and EXITED at the day's last close (square-off);
  * every trade pays a round-trip intraday cost (full spread + Segment.INTRADAY
    regulatory charges + brokerage on both legs);
  * per-day net P&L is equal-weighted across the universe into a daily portfolio
    return, and the GROSS (pre-cost) series is tracked alongside so the cost
    drag - which dominates intraday trading - is always visible.

This is research scaffolding to find out whether any intraday edge exists; it is
not wired to live trading and has no validated edge.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict

import pandas as pd

from .benchmark import performance_stats
from .execution_costs import Segment, regulatory_cost_one_side
from .intraday_signals import opening_range_breakout, opening_range_volume

logger = logging.getLogger(__name__)
IST = "Asia/Kolkata"


def round_trip_cost_rate(spread_bps: float = 10.0, brokerage_rate: float = 0.0003) -> float:
    """Round-trip intraday cost as a fraction of notional: full spread (half a
    spread per side) + Segment.INTRADAY regulatory charges + brokerage on both
    legs. Intraday STT is sell-side only, but spread and brokerage hit twice.
    """
    half = spread_bps / 2.0 / 1e4
    buy = half + regulatory_cost_one_side(1.0, brokerage_rate, True, Segment.INTRADAY)
    sell = half + regulatory_cost_one_side(1.0, brokerage_rate, False, Segment.INTRADAY)
    return buy + sell


def backtest_intraday(bars_by_symbol: Dict[str, pd.DataFrame],
                      signal_fn: Callable = opening_range_breakout, *,
                      range_minutes: int = 15, long_only: bool = True,
                      spread_bps: float = 10.0, brokerage_rate: float = 0.0003,
                      rf_annual: float = 0.065,
                      rvol_min: float = 0.0, rvol_lookback: int = 10) -> dict:
    """Backtest a per-bar intraday signal across symbols; return stats + equity.

    Returns a dict with net/gross Sharpe and CAGR, win rate, trade count, the
    round-trip cost in bps, the cost drag per trade, the net equity curve, and
    the trade blotter. Net daily returns equal-weight the universe (no-trade
    days are flat), so idle capital is reflected honestly.
    """
    rt_cost = round_trip_cost_rate(spread_bps, brokerage_rate)
    active_syms = [s for s, b in bars_by_symbol.items() if b is not None and not b.empty]
    n_syms = max(1, len(active_syms))
    trades = []
    daily_net: Dict = {}
    daily_gross: Dict = {}
    all_days = set()

    for sym in active_syms:
        bars = bars_by_symbol[sym]
        s = signal_fn(bars, range_minutes=range_minutes, long_only=long_only)
        rvol = None
        if rvol_min and rvol_min > 0:
            orv = opening_range_volume(bars, range_minutes=range_minutes)
            norm = orv.rolling(rvol_lookback, min_periods=max(3, rvol_lookback // 2)).median().shift(1)
            rvol = orv / norm          # today's opening volume vs the name's trailing norm
        ist = bars.index.tz_convert(IST)
        day = pd.Series(ist.date, index=bars.index)
        for d, idxs in day.groupby(day).groups.items():
            all_days.add(d)
            if rvol is not None:
                rv = rvol.get(d)
                if rv is None or not (rv >= rvol_min):
                    continue            # not "in play" today -> skip (stocks-in-play filter)
            db = bars.loc[idxs]
            sd = s.loc[idxs]
            active = sd[sd != 0]
            if active.empty:
                continue
            sig_ts = active.index[0]
            direction = float(active.iloc[0])
            loc = db.index.get_loc(sig_ts)
            if loc + 1 >= len(db):           # breakout on the last bar -> no fill
                continue
            entry = float(db["Open"].iloc[loc + 1])
            exit_ = float(db["Close"].iloc[-1])
            if entry <= 0:
                continue
            gross = direction * (exit_ / entry - 1.0)
            net = gross - rt_cost
            trades.append({"symbol": sym, "date": str(d), "direction": int(direction),
                           "entry": entry, "exit": exit_, "gross": gross, "net": net})
            daily_net[d] = daily_net.get(d, 0.0) + net / n_syms
            daily_gross[d] = daily_gross.get(d, 0.0) + gross / n_syms

    if not trades:
        return {"n_trades": 0, "n_symbols": len(active_syms),
                "note": "no breakout trades in the window", "equity": pd.Series(dtype=float)}

    days = sorted(all_days)
    idx = pd.to_datetime(days)
    net_dr = pd.Series([daily_net.get(d, 0.0) for d in days], index=idx)
    gross_dr = pd.Series([daily_gross.get(d, 0.0) for d in days], index=idx)
    equity = (1.0 + net_dr).cumprod()

    tdf = pd.DataFrame(trades)
    net_stats = performance_stats(net_dr, rf_annual)
    gross_stats = performance_stats(gross_dr, rf_annual)

    return {
        "n_trades": int(len(tdf)),
        "n_symbols": len(active_syms),
        "n_days": len(days),
        "window": (str(days[0]), str(days[-1])),
        "round_trip_cost_bps": rt_cost * 1e4,
        "rvol_min": rvol_min,
        "net_sharpe": net_stats.get("sharpe"),
        "gross_sharpe": gross_stats.get("sharpe"),
        "net_cagr": net_stats.get("cagr"),
        "gross_cagr": gross_stats.get("cagr"),
        "net_max_drawdown": net_stats.get("max_drawdown"),
        "win_rate_net": float((tdf["net"] > 0).mean()),
        "win_rate_gross": float((tdf["gross"] > 0).mean()),
        "avg_gross_trade": float(tdf["gross"].mean()),
        "avg_net_trade": float(tdf["net"].mean()),
        "cost_drag_per_trade": float((tdf["gross"] - tdf["net"]).mean()),
        "equity": equity,
        "trades": tdf,
    }
