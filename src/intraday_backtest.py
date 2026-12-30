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
from collections.abc import Callable

import pandas as pd

from .benchmark import performance_stats
from .execution_costs import Segment, regulatory_cost_one_side
from .intraday_signals import atr_series, opening_range_breakout, opening_range_volume

logger = logging.getLogger(__name__)
IST = "Asia/Kolkata"


def round_trip_cost_rate(spread_bps: float = 10.0, brokerage_rate: float = 0.0003,
                         segment: Segment = Segment.INTRADAY) -> float:
    """Round-trip cost as a fraction of notional: full spread (half a spread per
    side) + segment regulatory charges + brokerage on both legs. Defaults to the
    intraday segment; pass Segment.FUTURES for the lower-cost index-futures case.
    """
    half = spread_bps / 2.0 / 1e4
    buy = half + regulatory_cost_one_side(1.0, brokerage_rate, True, segment)
    sell = half + regulatory_cost_one_side(1.0, brokerage_rate, False, segment)
    return buy + sell


def _simulate_exit(db, start_loc, entry, direction, atr, sl_mult, tp_mult):
    """Walk bars from start_loc to the day's end, exiting at an ATR stop or
    target if touched (stop checked first - pessimistic), else at the last close.
    """
    last_close = float(db["Close"].iloc[-1])
    if atr <= 0 or (sl_mult <= 0 and tp_mult <= 0):
        return last_close
    stop = entry - direction * sl_mult * atr if sl_mult > 0 else None
    target = entry + direction * tp_mult * atr if tp_mult > 0 else None
    highs = db["High"].to_numpy()
    lows = db["Low"].to_numpy()
    for j in range(start_loc, len(db)):
        hi, lo = float(highs[j]), float(lows[j])
        if direction > 0:
            if stop is not None and lo <= stop:
                return stop
            if target is not None and hi >= target:
                return target
        else:
            if stop is not None and hi >= stop:
                return stop
            if target is not None and lo <= target:
                return target
    return last_close


def backtest_intraday(bars_by_symbol: dict[str, pd.DataFrame],
                      signal_fn: Callable = opening_range_breakout, *,
                      range_minutes: int = 15, long_only: bool = True,
                      spread_bps: float = 10.0, brokerage_rate: float = 0.0003,
                      rf_annual: float = 0.065,
                      rvol_min: float = 0.0, rvol_lookback: int = 10,
                      sl_mult: float = 0.0, tp_mult: float = 0.0, atr_window: int = 14,
                      segment: Segment = Segment.INTRADAY) -> dict:
    """Backtest a per-bar intraday signal across symbols; return stats + equity.

    Returns a dict with net/gross Sharpe and CAGR, win rate, trade count, the
    round-trip cost in bps, the cost drag per trade, the net equity curve, and
    the trade blotter. Net daily returns equal-weight the universe (no-trade
    days are flat), so idle capital is reflected honestly.
    """
    rt_cost = round_trip_cost_rate(spread_bps, brokerage_rate, segment)
    active_syms = [s for s, b in bars_by_symbol.items() if b is not None and not b.empty]
    n_syms = max(1, len(active_syms))
    trades = []
    daily_net: dict = {}
    daily_gross: dict = {}
    all_days = set()

    for sym in active_syms:
        bars = bars_by_symbol[sym]
        s = signal_fn(bars, range_minutes=range_minutes, long_only=long_only)
        rvol = None
        if rvol_min and rvol_min > 0:
            orv = opening_range_volume(bars, range_minutes=range_minutes)
            norm = orv.rolling(rvol_lookback, min_periods=max(3, rvol_lookback // 2)).median().shift(1)
            rvol = orv / norm          # today's opening volume vs the name's trailing norm
        atr_full = atr_series(bars, atr_window) if (sl_mult > 0 or tp_mult > 0) else None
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
            if entry <= 0:
                continue
            if atr_full is not None:
                atr_day = atr_full.reindex(db.index)
                atr_e = float(atr_day.iloc[loc]) if pd.notna(atr_day.iloc[loc]) else 0.0
                exit_ = _simulate_exit(db, loc + 1, entry, direction, atr_e, sl_mult, tp_mult)
            else:
                exit_ = float(db["Close"].iloc[-1])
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
        "sl_mult": sl_mult,
        "tp_mult": tp_mult,
        "segment": segment.value,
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
        "net_daily": net_dr,
        "trades": tdf,
    }



def backtest_intraday_positions(bars_by_symbol: dict[str, pd.DataFrame],
                                signal_fn: Callable, *, spread_bps: float = 10.0,
                                brokerage_rate: float = 0.0003,
                                segment: Segment = Segment.INTRADAY,
                                rf_annual: float = 0.065, **signal_kwargs) -> dict:
    """Continuous-position intraday backtest for signals that change within the
    day (EMA crossover, VWAP reversion).

    The position decided at each bar's close is held over the NEXT bar (shifted,
    so no look-ahead); only within-day bar returns count (overnight gaps are
    excluded); a one-side cost is charged on every change in position size.
    Per-symbol daily net returns are equal-weighted into the portfolio, with the
    GROSS series tracked so the cost drag stays visible.
    """
    one_side = round_trip_cost_rate(spread_bps, brokerage_rate, segment) / 2.0
    active = [s for s, b in bars_by_symbol.items() if b is not None and not b.empty]
    n = max(1, len(active))
    net_by_day: dict = {}
    gross_by_day: dict = {}
    all_days = set()
    n_trans = 0

    for sym in active:
        bars = bars_by_symbol[sym]
        s = signal_fn(bars, **signal_kwargs).reindex(bars.index).fillna(0.0)
        pos = s.shift(1).fillna(0.0)
        dser = pd.Series(bars.index.tz_convert(IST).date, index=bars.index)
        ret = bars["Close"].pct_change().fillna(0.0)
        ret[dser.ne(dser.shift(1)).values] = 0.0          # exclude overnight gaps
        dpos = pos.diff().abs().fillna(pos.abs())
        gross = pos * ret
        net = gross - dpos * one_side
        n_trans += int((dpos > 0).sum())
        for d, idxs in dser.groupby(dser).groups.items():
            all_days.add(d)
            gross_by_day[d] = gross_by_day.get(d, 0.0) + float((1.0 + gross.loc[idxs]).prod() - 1.0) / n
            net_by_day[d] = net_by_day.get(d, 0.0) + float((1.0 + net.loc[idxs]).prod() - 1.0) / n

    if not all_days:
        return {"n_transitions": 0, "n_symbols": len(active),
                "note": "no data", "equity": pd.Series(dtype=float)}
    days = sorted(all_days)
    idx = pd.to_datetime(days)
    net_dr = pd.Series([net_by_day.get(d, 0.0) for d in days], index=idx)
    gross_dr = pd.Series([gross_by_day.get(d, 0.0) for d in days], index=idx)
    ns = performance_stats(net_dr, rf_annual)
    gs = performance_stats(gross_dr, rf_annual)
    return {
        "n_transitions": n_trans,
        "n_symbols": len(active),
        "n_days": len(days),
        "window": (str(days[0]), str(days[-1])),
        "round_trip_cost_bps": one_side * 2.0 * 1e4,
        "net_sharpe": ns.get("sharpe"),
        "gross_sharpe": gs.get("sharpe"),
        "net_cagr": ns.get("cagr"),
        "gross_cagr": gs.get("cagr"),
        "net_max_drawdown": ns.get("max_drawdown"),
        "equity": (1.0 + net_dr).cumprod(),
        "net_daily": net_dr,
    }
