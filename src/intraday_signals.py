"""Baseline intraday signals for the (experimental) intraday research track.

The first baseline is an opening-range breakout (ORB): per trading day, take the
high/low of the first ``range_minutes`` of trading as the opening range, go long
once price closes above the range high (optionally short below the low), and
square off at the close. ORB is the canonical day-trading baseline - simple,
parameter-light, and easy to reason about - which makes it a good honest
starting point before anything more elaborate.

The signal is decided at each bar's CLOSE and is meant to be held over the NEXT
bar; the backtester shifts by one and fills at the next bar's open, so there is
no look-ahead. The last bar of each day is forced flat (intraday square-off).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"


def opening_range_breakout(bars: pd.DataFrame, range_minutes: int = 15,
                           long_only: bool = True) -> pd.Series:
    """Per-bar ORB signal in {-1, 0, +1}, decided at each bar's close.

    Flat during the opening range; +1 once a bar closes above the opening-range
    high; -1 once a bar closes below the low (only if not long_only); and forced
    flat on the last bar of each day. Leakage-free: the value at bar t uses only
    information available at the close of bar t.
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a timezone-aware DatetimeIndex")

    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    out = pd.Series(0.0, index=bars.index)

    for _, idxs in day.groupby(day).groups.items():
        db = bars.loc[idxs]
        if len(db) < 3:
            continue                      # too few bars to form a range + trade
        di = db.index.tz_convert(IST)
        or_end = di[0] + pd.Timedelta(minutes=range_minutes)
        in_or = np.asarray(di < or_end)
        if in_or.all() or not in_or.any():
            continue                      # range spans the whole/none of the day
        or_high = float(db["High"].to_numpy()[in_or].max())
        or_low = float(db["Low"].to_numpy()[in_or].min())

        pos = 0
        vals = []
        closes = db["Close"].to_numpy()
        for i, after_or in enumerate(~in_or):
            if after_or and pos == 0:
                if closes[i] > or_high:
                    pos = 1
                elif (not long_only) and closes[i] < or_low:
                    pos = -1
            vals.append(float(pos))
        sig = pd.Series(vals, index=db.index)
        sig.iloc[-1] = 0.0                # intraday square-off on the last bar
        out.loc[db.index] = sig.values
    return out



def opening_range_volume(bars: pd.DataFrame, range_minutes: int = 15) -> pd.Series:
    """Total traded volume in each day's opening range, indexed by trading date.

    Used to build a relative-volume ("stocks in play") filter: comparing today's
    opening-range volume to a name's own trailing norm flags the days when it is
    unusually active - the regime where opening-range breakouts have the most
    documented edge (Zarattini, Barbon and Aziz, 2024).
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float)
    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    vols = {}
    for d, idxs in day.groupby(day).groups.items():
        db = bars.loc[idxs]
        di = db.index.tz_convert(IST)
        in_or = np.asarray(di < di[0] + pd.Timedelta(minutes=range_minutes))
        if in_or.any():
            vols[d] = float(db["Volume"].to_numpy()[in_or].sum())
    return pd.Series(vols).sort_index()


def intraday_momentum(bars: pd.DataFrame, range_minutes: int = 60,
                      long_only: bool = True) -> pd.Series:
    """Intraday time-series momentum (Gao, Han, Li and Zhou, 2018).

    Holds the sign of the day's FIRST ``range_minutes`` return during the LAST
    ``range_minutes`` of the session, and is flat otherwise. The first-window
    return is fully known before the last window begins (the windows must not
    overlap), and the backtester fills at the next bar's open, so the signal is
    leakage-free. The last bar is forced flat (intraday square-off).
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a timezone-aware DatetimeIndex")

    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    out = pd.Series(0.0, index=bars.index)

    for _, idxs in day.groupby(day).groups.items():
        db = bars.loc[idxs]
        if len(db) < 4:
            continue
        di = db.index.tz_convert(IST)
        first_end = di[0] + pd.Timedelta(minutes=range_minutes)
        last_start = di[-1] - pd.Timedelta(minutes=range_minutes)
        if first_end > last_start:
            continue                      # windows would overlap -> skip (no leakage)
        first_mask = np.asarray(di < first_end)
        last_mask = np.asarray(di >= last_start)
        if not first_mask.any() or not last_mask.any():
            continue
        opens = db["Open"].to_numpy()
        closes = db["Close"].to_numpy()
        first_open = opens[first_mask][0]
        first_close = closes[first_mask][-1]
        if first_open <= 0:
            continue
        direction = 1.0 if first_close > first_open else (-1.0 if first_close < first_open else 0.0)
        if long_only and direction < 0:
            direction = 0.0
        sig = pd.Series(0.0, index=db.index)
        sig[last_mask] = direction
        sig.iloc[-1] = 0.0                # intraday square-off
        out.loc[db.index] = sig.values
    return out



def atr_series(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range over `window` bars (simple-mean variant), in price units.

    True range uses the prior bar's close; the value at bar t uses only bars up
    to t (causal), so it can size a stop/target at entry without look-ahead.
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    high = bars["High"].astype(float)
    low = bars["Low"].astype(float)
    prev_close = bars["Close"].astype(float).shift(1)
    tr = pd.concat([(high - low).abs(),
                    (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=max(2, window // 2)).mean()
