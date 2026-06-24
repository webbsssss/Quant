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
