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



def vwap(bars: pd.DataFrame) -> pd.Series:
    """Intraday VWAP, reset each trading day (cumulative typical-price x volume)."""
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3.0
    pv = tp * bars["Volume"]
    out = pd.Series(index=bars.index, dtype=float)
    for _, idxs in day.groupby(day).groups.items():
        cpv = pv.loc[idxs].cumsum()
        cv = bars["Volume"].loc[idxs].cumsum().replace(0.0, np.nan)
        out.loc[idxs] = (cpv / cv).values
    return out


def vwap_reversion(bars: pd.DataFrame, range_minutes: int = 15,
                   long_only: bool = True, k: float = 2.0) -> pd.Series:
    """VWAP mean-reversion: go long when price is k intraday-sigma below VWAP and
    hold until it reverts to VWAP (mirror short if not long_only); flat otherwise
    and at the close. Per-bar position decided at each bar's close (the backtester
    shifts by one, so no look-ahead). ``range_minutes`` is accepted only for a
    uniform signal interface and is unused.
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a timezone-aware DatetimeIndex")
    vw = vwap(bars)
    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    out = pd.Series(0.0, index=bars.index)
    for _, idxs in day.groupby(day).groups.items():
        db = bars.loc[idxs]
        v = vw.loc[idxs].to_numpy()
        close = db["Close"].to_numpy()
        sigma = (db["Close"] - vw.loc[idxs]).expanding(min_periods=3).std().to_numpy()
        pos, vals = 0, []
        for i in range(len(db)):
            s_i = sigma[i]
            if s_i == s_i and s_i > 0:           # not NaN, positive
                if pos == 0:
                    if close[i] < v[i] - k * s_i:
                        pos = 1
                    elif (not long_only) and close[i] > v[i] + k * s_i:
                        pos = -1
                elif pos == 1 and close[i] >= v[i]:
                    pos = 0
                elif pos == -1 and close[i] <= v[i]:
                    pos = 0
            vals.append(float(pos))
        sig = pd.Series(vals, index=db.index)
        sig.iloc[-1] = 0.0                       # intraday square-off
        out.loc[db.index] = sig.values
    return out


def ema_crossover(bars: pd.DataFrame, range_minutes: int = 15,
                  long_only: bool = True, fast: int = 9, slow: int = 20) -> pd.Series:
    """EMA crossover trend bias (default 9/20): long while the fast EMA is above
    the slow EMA (mirror short if not long_only), flat otherwise and at the close.
    EMAs are causal; the per-bar position is decided at each bar's close.
    ``range_minutes`` is accepted only for a uniform signal interface and unused.
    """
    if bars is None or bars.empty:
        return pd.Series(dtype=float, index=getattr(bars, "index", None))
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a timezone-aware DatetimeIndex")
    ef = bars["Close"].ewm(span=fast, adjust=False).mean()
    es = bars["Close"].ewm(span=slow, adjust=False).mean()
    s = pd.Series(0.0, index=bars.index)
    s[ef > es] = 1.0
    if not long_only:
        s[ef < es] = -1.0
    ist = bars.index.tz_convert(IST)
    day = pd.Series(ist.date, index=bars.index)
    for _, idxs in day.groupby(day).groups.items():
        s.loc[bars.loc[idxs].index[-1]] = 0.0    # intraday square-off
    return s
