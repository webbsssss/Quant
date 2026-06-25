"""Tests for the intraday research scaffold (data, ORB signal, backtester)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.execution_costs import Segment
from src.intraday_backtest import (
    _simulate_exit,
    backtest_intraday,
    backtest_intraday_positions,
    round_trip_cost_rate,
)
from src.intraday_data import (
    INTERVAL_MAX_DAYS,
    fetch_intraday,
    load_intraday,
    normalize_bars,
)
from src.intraday_signals import (
    atr_series,
    ema_crossover,
    intraday_momentum,
    opening_range_breakout,
    opening_range_volume,
    vwap,
    vwap_reversion,
)


def _day_bars(date, closes, or_high=101.0):
    """One day of 15m bars from 09:15 IST; bar 0 is the opening range [99, or_high]."""
    idx = pd.date_range(f"{date} 09:15", periods=len(closes), freq="15min", tz="Asia/Kolkata")
    closes = np.array(closes, dtype=float)
    df = pd.DataFrame({
        "Open": closes, "High": closes + 0.5, "Low": closes - 0.5,
        "Close": closes, "Volume": np.full(len(closes), 100000.0),
    }, index=idx)
    df.iloc[0, [df.columns.get_loc(c) for c in ("Open", "High", "Low", "Close")]] = \
        [100.0, or_high, 99.0, 100.0]
    return df


def test_orb_breakout_and_squareoff():
    # bar0 = opening range (high 101); bars 1-2 stay below; bar3 breaks out.
    bars = _day_bars("2026-06-22", [100, 100.5, 100.8, 102, 103, 104, 105, 106])
    s = opening_range_breakout(bars, range_minutes=15, long_only=True)
    assert s.iloc[0] == 0.0                         # opening range -> flat
    assert s.iloc[1] == 0.0 and s.iloc[2] == 0.0    # pre-breakout -> flat (no look-ahead)
    assert s.iloc[3] == 1.0                         # breakout confirmed
    assert s.iloc[4] == 1.0                         # holds long
    assert s.iloc[-1] == 0.0                        # intraday square-off


def test_orb_no_breakout_no_signal():
    bars = _day_bars("2026-06-22", [100, 100.2, 100.1, 99.8, 100.0, 99.5])
    s = opening_range_breakout(bars, range_minutes=15)
    assert (s == 0).all()


def test_backtest_costs_reduce_gross():
    bars = _day_bars("2026-06-22", [100, 100.5, 100.8, 102, 103, 104, 105, 106])
    res = backtest_intraday({"AAA": bars}, spread_bps=10.0, brokerage_rate=0.0003)
    assert res["n_trades"] == 1
    assert res["avg_gross_trade"] > 0                        # rising day -> positive gross
    assert res["avg_net_trade"] < res["avg_gross_trade"]     # costs reduce the gross
    assert res["round_trip_cost_bps"] > 0


def test_backtest_empty_when_no_trades():
    bars = _day_bars("2026-06-22", [100, 100.2, 100.1, 99.8, 100.0, 99.5])
    res = backtest_intraday({"AAA": bars})
    assert res["n_trades"] == 0


def test_round_trip_cost_positive():
    assert round_trip_cost_rate(10.0, 0.0003) > 0


def test_interval_clamp_table():
    assert INTERVAL_MAX_DAYS["15m"] == 59 and INTERVAL_MAX_DAYS["60m"] == 729


def test_normalize_bars_cleans_and_sorts():
    raw = pd.DataFrame({
        "Datetime": ["2026-06-22 04:00", "2026-06-22 03:45", "2026-06-22 04:15"],
        "Open": [100, 99, 101], "High": [101, 100, 102], "Low": [99, 98, 100],
        "Close": [100.5, 99.5, np.nan], "Volume": [1000, 0, 5000],
    })
    out = normalize_bars(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None
    assert out.index.is_monotonic_increasing
    assert len(out) == 1     # zero-volume and NaN-close rows dropped


def test_normalize_flattens_multiindex_columns():
    idx = pd.date_range("2026-06-22 04:00", periods=2, freq="15min", tz="UTC")
    raw = pd.DataFrame(
        [[100, 101, 99, 100.5, 1000], [101, 102, 100, 101.5, 2000]], index=idx,
        columns=pd.MultiIndex.from_tuples(
            [("Open", "X"), ("High", "X"), ("Low", "X"), ("Close", "X"), ("Volume", "X")]),
    )
    out = normalize_bars(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(out) == 2


def test_fetch_intraday_no_network_when_refresh_false(tmp_path):
    assert fetch_intraday(["AAA"], interval="15m", cache_dir=str(tmp_path), refresh=False) == {}


def test_fetch_intraday_rejects_bad_interval(tmp_path):
    with pytest.raises(ValueError):
        fetch_intraday(["AAA"], interval="3m", cache_dir=str(tmp_path))


def test_load_intraday_roundtrip(tmp_path):
    idx = pd.date_range("2026-06-22 04:00", periods=3, freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": [1, 2, 3.], "High": [1, 2, 3.], "Low": [1, 2, 3.],
                       "Close": [1, 2, 3.], "Volume": [10, 20, 30.]}, index=idx)
    df.to_csv(os.path.join(str(tmp_path), "AAA_15m.csv"))
    out = load_intraday("AAA", "15m", cache_dir=str(tmp_path))
    assert out is not None and len(out) == 3
    assert load_intraday("ZZZ", "15m", cache_dir=str(tmp_path)) is None



def test_intraday_momentum_follows_first_window():
    idx = pd.date_range("2026-06-22 09:15", periods=12, freq="15min", tz="Asia/Kolkata")
    closes = [100, 100.4, 100.7, 101.0, 101.0, 100.9, 101.1, 101.0, 101.2, 101.0, 101.1, 101.0]
    df = pd.DataFrame({"Open": closes, "High": [c + 0.3 for c in closes],
                       "Low": [c - 0.3 for c in closes], "Close": closes,
                       "Volume": [1e5] * 12}, index=idx)
    s = intraday_momentum(df, range_minutes=60, long_only=True)
    assert (s.iloc[:4] == 0).all()      # first window -> flat
    assert s.iloc[-2] == 1.0            # last window holds the (up) first-window direction
    assert s.iloc[-1] == 0.0            # square-off


def test_opening_range_volume_sums_first_window():
    bars = _day_bars("2026-06-22", [100, 100.5, 101, 102, 103])
    orv = opening_range_volume(bars, range_minutes=15)
    assert len(orv) == 1
    assert orv.iloc[0] == 100000.0      # one 15m opening-range bar of 100k volume


def test_rvol_filter_reduces_trades():
    # 12 identical breakout days -> uniform opening volume -> RVOL ~ 1.0, so a
    # 1.5 threshold filters everything; the baseline trades every day.
    frames = [_day_bars(d.strftime("%Y-%m-%d"), [100, 100.5, 100.8, 102, 103, 104, 105, 106])
              for d in pd.bdate_range("2026-06-01", periods=12)]
    bars = pd.concat(frames)
    base = backtest_intraday({"AAA": bars}, rvol_min=0.0)
    filt = backtest_intraday({"AAA": bars}, rvol_min=1.5, rvol_lookback=5)
    assert base["n_trades"] > filt["n_trades"]


def test_atr_series_positive_after_warmup():
    bars = _day_bars("2026-06-22", [100, 101, 102, 103, 104, 105, 106, 107])
    a = atr_series(bars, window=3)
    assert a.dropna().gt(0).all()


def test_simulate_exit_target_stop_and_eod():
    # Long, ATR=2: target = entry + 1*ATR = 102, hit on bar1 (High 102).
    db = pd.DataFrame({"High": [100, 102, 105], "Low": [99, 100, 103], "Close": [100, 101, 104]})
    assert _simulate_exit(db, 0, 100.0, 1.0, atr=2.0, sl_mult=2.0, tp_mult=1.0) == 102.0
    # Long, stop = entry - 1*ATR = 98, hit on bar1 (Low 96); target far -> stop wins.
    db2 = pd.DataFrame({"High": [100, 99, 98], "Low": [99, 96, 95], "Close": [100, 97, 96]})
    assert _simulate_exit(db2, 0, 100.0, 1.0, atr=2.0, sl_mult=1.0, tp_mult=5.0) == 98.0
    # No ATR -> exit at the last close.
    assert _simulate_exit(db, 0, 100.0, 1.0, atr=0.0, sl_mult=1.0, tp_mult=1.0) == 104.0


def test_futures_cost_below_intraday():
    fut = round_trip_cost_rate(2.0, 0.0003, Segment.FUTURES)
    intr = round_trip_cost_rate(2.0, 0.0003, Segment.INTRADAY)
    assert 0 < fut < intr      # futures STT (sell-side) is lower than intraday STT


def test_vwap_constant_price_equals_price():
    idx = pd.date_range("2026-06-22 09:15", periods=6, freq="15min", tz="Asia/Kolkata")
    df = pd.DataFrame({"Open": [100.] * 6, "High": [100.] * 6, "Low": [100.] * 6,
                       "Close": [100.] * 6, "Volume": [1e5] * 6}, index=idx)
    v = vwap(df)
    assert (abs(v - 100.0) < 1e-9).all()


def test_vwap_reversion_range_and_eod_flat():
    bars = _day_bars("2026-06-22", [100, 98, 96, 97, 99, 100, 100, 100])  # dip then revert
    s = vwap_reversion(bars, k=1.0, long_only=True)
    assert set(pd.unique(s)) <= {0.0, 1.0}      # long-only -> {0, 1}
    assert s.iloc[-1] == 0.0                     # intraday square-off


def test_ema_crossover_long_on_uptrend():
    closes = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    idx = pd.date_range("2026-06-22 09:15", periods=len(closes), freq="15min", tz="Asia/Kolkata")
    df = pd.DataFrame({"Open": closes, "High": [c + 0.2 for c in closes],
                       "Low": [c - 0.2 for c in closes], "Close": closes,
                       "Volume": [1e5] * len(closes)}, index=idx)
    s = ema_crossover(df, fast=3, slow=6, long_only=True)
    assert (s == 1.0).any()       # uptrend -> long bias appears
    assert s.iloc[-1] == 0.0      # intraday square-off


def test_position_backtester_cost_drag():
    closes = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    idx = pd.date_range("2026-06-22 09:15", periods=len(closes), freq="15min", tz="Asia/Kolkata")
    df = pd.DataFrame({"Open": closes, "High": [c + 0.2 for c in closes],
                       "Low": [c - 0.2 for c in closes], "Close": closes,
                       "Volume": [1e5] * len(closes)}, index=idx)
    res = backtest_intraday_positions({"AAA": df}, ema_crossover, fast=3, slow=6)
    assert res["round_trip_cost_bps"] > 0
    assert res["n_transitions"] >= 1
    assert res["gross_cagr"] >= res["net_cagr"]   # costs never help
