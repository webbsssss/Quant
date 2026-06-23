import numpy as np
import pandas as pd
import pytest

ind = pytest.importorskip("src.indicators")
if not ind._HAS_TA:
    pytest.skip("pandas_ta not available", allow_module_level=True)


def _ohlcv(n=300, drift=0.0015, seed=1):
    idx = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.005, n)))
    close = pd.Series(close, index=idx)
    return pd.DataFrame({
        "Open": close.shift(1).fillna(close.iloc[0]),
        "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1e5, 5e5, n).astype(float),
    }, index=idx)


def test_overlays_present():
    ov = ind.compute_overlays(_ohlcv())
    for c in ("SMA20", "SMA50", "SMA200", "EMA21", "BB_lower", "BB_mid", "BB_upper"):
        assert c in ov.columns
    assert ov["SMA20"].notna().sum() > 0
    # SMA200 needs >=200 obs, so the tail is populated, the head is NaN.
    assert ov["SMA200"].iloc[-1] == ov["SMA200"].iloc[-1]  # not NaN at the end


def test_oscillators_groups():
    osc = ind.compute_oscillators(_ohlcv())
    assert "RSI14" in osc["RSI"].columns
    assert set(["MACD", "Signal", "Hist"]).issubset(osc["MACD"].columns)
    assert set(["%K", "%D"]).issubset(osc["Stochastic"].columns)
    assert set(["ADX", "+DI", "-DI"]).issubset(osc["ADX"].columns)
    rsi = osc["RSI"]["RSI14"].dropna()
    assert (rsi.between(0, 100)).all()


def test_technical_summary_uptrend_not_bearish():
    s = ind.technical_summary(_ohlcv(drift=0.0012, seed=2))
    assert s["bias"] in {"Strong Sell", "Sell", "Neutral", "Buy", "Strong Buy"}
    assert s["signals"]  # populated
    # A persistent uptrend should not read as net bearish.
    assert s["score"] >= 0


def test_candlestick_patterns_runs():
    pats = ind.candlestick_patterns(_ohlcv(), lookback=10)
    assert isinstance(pats, list)
    for p in pats:
        assert set(["date", "pattern", "signal"]).issubset(p.keys())
        assert p["signal"] in ("bullish", "bearish")
