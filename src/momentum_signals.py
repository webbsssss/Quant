"""
Momentum and trend-following signal generators.

Simpler, more robust alternatives to ML prediction for Indian equities.
Each signal returns a DataFrame indexed by date with a 'signal' column:
    1 = long, -1 = short, 0 = flat
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def sma_crossover(df: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """
    SMA trend state: long when fast > slow, short when fast < slow.
    """
    signals = pd.DataFrame(index=df.index)
    signals["signal"] = 0

    sma_fast = df["Close"].rolling(fast).mean()
    sma_slow = df["Close"].rolling(slow).mean()

    signals.loc[sma_fast > sma_slow, "signal"] = 1
    signals.loc[sma_fast < sma_slow, "signal"] = -1
    return signals


def adx_trend(df: pd.DataFrame, period: int = 14, threshold: float = 25.0) -> pd.DataFrame:
    """
    ADX trend-strength filter.
    Long when ADX > threshold and +DI > -DI (strong uptrend).
    Short when ADX > threshold and -DI > +DI (strong downtrend).
    """
    signals = pd.DataFrame(index=df.index)
    signals["signal"] = 0

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    # True Range
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # +DM / -DM
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    # Smooth DM and TR
    tr_smooth = tr.ewm(alpha=1 / period, min_periods=period).mean()
    plus_dm_smooth = plus_dm.ewm(alpha=1 / period, min_periods=period).mean()
    minus_dm_smooth = minus_dm.ewm(alpha=1 / period, min_periods=period).mean()

    plus_di = 100 * plus_dm_smooth / tr_smooth
    minus_di = 100 * minus_dm_smooth / tr_smooth
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.ewm(alpha=1 / period, min_periods=period).mean()

    long = (adx > threshold) & (plus_di > minus_di)
    short = (adx > threshold) & (minus_di > plus_di)

    signals.loc[long, "signal"] = 1
    signals.loc[short, "signal"] = -1
    return signals


def bollinger_mean_reversion(df: pd.DataFrame, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """
    Bollinger Bands mean reversion state.
    Long when price below lower band, short when above upper band.
    """
    signals = pd.DataFrame(index=df.index)
    signals["signal"] = 0

    sma = df["Close"].rolling(period).mean()
    std = df["Close"].rolling(period).std()
    upper = sma + std_dev * std
    lower = sma - std_dev * std

    signals.loc[df["Close"] < lower, "signal"] = 1
    signals.loc[df["Close"] > upper, "signal"] = -1
    return signals


def atr_breakout(df: pd.DataFrame, period: int = 14, multiplier: float = 1.5) -> pd.DataFrame:
    """
    ATR volatility breakout state.
    Long when close above previous close + multiplier * ATR.
    Short when close below previous close - multiplier * ATR.
    """
    signals = pd.DataFrame(index=df.index)
    signals["signal"] = 0

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    upper = close.shift(1) + multiplier * atr
    lower = close.shift(1) - multiplier * atr

    signals.loc[close > upper, "signal"] = 1
    signals.loc[close < lower, "signal"] = -1
    return signals


def combined_momentum(df: pd.DataFrame, weights: dict | None = None,
                       sma_fast: int = 30, sma_slow: int = 100,
                       adx_threshold: float = 25.0,
                       require_both: bool = False) -> pd.DataFrame:
    """
    Ensemble of momentum signals with configurable parameters.

    Default (tuned on 2023-2026 Indian equity data):
        sma_fast=30, sma_slow=100, adx_threshold=25, require_both=False
    RELIANCE-only with 50% max weight: +14.92% return, -3.91% max drawdown.

    Parameters:
        weights: dict of signal weights (sma, adx, bollinger, atr)
        sma_fast: fast SMA period
        sma_slow: slow SMA period
        adx_threshold: ADX threshold for trend strength
        require_both: if True, both SMA and ADX must agree (score >= 2.0)
    """
    if weights is None:
        weights = {"sma": 1.0, "adx": 1.0, "bollinger": 0.0, "atr": 0.0}

    sma_sig = sma_crossover(df, fast=sma_fast, slow=sma_slow)["signal"]
    adx_sig = adx_trend(df, threshold=adx_threshold)["signal"]
    bb_sig = bollinger_mean_reversion(df)["signal"]
    atr_sig = atr_breakout(df)["signal"]

    idx = df.index
    score = (
        weights["sma"] * sma_sig.reindex(idx, fill_value=0)
        + weights["adx"] * adx_sig.reindex(idx, fill_value=0)
        + weights["bollinger"] * bb_sig.reindex(idx, fill_value=0)
        + weights["atr"] * atr_sig.reindex(idx, fill_value=0)
    )

    thresh = 2.0 if require_both else 1.0
    signals = pd.DataFrame(index=idx)
    signals["signal"] = 0
    signals.loc[score >= thresh, "signal"] = 1
    signals.loc[score <= -thresh, "signal"] = -1
    return signals
