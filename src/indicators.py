"""
Technical-indicator engine for the terminal.

Wraps pandas_ta (130+ indicators) into a small, terminal-friendly API:

  * compute_overlays()    -> price-overlay studies (SMA/EMA/Bollinger/VWAP/Supertrend)
  * compute_oscillators() -> sub-panel studies (RSI/MACD/Stochastic/ADX/CCI/MFI/OBV/ATR)
  * candlestick_patterns() -> recent detected candlestick patterns
  * technical_summary()   -> TradingView-style bull/bear vote across many indicators

Indicators are for charting and discretionary analysis in the terminal; the
systematic strategy deliberately uses only the small, validated factor set
(over-loading a backtest with 130 indicators invites overfitting).
"""

from __future__ import annotations

import logging
from typing import Dict, List

import pandas as pd

try:
    import pandas_ta as ta
    _HAS_TA = True
except Exception:  # pragma: no cover
    _HAS_TA = False

logger = logging.getLogger(__name__)


def _col(df: pd.DataFrame, prefix: str):
    """First column of a pandas_ta result whose name starts with `prefix`."""
    if df is None:
        return None
    for c in df.columns:
        if c.startswith(prefix):
            return df[c]
    return None


def compute_overlays(df: pd.DataFrame) -> pd.DataFrame:
    """Price-overlay studies aligned to the OHLCV index."""
    out = pd.DataFrame(index=df.index)
    if not _HAS_TA:
        return out
    close, high, low, vol = df["Close"], df["High"], df["Low"], df.get("Volume")
    out["SMA20"] = ta.sma(close, length=20)
    out["SMA50"] = ta.sma(close, length=50)
    out["SMA200"] = ta.sma(close, length=200)
    out["EMA21"] = ta.ema(close, length=21)
    bb = ta.bbands(close, length=20, std=2.0)
    if bb is not None:
        out["BB_lower"] = _col(bb, "BBL")
        out["BB_mid"] = _col(bb, "BBM")
        out["BB_upper"] = _col(bb, "BBU")
    try:
        st = ta.supertrend(high, low, close, length=10, multiplier=3.0)
        out["Supertrend"] = _col(st, "SUPERT_")
    except Exception:
        pass
    if vol is not None and isinstance(df.index, pd.DatetimeIndex):
        try:
            out["VWAP"] = ta.vwap(high, low, close, vol)
        except Exception:
            pass
    return out


def compute_oscillators(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Sub-panel oscillator studies, grouped for plotting."""
    out: Dict[str, pd.DataFrame] = {}
    if not _HAS_TA:
        return out
    close, high, low, vol = df["Close"], df["High"], df["Low"], df.get("Volume")

    out["RSI"] = pd.DataFrame({"RSI14": ta.rsi(close, length=14)}, index=df.index)

    macd = ta.macd(close, fast=12, slow=26, signal=9)
    if macd is not None:
        out["MACD"] = pd.DataFrame({
            "MACD": _col(macd, "MACD_"), "Signal": _col(macd, "MACDs"),
            "Hist": _col(macd, "MACDh")}, index=df.index)

    st = ta.stoch(high, low, close, k=14, d=3)
    if st is not None:
        out["Stochastic"] = pd.DataFrame({
            "%K": _col(st, "STOCHk"), "%D": _col(st, "STOCHd")}, index=df.index)

    adx = ta.adx(high, low, close, length=14)
    if adx is not None:
        out["ADX"] = pd.DataFrame({
            "ADX": _col(adx, "ADX"), "+DI": _col(adx, "DMP"), "-DI": _col(adx, "DMN")},
            index=df.index)

    extra = {"CCI20": ta.cci(high, low, close, length=20),
             "ATR14": ta.atr(high, low, close, length=14)}
    if vol is not None:
        extra["OBV"] = ta.obv(close, vol)
        try:
            extra["MFI14"] = ta.mfi(high, low, close, vol, length=14)
        except Exception:
            pass
    out["Other"] = pd.DataFrame(extra, index=df.index)
    return out


def candlestick_patterns(df: pd.DataFrame, lookback: int = 5) -> List[dict]:
    """Detected candlestick patterns over the last `lookback` bars (via TA-Lib)."""
    if not _HAS_TA:
        return []
    try:
        pats = df.ta.cdl_pattern(name="all")
    except Exception:
        return []
    if pats is None or pats.empty:
        return []
    recent = pats.tail(lookback)
    found = []
    for col in recent.columns:
        nz = recent[col][recent[col] != 0]
        for dt, val in nz.items():
            found.append({"date": str(pd.Timestamp(dt).date()),
                          "pattern": col.replace("CDL_", "").title(),
                          "signal": "bullish" if val > 0 else "bearish"})
    return found


def technical_summary(df: pd.DataFrame) -> dict:
    """Aggregate bull/bear bias from multiple indicators (TradingView-style).

    Returns the per-signal votes, counts, and an overall label in
    {Strong Sell, Sell, Neutral, Buy, Strong Buy}.
    """
    if not _HAS_TA or len(df) < 50:
        return {"bias": "Neutral", "score": 0, "buy": 0, "sell": 0, "signals": {}}

    ov = compute_overlays(df)
    osc = compute_oscillators(df)
    close = float(df["Close"].iloc[-1])
    sig: Dict[str, str] = {}

    def vote(name, cond_bull, cond_bear):
        sig[name] = "bull" if cond_bull else ("bear" if cond_bear else "neutral")

    def last(s):
        s = s.dropna() if s is not None else None
        return float(s.iloc[-1]) if s is not None and not s.empty else None

    sma20, sma50, sma200 = last(ov.get("SMA20")), last(ov.get("SMA50")), last(ov.get("SMA200"))
    if sma20 is not None:
        vote("Price vs SMA20", close > sma20, close < sma20)
    if sma50 is not None and sma200 is not None:
        vote("SMA50 vs SMA200 (golden/death)", sma50 > sma200, sma50 < sma200)
    if sma200 is not None:
        vote("Price vs SMA200 (trend)", close > sma200, close < sma200)

    rsi = last(osc.get("RSI", pd.DataFrame()).get("RSI14"))
    if rsi is not None:
        # TradingView-style: >70 overbought (bear), <30 oversold (bull),
        # 50-70 trend-bullish, 30-50 trend-bearish.
        if rsi > 70 or (30 <= rsi < 50):
            sig["RSI(14)"] = "bear"
        elif rsi < 30 or (50 <= rsi <= 70):
            sig["RSI(14)"] = "bull"
        else:
            sig["RSI(14)"] = "neutral"
    macd = osc.get("MACD")
    if macd is not None:
        m, s = last(macd["MACD"]), last(macd["Signal"])
        if m is not None and s is not None:
            vote("MACD cross", m > s, m < s)
    adx = osc.get("ADX")
    if adx is not None:
        a, p, n = last(adx["ADX"]), last(adx["+DI"]), last(adx["-DI"])
        if a is not None and p is not None and n is not None and a > 20:
            vote("ADX trend (+DI/-DI)", p > n, n > p)
    st = last(ov.get("Supertrend"))
    if st is not None:
        vote("Supertrend", close > st, close < st)

    buy = sum(1 for v in sig.values() if v == "bull")
    sell = sum(1 for v in sig.values() if v == "bear")
    score = buy - sell
    total = max(1, buy + sell)
    ratio = score / total
    if ratio >= 0.6:
        bias = "Strong Buy"
    elif ratio >= 0.2:
        bias = "Buy"
    elif ratio <= -0.6:
        bias = "Strong Sell"
    elif ratio <= -0.2:
        bias = "Sell"
    else:
        bias = "Neutral"
    return {"bias": bias, "score": score, "buy": buy, "sell": sell, "signals": sig}
