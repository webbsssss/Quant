"""
Point-in-time news sentiment pipeline.

This turns free, public headline text into a per-stock sentiment score and
stores it in an APPEND-ONLY, timestamped cache (one row per capture date).
The append-only design is the whole point: each score is stamped with the day
it was captured, so the cache becomes a genuine point-in-time dataset as it
accumulates. Nothing here back-fills history, because free sources only expose
*recent* headlines - scoring today's text and pretending it was available in
the past would be look-ahead.

Scoring backends:
  * "lexicon" (default): a finance-tuned word-polarity scorer with simple
    negation handling. No model download, fully deterministic, offline.
  * "finbert" (optional): ProsusAI/finbert via transformers, if installed and
    downloadable. Falls back to the lexicon if unavailable.

Honest scope: this enables a LIVE cross-sectional sentiment tilt and starts
building a PIT record from the day it is first run. A historical backtest of
sentiment alpha requires either forward-accumulated cache or a paid historical
news archive - see the validation plan in the project notes.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Lexicon scorer
# ------------------------------------------------------------------ #

POSITIVE_TERMS = {
    "beat", "beats", "bullish", "buy", "dividend", "expansion", "gain", "gains",
    "growth", "highest", "jumps", "outperform", "profit", "profits", "raise",
    "rally", "record", "rises", "rose", "soar", "soars", "strong", "surge",
    "surges", "upgrade", "upbeat", "wins", "approval", "approved", "expands",
    "boost", "robust", "milestone", "tops", "accelerate", "premium", "order",
    "orders", "bags", "bonus", "buyback", "stake", "acquire", "acquisition",
}
NEGATIVE_TERMS = {
    "bearish", "contract", "cuts", "debt", "decline", "declines", "deficit",
    "downgrade", "drop", "drops", "fail", "fails", "fall", "falls", "fraud",
    "investigate", "investigation", "lawsuit", "loss", "losses", "lowest",
    "miss", "misses", "plunge", "plunges", "probe", "recall", "sell", "slump",
    "slumps", "slowdown", "weak", "weakness", "underperform", "default",
    "penalty", "fine", "downbeat", "warning", "warns", "halts", "resign",
    "resigns", "scam", "raid", "ban", "banned", "crash", "crashes", "layoff",
    "layoffs",
}
NEGATORS = {"no", "not", "never", "without", "fails", "failed", "denies", "deny"}


def lexicon_score(text: str) -> float:
    """Polarity of one headline in [-1, 1] using a finance lexicon.

    A negator immediately preceding a polarity word flips its sign, so
    "profit warning" and "fails to beat" are handled sensibly.
    """
    if not text:
        return 0.0
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0
    for i, tok in enumerate(tokens):
        prev = tokens[i - 1] if i > 0 else ""
        negated = prev in NEGATORS
        if tok in POSITIVE_TERMS:
            neg += 1 if negated else 0
            pos += 0 if negated else 1
        elif tok in NEGATIVE_TERMS:
            pos += 1 if negated else 0
            neg += 0 if negated else 1
    denom = pos + neg
    if denom == 0:
        return 0.0
    return (pos - neg) / denom


class _FinBERTScorer:
    """Lazy FinBERT wrapper. Loads on first use; degrades to lexicon on error."""

    def __init__(self):
        self._pipe = None
        self._ok = None

    def _ensure(self) -> bool:
        if self._ok is not None:
            return self._ok
        try:
            from transformers import pipeline
            self._pipe = pipeline("sentiment-analysis", model="ProsusAI/finbert")
            self._ok = True
        except Exception as e:  # pragma: no cover - network/model dependent
            logger.warning(f"FinBERT unavailable ({e}); using lexicon backend.")
            self._ok = False
        return self._ok

    def score(self, text: str) -> float:
        if not text or not self._ensure():
            return lexicon_score(text)
        try:  # pragma: no cover - model dependent
            out = self._pipe(text[:512])[0]
            label, conf = out["label"].lower(), float(out["score"])
            if label == "positive":
                return conf
            if label == "negative":
                return -conf
            return 0.0
        except Exception:
            return lexicon_score(text)


_FINBERT_SINGLETON: Optional[_FinBERTScorer] = None


def score_headlines(headlines: Sequence[str], backend: str = "lexicon") -> float:
    """Average polarity across headlines in [-1, 1]; 0.0 if none."""
    headlines = [h for h in (headlines or []) if h]
    if not headlines:
        return 0.0
    if backend == "finbert":
        global _FINBERT_SINGLETON
        if _FINBERT_SINGLETON is None:
            _FINBERT_SINGLETON = _FinBERTScorer()
        scores = [_FINBERT_SINGLETON.score(h) for h in headlines]
    else:
        scores = [lexicon_score(h) for h in headlines]
    return float(sum(scores) / len(scores))


# ------------------------------------------------------------------ #
# Headline fetch (free, recent only)
# ------------------------------------------------------------------ #

def fetch_headlines(symbol: str, company: Optional[str] = None, limit: int = 15) -> List[str]:
    """Recent headlines for a symbol from Google News RSS (free, no key).

    Returns at most `limit` headline strings. Recent only - this is a live
    snapshot, not a historical archive.
    """
    query = (company or symbol).replace(" ", "+")
    url = (f"https://news.google.com/rss/search?q={query}+stock+NSE+India"
           f"&hl=en-IN&gl=IN&ceid=IN:en")
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(resp.content, "xml")
        items = soup.find_all("item")
        heads = []
        for it in items[:limit]:
            if it.title and it.title.text:
                heads.append(it.title.text)
        return heads
    except Exception as e:
        logger.warning(f"Headline fetch failed for {symbol}: {e}")
        return []


# ------------------------------------------------------------------ #
# Append-only PIT store
# ------------------------------------------------------------------ #

def _store_path(data_dir: str, symbol: str) -> str:
    return os.path.join(data_dir, "sentiment", f"{symbol}.csv")


def append_sentiment(data_dir: str, symbol: str, score: float, n_headlines: int,
                     capture_date: Optional[pd.Timestamp] = None) -> None:
    """Append one timestamped sentiment row, de-duplicating by capture date."""
    capture_date = pd.Timestamp(capture_date or pd.Timestamp.today().normalize())
    path = _store_path(data_dir, symbol)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    row = {"date": capture_date.normalize(), "score": round(float(score), 6),
           "n_headlines": int(n_headlines)}
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["date"])
        df = df[df["date"].dt.normalize() != capture_date.normalize()]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_csv(path, index=False)


def update_sentiment_store(symbols: Sequence[str], data_dir: str,
                           backend: str = "lexicon",
                           capture_date: Optional[pd.Timestamp] = None,
                           company_map: Optional[Dict[str, str]] = None) -> Dict[str, dict]:
    """Fetch + score + append today's sentiment for each symbol.

    Returns a per-symbol dict of {score, n_headlines} for the captured day.
    """
    company_map = company_map or {}
    out: Dict[str, dict] = {}
    for sym in symbols:
        heads = fetch_headlines(sym, company=company_map.get(sym))
        score = score_headlines(heads, backend=backend)
        append_sentiment(data_dir, sym, score, len(heads), capture_date)
        out[sym] = {"score": score, "n_headlines": len(heads)}
        logger.info(f"[sentiment] {sym}: score={score:+.3f} from {len(heads)} headlines")
    return out


def load_sentiment_series(data_dir: str, symbol: str) -> pd.Series:
    """Captured sentiment scores for a symbol as a date-indexed Series."""
    path = _store_path(data_dir, symbol)
    if not os.path.exists(path):
        return pd.Series(dtype=float)
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    return pd.Series(df["score"].values, index=df["date"].values, name=symbol)


def sentiment_scores_asof(data_dir: str, symbols: Sequence[str], asof,
                          lag_days: int = 1, max_age_days: int = 21) -> pd.Series:
    """Point-in-time sentiment per symbol available at `asof`.

    Uses only scores captured on or before (asof - lag_days), and only if the
    most recent such score is no older than `max_age_days`. Symbols without a
    usable score are returned as NaN (the caller treats them as neutral).
    """
    asof = pd.Timestamp(asof).normalize()
    cutoff = asof - pd.Timedelta(days=lag_days)
    oldest_ok = cutoff - pd.Timedelta(days=max_age_days)
    out = {}
    for sym in symbols:
        s = load_sentiment_series(data_dir, sym)
        if s.empty:
            out[sym] = float("nan")
            continue
        eligible = s[(s.index <= cutoff) & (s.index >= oldest_ok)]
        out[sym] = float(eligible.iloc[-1]) if not eligible.empty else float("nan")
    return pd.Series(out, name="sentiment")
