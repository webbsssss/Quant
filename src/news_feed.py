"""News feed for the control interface.

Two views, both from free public RSS:
  * market_news(): a market-wide headline stream (Economic Times Markets, NSE).
  * stock_news(symbol): recent per-stock headlines, reusing the Google News RSS
    fetcher in news_sentiment, each tagged with a lexicon sentiment score.

Results are cached in-memory for a short TTL so a dashboard refresh does not
hammer the sources. Everything degrades to an empty list on network failure.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Market-wide RSS sources. RSS is meant for syndication, so this is the clean
# way to surface headlines without scraping.
MARKET_FEEDS = {
    "ET Markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "NSE": "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml",
}

_CACHE_TTL_SECONDS = 300
_cache: Dict[str, tuple] = {}


def _get_cached(key: str):
    hit = _cache.get(key)
    if hit and (time.time() - hit[0]) < _CACHE_TTL_SECONDS:
        return hit[1]
    return None


def _set_cached(key: str, value) -> None:
    _cache[key] = (time.time(), value)


def _parse_rss(url: str, source: str, limit: int) -> List[Dict]:
    """Fetch an RSS URL and return up to `limit` {title, link, published, source}."""
    import requests
    from bs4 import BeautifulSoup

    resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(resp.content, "xml")
    out = []
    for item in soup.find_all("item")[:limit]:
        title = item.title.text.strip() if item.title and item.title.text else ""
        if not title:
            continue
        link = item.link.text.strip() if item.link and item.link.text else ""
        pub = item.pubDate.text.strip() if item.find("pubDate") and item.pubDate.text else ""
        out.append({"title": title, "link": link, "published": pub, "source": source})
    return out


def market_news(limit_per_source: int = 15) -> List[Dict]:
    """Combined market-wide headlines across MARKET_FEEDS (cached, best-effort)."""
    cache_key = f"market:{limit_per_source}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached

    items: List[Dict] = []
    for source, url in MARKET_FEEDS.items():
        try:
            items.extend(_parse_rss(url, source, limit_per_source))
        except Exception as e:
            logger.warning(f"Market news fetch failed for {source}: {e}")
    _set_cached(cache_key, items)
    return items


def stock_news(symbol: str, company: Optional[str] = None, limit: int = 10,
               with_sentiment: bool = True) -> List[Dict]:
    """Recent per-stock headlines, optionally tagged with a sentiment score.

    Reuses the Google News RSS fetcher in news_sentiment so there is a single
    source of truth for per-stock headlines.
    """
    cache_key = f"stock:{symbol}:{limit}:{with_sentiment}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached

    from .news_sentiment import fetch_headlines, lexicon_score

    try:
        heads = fetch_headlines(symbol, company=company, limit=limit)
    except Exception as e:
        logger.warning(f"Stock news fetch failed for {symbol}: {e}")
        heads = []

    out = []
    for h in heads:
        rec = {"title": h, "symbol": symbol}
        if with_sentiment:
            rec["sentiment"] = round(lexicon_score(h), 3)
        out.append(rec)
    _set_cached(cache_key, out)
    return out


def clear_cache() -> None:
    """Drop all cached feeds (used by tests and manual refresh)."""
    _cache.clear()
