"""Tests for the news_feed module (offline: HTTP and the per-stock fetcher are
mocked, so no network calls happen)."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import src.news_feed as nf


SAMPLE_RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Nifty hits record high on strong earnings</title>
    <link>https://example.com/a</link>
    <pubDate>Mon, 23 Jun 2026 09:30:00 +0530</pubDate>
  </item>
  <item>
    <title>Bank stocks rally as RBI holds rates</title>
    <link>https://example.com/b</link>
    <pubDate>Mon, 23 Jun 2026 10:00:00 +0530</pubDate>
  </item>
</channel></rss>"""


class FakeResp:
    def __init__(self, content):
        self.content = content


def setup_function(_):
    nf.clear_cache()


def test_parse_rss(monkeypatch):
    monkeypatch.setattr(nf, "MARKET_FEEDS", {"Test": "http://feed"})

    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(SAMPLE_RSS))

    items = nf.market_news(limit_per_source=10)
    assert len(items) == 2
    assert items[0]["title"] == "Nifty hits record high on strong earnings"
    assert items[0]["link"] == "https://example.com/a"
    assert items[0]["source"] == "Test"
    assert "23 Jun 2026" in items[0]["published"]


def test_market_news_respects_limit(monkeypatch):
    monkeypatch.setattr(nf, "MARKET_FEEDS", {"Test": "http://feed"})
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(SAMPLE_RSS))
    assert len(nf.market_news(limit_per_source=1)) == 1


def test_market_news_survives_source_failure(monkeypatch):
    monkeypatch.setattr(nf, "MARKET_FEEDS", {"Bad": "http://bad", "Good": "http://good"})

    import requests
    def fake_get(url, *a, **k):
        if "bad" in url:
            raise ConnectionError("boom")
        return FakeResp(SAMPLE_RSS)
    monkeypatch.setattr(requests, "get", fake_get)

    items = nf.market_news()
    # Bad source skipped, good source still returns its two items.
    assert len(items) == 2


def test_market_news_caches(monkeypatch):
    monkeypatch.setattr(nf, "MARKET_FEEDS", {"Test": "http://feed"})
    calls = {"n": 0}
    import requests
    def fake_get(*a, **k):
        calls["n"] += 1
        return FakeResp(SAMPLE_RSS)
    monkeypatch.setattr(requests, "get", fake_get)

    nf.market_news()
    nf.market_news()
    assert calls["n"] == 1   # second call served from cache


def test_stock_news_tags_sentiment(monkeypatch):
    monkeypatch.setattr(
        "src.news_sentiment.fetch_headlines",
        lambda symbol, company=None, limit=10: [
            "Company profit surges to record high",   # positive
            "Company faces fraud probe and lawsuit",  # negative
        ],
    )
    out = nf.stock_news("RELIANCE", limit=5)
    assert len(out) == 2
    assert out[0]["sentiment"] > 0
    assert out[1]["sentiment"] < 0
    assert out[0]["symbol"] == "RELIANCE"


def test_stock_news_handles_fetch_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr("src.news_sentiment.fetch_headlines", boom)
    assert nf.stock_news("RELIANCE") == []
