"""
Tests for the validated, forward-only LLM overlay: provider orchestration,
claim validation, and the LLM sentiment backend. All offline and deterministic
(fake providers / mocked orchestrator) - no network or API keys required.
"""

from __future__ import annotations

from src import news_sentiment as ns
from src.ai_provider import LLMProvider, LLMResponse, ProviderOrchestrator
from src.claim_validator import ClaimRule, validate_claims, validate_sentiment


def _noslp(_):
    pass


class _Fake(LLMProvider):
    def __init__(self, name, avail=True, reply=None, raises=False):
        self.name = name
        self._avail = avail
        self._reply = reply
        self._raises = raises
        self.calls = 0

    def available(self):
        return self._avail

    def complete(self, prompt, system=None, max_tokens=512, timeout=30.0):
        self.calls += 1
        if self._raises:
            raise RuntimeError(f"{self.name} boom")
        return self._reply


# ------------------------------------------------------------------ #
# Provider orchestrator
# ------------------------------------------------------------------ #

def test_orchestrator_returns_first_available():
    a, b = _Fake("a", reply="hi"), _Fake("b", reply="bye")
    r = ProviderOrchestrator([a, b]).complete("x", sleep=_noslp)
    assert r.ok and r.provider == "a" and r.text == "hi"
    assert b.calls == 0


def test_orchestrator_skips_unavailable_and_falls_back_on_error():
    a = _Fake("a", avail=False)
    b = _Fake("b", raises=True)
    c = _Fake("c", reply="ok")
    r = ProviderOrchestrator([a, b, c], retries=2).complete("x", sleep=_noslp)
    assert r.ok and r.provider == "c"
    assert a.calls == 0 and b.calls == 2 and c.calls == 1


def test_orchestrator_all_unavailable():
    r = ProviderOrchestrator([_Fake("a", avail=False)]).complete("x", sleep=_noslp)
    assert not r.ok and "no provider" in (r.error or "")


def test_orchestrator_empty_response_is_failure():
    a, b = _Fake("a", reply="   "), _Fake("b", reply="real")
    r = ProviderOrchestrator([a, b], retries=1).complete("x", sleep=_noslp)
    assert r.ok and r.provider == "b"


def test_from_env_is_unavailable_offline(monkeypatch):
    for k in ("GOOGLE_STUDIO_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY",
              "LMSTUDIO_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    o = ProviderOrchestrator.from_env()
    assert o.available() is False
    assert o.complete("x", sleep=_noslp).ok is False


# ------------------------------------------------------------------ #
# Claim validator
# ------------------------------------------------------------------ #

def test_numeric_agreement_and_contradiction_sanitizes():
    rules = [ClaimRule("adx", "adx", kind="numeric", tol=5.0)]
    assert validate_claims({"adx": 27}, {"adx": 25}, rules).all_agree
    r = validate_claims({"adx": 50}, {"adx": 25}, rules)
    assert not r.all_agree and r.trust_score == 0.0
    assert r.sanitized["adx"] == 25          # contradicted -> replaced by computed


def test_sign_and_ordinal_rules():
    assert validate_claims({"t": 0.4}, {"t": 0.1}, [ClaimRule("t", "t", kind="sign")]).all_agree
    assert not validate_claims({"t": 0.4}, {"t": -0.1}, [ClaimRule("t", "t", kind="sign")]).all_agree
    cats = ["weak", "moderate", "strong"]
    r = [ClaimRule("ts", "ts", kind="ordinal", tol=1, categories=cats)]
    assert validate_claims({"ts": "strong"}, {"ts": "moderate"}, r).all_agree
    assert not validate_claims({"ts": "strong"}, {"ts": "weak"}, r).all_agree


def test_missing_claim_filled_and_unverifiable_excluded_from_trust():
    rules = [ClaimRule("label", "label", kind="category")]
    r = validate_claims({}, {"label": "bullish"}, rules)
    assert r.sanitized["label"] == "bullish" and r.trust_score == 1.0
    r2 = validate_claims({"x": 5}, {}, [ClaimRule("x", "x", kind="numeric")])
    assert r2.trust_score == 1.0 and r2.n_contradicted == 0


def test_validate_sentiment_agreement_blend():
    v, rep = validate_sentiment(0.8, 0.5)
    assert rep.all_agree and rep.trust_score == 1.0
    assert abs(v - (0.7 * 0.8 + 0.3 * 0.5)) < 1e-9


def test_validate_sentiment_contradiction_pulls_to_lexicon():
    v, rep = validate_sentiment(0.9, -0.6)
    assert not rep.all_agree and rep.trust_score == 0.3
    assert v < 0 and abs(v - (0.3 * 0.9 + 0.7 * -0.6)) < 1e-9


def test_validate_sentiment_neutral_lexicon_trusts_llm():
    v, rep = validate_sentiment(0.7, 0.01)
    assert rep.all_agree
    assert abs(v - (0.7 * 0.7 + 0.3 * 0.01)) < 1e-9


# ------------------------------------------------------------------ #
# LLM sentiment backend (rides the lexicon as the deterministic reference)
# ------------------------------------------------------------------ #

class _Orch:
    def __init__(self, available, text="", ok=True):
        self._a, self._text, self._ok = available, text, ok

    def available(self):
        return self._a

    def complete(self, prompt, system=None, max_tokens=512, timeout=30.0):
        return LLMResponse(text=self._text, provider="fake", ok=self._ok,
                           error=None if self._ok else "err")


def test_llm_sentiment_offline_falls_back_to_lexicon():
    heads = ["Company X surges on record profit"]
    score, meta = ns.llm_sentiment(heads, orchestrator=_Orch(available=False))
    assert meta["validated"] is False
    assert score == ns.score_headlines(heads, backend="lexicon")


def test_llm_sentiment_validated_positive_blend():
    heads = ["Company X profit jumps, raises guidance"]
    orch = _Orch(available=True, text='{"score": 0.8, "label": "bullish"}')
    score, meta = ns.llm_sentiment(heads, orchestrator=orch)
    assert meta["validated"] and meta["provider"] == "fake" and meta["llm_raw"] == 0.8
    assert score > 0


def test_llm_sentiment_contradiction_pulled_negative():
    heads = ["Company X crashes on fraud probe, plunges"]   # strongly negative lexicon
    orch = _Orch(available=True, text="score: 0.9 (bullish)")
    score, meta = ns.llm_sentiment(heads, orchestrator=orch)
    assert meta["validated"] and meta["contradicted"] is True
    assert score < 0


def test_llm_sentiment_unparseable_falls_back():
    orch = _Orch(available=True, text="I cannot give a number.")
    score, meta = ns.llm_sentiment(["Company X in the news"], orchestrator=orch)
    assert meta["validated"] is False and meta["reason"] == "unparseable response"


def test_relevance_filter_keeps_matches_else_all():
    heads = ["RELIANCE Q1 profit up", "Unrelated market wrap",
             "Reliance Industries bags order"]
    out = ns.relevance_filter(heads, "RELIANCE", company="Reliance Industries")
    assert "Unrelated market wrap" not in out and len(out) == 2
    assert ns.relevance_filter(["totally unrelated"], "RELIANCE") == ["totally unrelated"]


def test_parse_llm_score_variants():
    assert ns._parse_llm_score('{"score": 0.5}') == 0.5
    assert ns._parse_llm_score("the score is -0.3 overall") == -0.3
    assert ns._parse_llm_score('{"score": 2.0}') == 1.0   # clamped to [-1, 1]
    assert ns._parse_llm_score("no number here") is None
    assert ns._parse_llm_score("") is None
