"""
Claim validation: never blindly trust an LLM's numbers.

Cross-checks an LLM's structured claims against deterministically computed
values and returns (a) a per-claim agreement report, (b) a trust score in
[0, 1] over the *checkable* claims, and (c) a sanitized output where missing or
contradicted claims are replaced by the computed value. This mirrors the
project's wider ethos: deterministic computation is the source of truth, and an
LLM assertion is used only after it survives a cross-check.

Used by the forward-only news/sentiment overlay; it has no role in the backtest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


@dataclass
class ClaimRule:
    """How to check one claimed field against a computed reference."""
    claim_key: str
    computed_key: str
    kind: str = "numeric"          # "numeric" | "sign" | "category" | "ordinal"
    tol: float = 0.34              # numeric: max |claim-computed|; ordinal: max index distance
    severity: float = 1.0          # weight in the trust score
    categories: Optional[List[str]] = None   # ordered labels for "ordinal"


@dataclass
class ClaimResult:
    claim_key: str
    claimed: Any
    computed: Any
    checkable: bool
    agrees: bool
    note: str = ""


@dataclass
class ValidationReport:
    results: List[ClaimResult] = field(default_factory=list)
    trust_score: float = 1.0
    sanitized: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_contradicted(self) -> int:
        return sum(1 for r in self.results if r.checkable and not r.agrees)

    @property
    def all_agree(self) -> bool:
        return all(r.agrees for r in self.results if r.checkable)


def _check_rule(rule: ClaimRule, claimed: Any, computed: Any) -> ClaimResult:
    if claimed is None or computed is None:
        return ClaimResult(rule.claim_key, claimed, computed, checkable=False,
                           agrees=True, note="no reference to verify against")
    note = ""
    try:
        if rule.kind == "numeric":
            agrees = abs(float(claimed) - float(computed)) <= rule.tol
            note = f"|{float(claimed):.3f}-{float(computed):.3f}| vs tol {rule.tol}"
        elif rule.kind == "sign":
            agrees = _sign(float(claimed)) == _sign(float(computed))
            note = f"sign {_sign(float(claimed))} vs {_sign(float(computed))}"
        elif rule.kind == "category":
            agrees = str(claimed).strip().lower() == str(computed).strip().lower()
        elif rule.kind == "ordinal" and rule.categories:
            order = [c.lower() for c in rule.categories]
            ci, cj = order.index(str(claimed).lower()), order.index(str(computed).lower())
            agrees = abs(ci - cj) <= int(rule.tol)
            note = f"distance {abs(ci - cj)} vs tol {int(rule.tol)}"
        else:
            return ClaimResult(rule.claim_key, claimed, computed, checkable=False,
                               agrees=True, note=f"unknown kind '{rule.kind}'")
    except (ValueError, TypeError) as e:
        return ClaimResult(rule.claim_key, claimed, computed, checkable=False,
                           agrees=True, note=f"uncomparable ({e})")
    return ClaimResult(rule.claim_key, claimed, computed, checkable=True,
                       agrees=agrees, note=note)


def validate_claims(claims: Dict[str, Any], computed: Dict[str, Any],
                    rules: List[ClaimRule]) -> ValidationReport:
    """Validate `claims` against `computed` using `rules`.

    trust_score is the severity-weighted fraction of *checkable* claims that
    agree (1.0 if nothing is checkable). `sanitized` starts from `claims` and,
    for any rule with a computed reference that is missing or contradicted in
    the claims, substitutes the computed value.
    """
    results: List[ClaimResult] = []
    sanitized: Dict[str, Any] = dict(claims)
    w_total = w_agree = 0.0
    for rule in rules:
        res = _check_rule(rule, claims.get(rule.claim_key), computed.get(rule.computed_key))
        results.append(res)
        if res.checkable:
            w_total += rule.severity
            if res.agrees:
                w_agree += rule.severity
        comp = computed.get(rule.computed_key)
        if comp is not None and (claims.get(rule.claim_key) is None or
                                 (res.checkable and not res.agrees)):
            sanitized[rule.claim_key] = comp
    trust = (w_agree / w_total) if w_total > 0 else 1.0
    return ValidationReport(results=results, trust_score=round(trust, 4), sanitized=sanitized)


def validate_sentiment(llm_score: float, lexicon_score: float,
                       agree_weight: float = 0.7, disagree_weight: float = 0.3,
                       neutral_band: float = 0.05) -> tuple[float, ValidationReport]:
    """Validate an LLM sentiment score in [-1, 1] against the deterministic
    lexicon score on the same headlines.

    If the lexicon carries a signal and the LLM contradicts its sign, trust
    drops and the validated score is pulled toward the (deterministic) lexicon -
    no blind trust. Otherwise the validated score favours the LLM but stays
    anchored to the lexicon. Returns (validated_score, report).
    """
    llm = _clamp(llm_score)
    lex = _clamp(lexicon_score)
    lex_has_signal = abs(lex) >= neutral_band
    contradict = lex_has_signal and _sign(llm) != 0 and _sign(llm) != _sign(lex)
    if contradict:
        validated = disagree_weight * llm + (1.0 - disagree_weight) * lex
    else:
        validated = agree_weight * llm + (1.0 - agree_weight) * lex
    result = ClaimResult(
        claim_key="sentiment_sign", claimed=_sign(llm), computed=_sign(lex),
        checkable=lex_has_signal, agrees=not contradict,
        note=("LLM contradicts lexicon sign -> pulled toward deterministic"
              if contradict else "LLM agrees with / extends lexicon"),
    )
    report = ValidationReport(results=[result], trust_score=(0.3 if contradict else 1.0),
                              sanitized={"sentiment": round(validated, 6)})
    return round(validated, 6), report
