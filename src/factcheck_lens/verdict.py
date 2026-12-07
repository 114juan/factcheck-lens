"""Bilingual (EN/ES) fact-checker rating normalization and majority-vote verdict derivation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from factcheck_lens.models import EvidenceSource, Verdict

# Ordered rules: qualified labels ("mostly false", "mayormente falso") MUST precede
# unqualified labels ("false", "falso") so substrings never shadow finer verdicts.
_RATING_RULES: list[tuple[tuple[str, ...], Verdict]] = [
    (("pants on fire",), Verdict.false),
    (
        ("mostly false", "mayormente falso", "parcialmente falso", "casi falso"),
        Verdict.mostly_false,
    ),
    (
        ("mostly true", "mayormente verdadero", "parcialmente verdadero", "casi verdadero"),
        Verdict.mostly_true,
    ),
    (
        (
            "half true",
            "half-true",
            "media verdad",
            "verdad a medias",
            "mixtura",
            "mixture",
            "mixed",
            "mezcla",
            "engañoso",
            "enganoso",
            "misleading",
            "falta de contexto",
            "falta contexto",
            "sin contexto",
            "missing context",
            "cuestionable",
            "impreciso",
            "exagerado",
        ),
        Verdict.mixed,
    ),
    (
        (
            "false",
            "falso",
            "fake",
            "incorrecto",
            "incorrect",
            "bulo",
            "desinformación",
            "desinformacion",
            "no es cierto",
            "es mentira",
            "refutes",
            "desmiente",
        ),
        Verdict.false,
    ),
    (
        (
            "true",
            "verdadero",
            "correcto",
            "correct",
            "cierto",
            "verídico",
            "veridico",
            "real",
            "supports",
            "confirma",
        ),
        Verdict.true,
    ),
]

_VERDICT_LABELS = {
    Verdict.true: "true",
    Verdict.mostly_true: "mostly true",
    Verdict.mixed: "mixed / no consensus",
    Verdict.mostly_false: "mostly false",
    Verdict.false: "false",
    Verdict.unverifiable: "unverifiable",
}

_VERDICT_BY_NAME = {v.value: v for v in Verdict}


def classify_rating(rating: str | None) -> Verdict | None:
    """Map a free-text fact-checker rating (EN or ES) to a canonical ``Verdict``."""
    text = (rating or "").strip().lower()
    if not text:
        return None
    for keywords, verdict in _RATING_RULES:
        if any(kw in text for kw in keywords):
            return verdict
    return None


def derive_verdict(sources: Iterable[EvidenceSource]) -> tuple[Verdict, str | None]:
    """Derive ``(verdict, summary)`` by majority vote across mappable fact-check reviews.

    - Ties at the top resolve to ``Verdict.mixed`` (reviewers disagree).
    - No mappable ratings yields ``(Verdict.unverifiable, None)`` so the pipeline can
      fall back to structured LLM reasoning.
    """
    classified = [
        verdict
        for verdict in (classify_rating(src.textual_rating) for src in sources)
        if verdict is not None
    ]
    if not classified:
        return Verdict.unverifiable, None

    counts = Counter(classified)
    ranked = counts.most_common()
    is_tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
    verdict = Verdict.mixed if is_tie else ranked[0][0]

    count = len(classified)
    noun = "reviews" if count != 1 else "review"
    summary = f"Aggregated from {count} fact-check {noun}; consensus verdict: {_VERDICT_LABELS[verdict]}."
    return verdict, summary


def parse_reasoning_verdict(raw_value: str | None) -> Verdict | None:
    """Parse a model-emitted verdict string into a canonical ``Verdict`` or ``None``."""
    if not raw_value:
        return None
    return _VERDICT_BY_NAME.get(raw_value.strip().lower())
