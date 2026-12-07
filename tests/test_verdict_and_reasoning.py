"""Unit tests for bilingual verdict derivation and index-grounded logical reasoning."""

from __future__ import annotations

import asyncio

from factcheck_lens.models import EvidenceSource, Verdict
from factcheck_lens.reasoning import ReasoningService, format_numbered_evidence
from factcheck_lens.verdict import classify_rating, derive_verdict, parse_reasoning_verdict


def test_classify_rating_respects_qualified_precedence_bilingual():
    assert classify_rating("Mostly False") is Verdict.mostly_false
    assert classify_rating("Mayormente falso") is Verdict.mostly_false
    assert classify_rating("Mostly True") is Verdict.mostly_true
    assert classify_rating("Falta de contexto") is Verdict.mixed
    assert classify_rating("Pants on Fire!") is Verdict.false
    assert classify_rating("Falso / Bulo") is Verdict.false
    assert classify_rating("Verdadero") is Verdict.true
    assert classify_rating("Unknown label") is None


def test_derive_verdict_majority_and_ties():
    verdict, summary = derive_verdict(
        [
            EvidenceSource(textual_rating="False", origin="factcheck"),
            EvidenceSource(textual_rating="Falso", origin="factcheck"),
            EvidenceSource(textual_rating="Mixed", origin="factcheck"),
        ]
    )
    assert verdict is Verdict.false
    assert summary is not None and "3 fact-check reviews" in summary

    tie_verdict, _ = derive_verdict(
        [
            EvidenceSource(textual_rating="True", origin="factcheck"),
            EvidenceSource(textual_rating="False", origin="factcheck"),
        ]
    )
    assert tie_verdict is Verdict.mixed

    empty_verdict, empty_summary = derive_verdict([])
    assert empty_verdict is Verdict.unverifiable
    assert empty_summary is None
    assert parse_reasoning_verdict("  MOSTLY_FALSE ") is Verdict.mostly_false


def test_reasoning_service_parses_fallacies_and_bounds_evidence_indices():
    class StubReasoningLLM:
        async def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            return """
            {
              "premise_1": "Electricity prices rose last quarter.",
              "premise_2": "A new law passed last quarter.",
              "conclusion": "Therefore the new law caused the price hike.",
              "fallacies": [{"name": "Post hoc ergo propter hoc", "explanation": "Assumes causation from sequence."}],
              "verdict": "mostly_false",
              "verdict_rationale": "Source [1] attributes the increase to drought conditions.",
              "evidence_used": [1, 99, "bad", 1]
            }
            """

    sources = [
        EvidenceSource(
            publisher="Reuters",
            title="Energy prices driven by El Nino drought",
            textual_rating="Refutes",
            snippet="Hydroelectric output dropped 30%.",
        )
    ]
    formatted = format_numbered_evidence(sources)
    assert "[1] Reuters - Energy prices driven by El Nino drought (Refutes)" in formatted

    service = ReasoningService(StubReasoningLLM())
    assessment = asyncio.run(service.assess("New law caused electricity hike", sources=sources))
    assert assessment.verdict == "mostly_false"
    assert len(assessment.fallacies) == 1
    assert assessment.fallacies[0].name == "Post hoc ergo propter hoc"
    # Out-of-bounds index 99 and duplicate 1 are sanitized out
    assert assessment.evidence_used == [1]
