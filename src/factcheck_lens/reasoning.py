"""Structured logical argument decomposition, fallacy detection, and index-cited reasoning.

To prevent URL fabrication, evidence sources are formatted with explicit 1-based numeric
indices (`[1] Publisher — Title (Rating): snippet`). The model cites evidence solely by
integer index (`evidence_used: [1, 3]`), which the pipeline resolves back to real URLs.
"""

from __future__ import annotations

from typing import Sequence

from factcheck_lens.models import EvidenceSource, Fallacy, ReasoningAssessment, StructuredLLMProvider
from factcheck_lens.stance import parse_lenient_json

_SYSTEM_PROMPT = (
    "You are a logical reasoning analyst for an evidence-grounded news verification system. "
    "Reconstruct the claim's implicit argument (premise_1, premise_2, conclusion), identify "
    "logical fallacies, and emit a truthfulness verdict grounded in the numbered evidence below. "
    "Respond EXCLUSIVELY with a JSON object containing:\n"
    '  "premise_1": string or null,\n'
    '  "premise_2": string or null,\n'
    '  "conclusion": string or null,\n'
    '  "fallacies": list of {"name": string, "explanation": string},\n'
    '  "verdict": one of "true", "mostly_true", "mixed", "mostly_false", "false", "unverifiable",\n'
    '  "verdict_rationale": 1-2 sentence explanation justifying the verdict,\n'
    '  "evidence_used": list of 1-based integers referencing the numbered evidence sources used.\n'
    "NEVER invent URLs or cite sources from memory; reference ONLY provided evidence numbers. "
    "Prioritize provided evidence over internal knowledge; if evidence does not corroborate or "
    "refute a recent entity/event, prefer 'unverifiable' with evidence_used: []."
)


def format_numbered_evidence(sources: Sequence[EvidenceSource]) -> str:
    """Render evidence into compact 1-based numbered lines for grounded index citation."""
    lines: list[str] = []
    idx = 0
    for src in sources:
        if src.origin == "visual_context":
            details = ", ".join(part for part in (src.title, src.snippet) if part)
            if details:
                lines.append(f"Visual context: {details}")
            continue
        idx += 1
        publisher = src.publisher or src.url or "source"
        parts = [f"[{idx}] {publisher}"]
        if src.title:
            parts.append(f"- {src.title}")
        if src.textual_rating:
            parts.append(f"({src.textual_rating})")
        line = " ".join(parts)
        if src.snippet:
            line += f": {src.snippet}"
        lines.append(line)
    return "\n".join(lines)


def _opt_str(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _parse_indices(value: object, max_index: int) -> list[int]:
    indices: list[int] = []
    seen: set[int] = set()
    for item in value if isinstance(value, list) else []:
        try:
            num = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= num <= max_index and num not in seen:
            seen.add(num)
            indices.append(num)
    return indices


class ReasoningService:
    """Decompose claims into premises/fallacies and produce index-grounded verdicts."""

    def __init__(self, llm: StructuredLLMProvider) -> None:
        self._llm = llm

    async def assess(
        self,
        claim_text: str,
        *,
        sources: Sequence[EvidenceSource] = (),
    ) -> ReasoningAssessment:
        user_prompt = f"Claim: {claim_text}"
        if sources:
            user_prompt += "\n\nNumbered evidence (cite by index only):\n" + format_numbered_evidence(sources)

        raw = await self._llm.complete_json(_SYSTEM_PROMPT, user_prompt)
        data = parse_lenient_json(raw)
        if not isinstance(data, dict):
            raise ValueError("Reasoning provider did not return a JSON object")

        raw_fallacies = data.get("fallacies") or []
        fallacies = [
            Fallacy(name=str(f["name"]), explanation=str(f.get("explanation") or ""))
            for f in raw_fallacies
            if isinstance(f, dict) and f.get("name")
        ]
        numbered_count = sum(1 for src in sources if src.origin != "visual_context")
        return ReasoningAssessment(
            premise_1=_opt_str(data.get("premise_1")),
            premise_2=_opt_str(data.get("premise_2")),
            conclusion=_opt_str(data.get("conclusion")),
            fallacies=fallacies,
            verdict=_opt_str(data.get("verdict")),
            verdict_rationale=_opt_str(data.get("verdict_rationale")),
            evidence_used=_parse_indices(data.get("evidence_used"), numbered_count),
        )
