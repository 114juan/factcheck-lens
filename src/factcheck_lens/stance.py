"""Two-stage evidence relevance & stance verification (geographic prefilter + LLM batch NLI).

Stage 1 (`prefilter_by_geography`): zero-cost rule-based filter using the geographic
gazetteer to drop articles clearly discussing a different country than the claim.

Stage 2 (`StanceVerifier`): a single batched LLM call classifying each source as
``supports``, ``refutes``, ``context``, or ``unrelated``. Unrelated sources are dropped
and valid stances are annotated. Degrades safely on transient LLM outages so real
evidence is never lost due to a provider error.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Sequence

from factcheck_lens.entity_guard import gazetteer_entities
from factcheck_lens.models import EvidenceSource, Stance, StructuredLLMProvider

logger = logging.getLogger(__name__)

_STANCE_LABELS = {
    Stance.supports: "Supports",
    Stance.refutes: "Refutes",
    Stance.context: "Context",
}

_SYSTEM_PROMPT = (
    "You are an evidence relevance and stance verifier for a fact-checking pipeline. "
    "Given a claim and a numbered list of sources (title + snippet), classify EACH source's "
    "relationship to the claim. Respond EXCLUSIVELY with a JSON object mapping source numbers "
    "(as strings) to one of:\n"
    '  "supports":  the source corroborates or confirms the claim,\n'
    '  "refutes":   the source contradicts or debunks the claim,\n'
    '  "context":   the source covers the same topic and adds context without confirming or refuting,\n'
    '  "unrelated": the source is about a different topic or subject.\n'
    "Rely ONLY on the provided title and snippet; do not use external memory. "
    'Example: {"1": "supports", "2": "unrelated"}. Output valid JSON only.'
)


def parse_lenient_json(text: str) -> Any:
    """Parse JSON while tolerating markdown code fences or stray wrapper prose."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("```", 2)
        if len(parts) >= 2:
            cleaned = parts[1].strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if 0 <= start < end:
            return json.loads(cleaned[start : end + 1])
        raise


def _source_summary_text(source: EvidenceSource) -> str:
    return " ".join(part for part in (source.title, source.snippet) if part)


def prefilter_by_geography(
    claim_text: str,
    sources: Sequence[EvidenceSource],
) -> tuple[list[EvidenceSource], int]:
    """Drop sources whose geographic gazetteer entities are disjoint from the claim's.

    Returns ``(kept_sources, dropped_count)``.
    """
    claim_geo = gazetteer_entities(claim_text)
    if not claim_geo:
        return list(sources), 0
    kept: list[EvidenceSource] = []
    for src in sources:
        src_geo = gazetteer_entities(_source_summary_text(src))
        if src_geo and claim_geo.isdisjoint(src_geo):
            continue
        kept.append(src)
    return kept, len(sources) - len(kept)


class StanceVerifier:
    """Batch NLI/stance verifier backed by any ``StructuredLLMProvider``."""

    def __init__(self, llm: StructuredLLMProvider) -> None:
        self._llm = llm

    async def verify(
        self,
        claim_text: str,
        sources: Sequence[EvidenceSource],
    ) -> tuple[list[EvidenceSource], int]:
        """Annotate ``stance``/``textual_rating`` and discard ``unrelated`` sources.

        Returns ``(kept_sources, dropped_count)``. On transient LLM failure or malformed
        output, keeps all input sources unchanged so real evidence is never lost.
        """
        if not sources:
            return [], 0

        numbered = "\n".join(
            f"[{idx}] {_source_summary_text(src) or src.url or ''}"
            for idx, src in enumerate(sources, start=1)
        )
        user_prompt = f"Claim: {claim_text}\n\nSources:\n{numbered}"

        try:
            raw_text = await self._llm.complete_json(_SYSTEM_PROMPT, user_prompt)
            data = parse_lenient_json(raw_text)
        except Exception:
            logger.warning("stance_verification_failed_keeping_sources", exc_info=True)
            return list(sources), 0

        if not isinstance(data, dict):
            logger.warning("stance_verification_non_object_keeping_sources")
            return list(sources), 0

        kept: list[EvidenceSource] = []
        dropped = 0
        for idx, src in enumerate(sources, start=1):
            raw_label = data.get(str(idx))
            label = raw_label.strip().lower() if isinstance(raw_label, str) else None
            if label == Stance.unrelated.value:
                dropped += 1
                continue
            try:
                stance = Stance(label) if label else None
            except ValueError:
                stance = None
            if stance in _STANCE_LABELS:
                rating = src.textual_rating or _STANCE_LABELS[stance]
                src = src.model_copy(update={"stance": stance, "textual_rating": rating})
            kept.append(src)
        return kept, dropped
