"""End-to-end async news & claim verification pipeline."""

from __future__ import annotations

import logging
from typing import Sequence

from factcheck_lens.entity_guard import claims_conflict, salient_entities
from factcheck_lens.models import (
    EvidenceSource,
    FactCheckProvider,
    StructuredLLMProvider,
    Verdict,
    VerificationReport,
    WebSearchProvider,
)
from factcheck_lens.reasoning import ReasoningService
from factcheck_lens.sources import (
    build_search_queries,
    dedupe_sources,
    rank_by_trust,
    resolve_and_validate_urls,
)
from factcheck_lens.stance import StanceVerifier, prefilter_by_geography
from factcheck_lens.verdict import derive_verdict, parse_reasoning_verdict

logger = logging.getLogger(__name__)


class VerificationPipeline:
    """Orchestrates retrieval, entity/stance filtering, URL validation, reasoning, and verdicting.

    All external integrations (fact-check registries, web searchers, LLMs) are injected
    as lightweight protocols so the pipeline stays 100% testable and vendor-agnostic.
    """

    def __init__(
        self,
        *,
        factcheck_provider: FactCheckProvider | None = None,
        web_search_providers: Sequence[WebSearchProvider] = (),
        stance_llm: StructuredLLMProvider | None = None,
        reasoning_llm: StructuredLLMProvider | None = None,
        trusted_domains: Sequence[str] = (),
        validate_urls: bool = False,
    ) -> None:
        self._factcheck = factcheck_provider
        self._web_search = list(web_search_providers)
        self._stance = StanceVerifier(stance_llm) if stance_llm is not None else None
        self._reasoning = ReasoningService(reasoning_llm) if reasoning_llm is not None else None
        self._trusted_domains = list(trusted_domains)
        self._validate_urls = validate_urls

    def select_cached_match(
        self,
        claim_text: str,
        candidates: Sequence[VerificationReport],
    ) -> VerificationReport | None:
        """Select the first semantically retrieved candidate that passes entity-conflict guards."""
        for candidate in candidates:
            if not claims_conflict(claim_text, candidate.claim):
                return candidate
        return None

    async def verify(
        self,
        claim_text: str,
        *,
        language: str = "en",
        extra_sources: Sequence[EvidenceSource] = (),
    ) -> VerificationReport:
        """Run the full verification workflow for a single news claim."""
        cleaned = claim_text.strip()
        entities = sorted(salient_entities(cleaned))
        queries = build_search_queries(cleaned, max_extra=1)

        factcheck_sources: list[EvidenceSource] = []
        if self._factcheck is not None:
            for query in queries:
                try:
                    hits = await self._factcheck.search_claims(query, language=language, limit=10)
                    factcheck_sources.extend(hits)
                except Exception:
                    logger.warning("factcheck_provider_failed query=%r", query, exc_info=True)

        web_sources: list[EvidenceSource] = []
        for provider in self._web_search:
            for query in queries:
                try:
                    hits = await provider.search(query, language=language, limit=5)
                    web_sources.extend(hits)
                except Exception:
                    logger.warning("web_search_provider_failed query=%r", query, exc_info=True)

        combined = dedupe_sources([*factcheck_sources, *web_sources, *extra_sources])

        if self._validate_urls and combined:
            combined = await resolve_and_validate_urls(combined, drop_homepages=True)

        combined, dropped_geo = prefilter_by_geography(cleaned, combined)
        combined = rank_by_trust(combined, self._trusted_domains)

        dropped_stance = 0
        if self._stance is not None and combined:
            combined, dropped_stance = await self._stance.verify(cleaned, combined)

        # Primary signal: authoritative fact-check review ratings.
        factcheck_only = [src for src in combined if src.origin == "factcheck"]
        verdict, summary = derive_verdict(factcheck_only)

        assessment = None
        if self._reasoning is not None:
            try:
                assessment = await self._reasoning.assess(cleaned, sources=combined)
            except Exception:
                logger.warning("reasoning_service_failed", exc_info=True)

        # Fallback: when fact-checkers have no consensus/coverage, use model reasoning
        # with explicit ungrounded disclosure if zero external sources back the verdict.
        if verdict is Verdict.unverifiable and assessment is not None:
            model_verdict = parse_reasoning_verdict(assessment.verdict)
            if model_verdict is not None and model_verdict is not Verdict.unverifiable:
                verdict = model_verdict
                rationale = assessment.verdict_rationale
                if combined:
                    summary = rationale or "Verdict derived from grounded reasoning over cited sources."
                else:
                    note = "Model analysis without verified external sources."
                    summary = f"{rationale} ({note})" if rationale else note

        return VerificationReport(
            claim=cleaned,
            language=language,
            verdict=verdict,
            summary=summary,
            grounded=bool(combined),
            entities=entities,
            queries_used=queries,
            sources=combined,
            assessment=assessment,
            dropped_by_geography=dropped_geo,
            dropped_by_stance=dropped_stance,
        )
