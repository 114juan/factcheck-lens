"""factcheck-lens: Evidence-grounded news & claim verification engine."""

from factcheck_lens.api import create_app
from factcheck_lens.entity_guard import claims_conflict, gazetteer_entities, salient_entities
from factcheck_lens.models import (
    EvidenceSource,
    FactCheckProvider,
    Fallacy,
    ReasoningAssessment,
    Stance,
    StructuredLLMProvider,
    Verdict,
    VerificationReport,
    WebSearchProvider,
)
from factcheck_lens.pipeline import VerificationPipeline
from factcheck_lens.reasoning import ReasoningService, format_numbered_evidence
from factcheck_lens.sources import (
    build_search_queries,
    dedupe_sources,
    domain_of,
    is_homepage,
    is_trusted,
    rank_by_trust,
    resolve_and_validate_urls,
)
from factcheck_lens.stance import StanceVerifier, parse_lenient_json, prefilter_by_geography
from factcheck_lens.verdict import classify_rating, derive_verdict, parse_reasoning_verdict

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "EvidenceSource",
    "FactCheckProvider",
    "Fallacy",
    "ReasoningAssessment",
    "ReasoningService",
    "Stance",
    "StanceVerifier",
    "StructuredLLMProvider",
    "Verdict",
    "VerificationPipeline",
    "VerificationReport",
    "WebSearchProvider",
    "build_search_queries",
    "claims_conflict",
    "classify_rating",
    "create_app",
    "dedupe_sources",
    "derive_verdict",
    "domain_of",
    "format_numbered_evidence",
    "gazetteer_entities",
    "is_homepage",
    "is_trusted",
    "parse_lenient_json",
    "parse_reasoning_verdict",
    "prefilter_by_geography",
    "rank_by_trust",
    "resolve_and_validate_urls",
    "salient_entities",
]
