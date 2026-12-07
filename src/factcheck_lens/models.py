"""Domain models and pluggable provider protocols for news and claim verification."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Verdict(str, Enum):
    """Canonical six-level truthfulness verdict scale."""

    true = "true"
    mostly_true = "mostly_true"
    mixed = "mixed"
    mostly_false = "mostly_false"
    false = "false"
    unverifiable = "unverifiable"


class Stance(str, Enum):
    """Relationship of an evidence source to a target claim."""

    supports = "supports"
    refutes = "refutes"
    context = "context"
    unrelated = "unrelated"


class EvidenceSource(BaseModel):
    """A single real-world fact-check review or web article supporting verification."""

    url: str | None = None
    title: str | None = None
    publisher: str | None = None
    snippet: str | None = None
    textual_rating: str | None = None
    stance: Stance | None = None
    review_date: str | None = None
    origin: Literal["factcheck", "websearch", "visual_context"] = "websearch"


class Fallacy(BaseModel):
    """A logical fallacy identified in the implicit structure of a claim."""

    name: str
    explanation: str


class ReasoningAssessment(BaseModel):
    """Structured argument decomposition, fallacy detection, and index-cited verdict.

    ``evidence_used`` contains 1-based indices referencing the numbered evidence list
    passed to the model so the model can never fabricate source URLs from memory.
    """

    premise_1: str | None = None
    premise_2: str | None = None
    conclusion: str | None = None
    fallacies: list[Fallacy] = Field(default_factory=list)
    verdict: str | None = None
    verdict_rationale: str | None = None
    evidence_used: list[int] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """Complete verification output for a news claim."""

    claim: str
    language: str = "en"
    verdict: Verdict = Verdict.unverifiable
    summary: str | None = None
    grounded: bool = False
    entities: list[str] = Field(default_factory=list)
    queries_used: list[str] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)
    assessment: ReasoningAssessment | None = None
    dropped_by_geography: int = 0
    dropped_by_stance: int = 0


@runtime_checkable
class FactCheckProvider(Protocol):
    """Port for external fact-check review registries (e.g., ClaimReview / Fact Check APIs)."""

    async def search_claims(
        self, query: str, *, language: str | None = None, limit: int = 10
    ) -> list[EvidenceSource]: ...


@runtime_checkable
class WebSearchProvider(Protocol):
    """Port for live web-search or grounded retrieval providers."""

    async def search(
        self, query: str, *, language: str | None = None, limit: int = 5
    ) -> list[EvidenceSource]: ...


@runtime_checkable
class StructuredLLMProvider(Protocol):
    """Port for any LLM client capable of returning JSON text for system + user prompts."""

    async def complete_json(self, system_prompt: str, user_prompt: str) -> str: ...
