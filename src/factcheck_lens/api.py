"""Standalone FastAPI microservice wrapper around ``VerificationPipeline``."""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from factcheck_lens.models import EvidenceSource, VerificationReport
from factcheck_lens.pipeline import VerificationPipeline


class VerifyRequest(BaseModel):
    """HTTP payload for submitting a news claim for verification."""

    claim: str = Field(min_length=4, max_length=2000)
    language: str = Field(default="en", min_length=2, max_length=10)
    extra_sources: list[EvidenceSource] = Field(default_factory=list)


def create_app(pipeline: VerificationPipeline | None = None) -> FastAPI:
    """Create a FastAPI application wired to the supplied ``VerificationPipeline``."""
    active_pipeline = pipeline or VerificationPipeline()
    app = FastAPI(
        title="factcheck-lens API",
        description=(
            "Evidence-grounded news & claim verification microservice with entity-conflict "
            "deduplication, geographic prefiltering, stance verification, and fallacy analysis."
        ),
        version="0.1.0",
    )

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "online", "service": "factcheck-lens", "version": app.version}

    @app.post("/v1/verify", response_model=VerificationReport, tags=["verification"])
    async def verify_claim(payload: VerifyRequest) -> VerificationReport:
        return await active_pipeline.verify(
            payload.claim,
            language=payload.language,
            extra_sources=payload.extra_sources,
        )

    return app
