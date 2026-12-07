"""Integration tests for VerificationPipeline and the FastAPI /v1/verify endpoint."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from factcheck_lens.api import create_app
from factcheck_lens.models import EvidenceSource, Verdict, VerificationReport
from factcheck_lens.pipeline import VerificationPipeline


class StubFactCheck:
    def __init__(self, items: list[EvidenceSource]):
        self.items = items

    async def search_claims(self, query: str, *, language=None, limit: int = 10):
        return list(self.items)


class StubWebSearch:
    def __init__(self, items: list[EvidenceSource]):
        self.items = items

    async def search(self, query: str, *, language=None, limit: int = 5):
        return list(self.items)


class StubLLM:
    def __init__(self, payload: str):
        self.payload = payload

    async def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.payload


def test_pipeline_end_to_end_with_factcheck_primary_and_stance():
    factcheck = StubFactCheck(
        [
            EvidenceSource(
                url="https://colombiacheck.com/chequeos/voto",
                publisher="ColombiaCheck",
                title="En Colombia el voto no es obligatorio",
                textual_rating="Verdadero",
                origin="factcheck",
            )
        ]
    )
    web = StubWebSearch(
        [
            EvidenceSource(
                url="https://news.example/chile-voting",
                title="Voting law in Chile",
                snippet="Chile reinstated mandatory voting.",
                origin="websearch",
            ),
            EvidenceSource(
                url="https://reuters.com/colombia-vote",
                title="Colombia election rules",
                snippet="Voting remains voluntary in Colombia.",
                origin="websearch",
            ),
        ]
    )
    stance_llm = StubLLM('{"1": "supports", "2": "supports"}')
    reasoning_llm = StubLLM(
        '{"premise_1": "Constitution Art. 258", "conclusion": "Voting is voluntary.", '
        '"fallacies": [], "verdict": "true", "verdict_rationale": "Confirmed by [1].", "evidence_used": [1]}'
    )

    pipeline = VerificationPipeline(
        factcheck_provider=factcheck,
        web_search_providers=[web],
        stance_llm=stance_llm,
        reasoning_llm=reasoning_llm,
        trusted_domains=["colombiacheck.com", "reuters.com"],
    )
    report = asyncio.run(pipeline.verify("En Colombia el voto no es obligatorio", language="es"))
    assert report.verdict is Verdict.true
    assert report.grounded is True
    assert report.dropped_by_geography == 1
    assert len(report.sources) == 2
    assert report.assessment is not None
    assert report.assessment.evidence_used == [1]


def test_pipeline_ungrounded_reasoning_fallback_discloses_no_sources():
    reasoning_llm = StubLLM(
        '{"verdict": "false", "verdict_rationale": "Contradicts basic physics.", '
        '"fallacies": [], "evidence_used": []}'
    )
    pipeline = VerificationPipeline(reasoning_llm=reasoning_llm)
    report = asyncio.run(pipeline.verify("Water boils at 10 degrees Celsius at sea level"))
    assert report.verdict is Verdict.false
    assert report.grounded is False
    assert report.summary is not None and "without verified external sources" in report.summary


def test_pipeline_cached_match_respects_entity_guard():
    pipeline = VerificationPipeline()
    cached = [
        VerificationReport(claim="In Chile voting is mandatory", verdict=Verdict.true),
        VerificationReport(claim="In Colombia voting is not mandatory", verdict=Verdict.true),
    ]
    match = pipeline.select_cached_match("Voting in Colombia is voluntary", cached)
    assert match is not None
    assert "Colombia" in match.claim


def test_fastapi_endpoints():
    factcheck = StubFactCheck(
        [
            EvidenceSource(
                url="https://reuters.com/fact-check/item-1",
                publisher="Reuters",
                title="Fact Check: Claim debunked",
                textual_rating="False",
                origin="factcheck",
            )
        ]
    )
    app = create_app(VerificationPipeline(factcheck_provider=factcheck))
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["service"] == "factcheck-lens"

    res = client.post("/v1/verify", json={"claim": "Viral claim about taxes", "language": "en"})
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] == "false"
    assert body["grounded"] is True
