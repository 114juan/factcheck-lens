"""Unit tests for query expansion, trust ranking, URL validation, and stance verification."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from factcheck_lens.models import EvidenceSource, Stance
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


def test_query_expansion_and_trust_ranking():
    queries = build_search_queries("NASA confirmed water ice on Mars")
    assert len(queries) == 2
    assert queries[0] == "NASA confirmed water ice on Mars"
    assert "mars" in queries[1] and "nasa" in queries[1]

    assert domain_of("https://www.reuters.com/world/story-1") == "reuters.com"
    assert is_trusted("https://news.bbc.co.uk/article", ["bbc.co.uk"]) is True
    assert is_homepage("https://reuters.com/") is True
    assert is_homepage("https://reuters.com/world/story-1") is False

    ranked = rank_by_trust(
        [
            EvidenceSource(url="https://randomblog.example/a", title="Blog"),
            EvidenceSource(url="https://www.reuters.com/world/a", title="Reuters"),
        ],
        trusted_domains=["reuters.com"],
    )
    assert ranked[0].title == "Reuters"


def test_dedupe_sources():
    deduped = dedupe_sources(
        [
            EvidenceSource(url="https://reuters.com/a", title="First"),
            EvidenceSource(url="https://REUTERS.COM/a", title="Duplicate"),
            EvidenceSource(url="https://apnews.com/b", title="Second"),
        ]
    )
    assert [s.title for s in deduped] == ["First", "Second"]


def test_resolve_and_validate_urls_handles_redirects_404_403_and_homepages():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "redirect.example" in url:
            return httpx.Response(302, headers={"Location": "https://reuters.com/article/verified"})
        if "reuters.com/article/verified" in url:
            return httpx.Response(200, text="ok")
        if "paywalled.example" in url:
            return httpx.Response(403, text="bot gated")
        if "homepage.example" in url:
            return httpx.Response(200, text="home")
        return httpx.Response(404, text="missing")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=True,
        ) as client:
            return await resolve_and_validate_urls(
                [
                    EvidenceSource(url="https://redirect.example/go", title="Redirected"),
                    EvidenceSource(url="https://paywalled.example/news/1", title="Gated"),
                    EvidenceSource(url="https://homepage.example/", title="Home"),
                    EvidenceSource(url="https://dead.example/404", title="Dead"),
                ],
                drop_homepages=True,
                client=client,
            )

    validated = asyncio.run(run())
    assert [s.title for s in validated] == ["Redirected", "Gated"]
    assert validated[0].url == "https://reuters.com/article/verified"
    assert validated[0].publisher == "reuters.com"


def test_prefilter_by_geography():
    sources = [
        EvidenceSource(title="Voting rules in Colombia explained", snippet="Colombia constitution."),
        EvidenceSource(title="Voting rules in Chile explained", snippet="Chile senate debate."),
        EvidenceSource(title="Global voter turnout trends", snippet="International study."),
    ]
    kept, dropped = prefilter_by_geography("In Colombia voting is not mandatory", sources)
    assert dropped == 1
    assert len(kept) == 2


def test_stance_verifier_annotates_and_degrades_safely():
    class StubStanceLLM:
        def __init__(self, output: str, fail: bool = False):
            self.output = output
            self.fail = fail

        async def complete_json(self, system_prompt: str, user_prompt: str) -> str:
            if self.fail:
                raise RuntimeError("upstream timeout")
            return self.output

    sources = [
        EvidenceSource(url="https://a.example/1", title="Official confirmation"),
        EvidenceSource(url="https://b.example/2", title="Unrelated recipe"),
        EvidenceSource(url="https://c.example/3", title="Fact check debunk"),
    ]

    verifier = StanceVerifier(StubStanceLLM('```json\n{"1": "supports", "2": "unrelated", "3": "refutes"}\n```'))
    kept, dropped = asyncio.run(verifier.verify("Claim text", sources))
    assert dropped == 1
    assert [s.stance for s in kept] == [Stance.supports, Stance.refutes]

    # Graceful fallback on transient LLM outage
    failing_verifier = StanceVerifier(StubStanceLLM("", fail=True))
    kept_fb, dropped_fb = asyncio.run(failing_verifier.verify("Claim text", sources))
    assert dropped_fb == 0
    assert len(kept_fb) == 3

    assert parse_lenient_json('Here is JSON: {"ok": true} thanks') == {"ok": True}
    with pytest.raises(ValueError):
        parse_lenient_json("not json at all")
