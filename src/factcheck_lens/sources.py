"""Source query expansion, deduplication, trust-tier ranking, and live URL validation."""

from __future__ import annotations

import asyncio
from typing import Iterable, Sequence
from urllib.parse import urlsplit

import httpx

from factcheck_lens.entity_guard import salient_entities
from factcheck_lens.models import EvidenceSource

# HTTP codes confirming a page exists even when the site gates automated clients.
_EXISTS_BUT_GATED = {401, 403, 405, 406, 429}
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}


def build_search_queries(claim_text: str, *, max_extra: int = 1) -> list[str]:
    """Expand a claim into its literal text plus an entity-focused query (zero LLM cost).

    Adding an entity-only query (e.g. ``"colombia pension reform"``) recovers articles
    missed by verbatim phrasing whenever at least two salient entities are present.
    """
    cleaned = claim_text.strip()
    queries = [cleaned]
    if max_extra <= 0 or not cleaned:
        return queries
    entities = sorted(salient_entities(cleaned))
    if len(entities) >= 2:
        entity_query = " ".join(entities)
        if entity_query and entity_query.lower() != cleaned.lower():
            queries.append(entity_query)
    return queries[: 1 + max_extra]


def domain_of(url: str | None) -> str | None:
    """Return normalized display domain (without ``www.``) or ``None`` if invalid."""
    if not url:
        return None
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return None
    return host.lower().removeprefix("www.") if host else None


def is_trusted(url: str | None, trusted_domains: Sequence[str]) -> bool:
    """Return True if ``url`` belongs to (or is a subdomain of) a trusted domain."""
    host = domain_of(url)
    if not host:
        return False
    normalized = [d.strip().lower().removeprefix("www.") for d in trusted_domains if d.strip()]
    return any(host == dom or host.endswith("." + dom) for dom in normalized)


def rank_by_trust(
    sources: Iterable[EvidenceSource],
    trusted_domains: Sequence[str],
) -> list[EvidenceSource]:
    """Stably prioritize trusted-domain sources while preserving upstream search ranking."""
    return sorted(
        sources,
        key=lambda src: 0 if is_trusted(src.url, trusted_domains) else 1,
    )


def dedupe_sources(sources: Iterable[EvidenceSource]) -> list[EvidenceSource]:
    """Deduplicate sources by normalized URL (or title when URL is missing), keeping first."""
    seen: set[str] = set()
    output: list[EvidenceSource] = []
    for src in sources:
        url_key = (src.url or "").strip().lower()
        title_key = "t:" + (src.title or "").strip().lower()
        key = url_key or title_key
        if key in ("", "t:") or key in seen:
            continue
        seen.add(key)
        output.append(src)
    return output


def is_homepage(url: str | None) -> bool:
    """Return True when a URL points only to a domain root with no article path or query."""
    if not url:
        return True
    try:
        parts = urlsplit(url)
    except ValueError:
        return True
    return not (parts.path or "").strip("/") and not parts.query


async def _resolve_single_url(client: httpx.AsyncClient, url: str) -> str | None:
    try:
        response = await client.get(url)
    except httpx.HTTPError:
        return None
    alive = response.status_code < 400 or response.status_code in _EXISTS_BUT_GATED
    return str(response.url) if alive else None


async def resolve_and_validate_urls(
    sources: Sequence[EvidenceSource],
    *,
    drop_homepages: bool = True,
    timeout_s: float = 6.0,
    client: httpx.AsyncClient | None = None,
) -> list[EvidenceSource]:
    """Verify source URLs over HTTP, resolve redirects, and populate publisher domains.

    Drops dead links (404/410/5xx/network errors) and optionally filters bare domain
    homepages so only concrete verifiable articles remain.
    """
    candidates = [src for src in sources if src.url]
    if not candidates:
        return []

    owns_client = client is None
    http = client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout_s,
        headers=_DEFAULT_HEADERS,
    )
    try:
        resolved = await asyncio.gather(*(_resolve_single_url(http, src.url or "") for src in candidates))
    finally:
        if owns_client:
            await http.aclose()

    validated: list[EvidenceSource] = []
    for src, final_url in zip(candidates, resolved):
        if final_url is None:
            continue
        if drop_homepages and is_homepage(final_url):
            continue
        publisher = src.publisher or domain_of(final_url)
        validated.append(src.model_copy(update={"url": final_url, "publisher": publisher}))
    return dedupe_sources(validated)
