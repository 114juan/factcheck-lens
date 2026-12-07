# factcheck-lens

`v0.1.0` · `Python 3.10+` · `FastAPI + Pydantic` · `MIT License`

**Evidence-grounded news & claim verification engine featuring entity-conflict deduplication, bilingual verdict aggregation, live URL resolution, two-stage stance verification, and index-cited logical fallacy analysis.**

Designed as a clean, vendor-agnostic core extracted from production civic fact-checking architecture: swap any ClaimReview registry, web search provider, or LLM behind minimal Python protocols without leaking infrastructure into domain logic.

---

## Architecture

```mermaid
flowchart LR
    Claim["Incoming News Claim"] --> Guard["entity_guard<br/>Entity-Conflict Dedup<br/>(Stops Country/Person Swaps)"]
    Guard --> Queries["sources.build_search_queries<br/>Literal + Salient Entities"]
    Queries --> Retrieve["Pluggable Retrieval<br/>FactCheckProvider<br/>+ WebSearchProvider"]
    Retrieve --> Filter["URL Resolution +<br/>Geographic Prefilter +<br/>Trust-Tier Ranking"]
    Filter --> Stance["StanceVerifier (Batch NLI)<br/>supports / refutes / context<br/>(drops unrelated)"]
    Stance --> Verdict["verdict.derive_verdict<br/>Bilingual Majority Vote"]
    Stance --> Reason["ReasoningService<br/>Premises + Fallacies<br/>+ Index-Cited Evidence [n]"]
    Verdict --> Report["VerificationReport<br/>(grounded + auditable)"]
    Reason --> Report
```

## Core Engineering Highlights

| Module | What it solves |
| --- | --- |
| `factcheck_lens.entity_guard` | Prevents embedding-similarity false positives where *"In Colombia voting is voluntary"* collides with *"In Chile voting is voluntary"* by requiring named-entity compatibility (EN/ES geographic gazetteer + proper nouns). |
| `factcheck_lens.sources` | Zero-LLM query expansion, URL deduplication, stable trust-tier ranking, and async `httpx` redirect resolution that filters dead `404`/`5xx` links and bare homepages while respecting bot-gated `403`/`429` newsrooms. |
| `factcheck_lens.stance` | Two-stage evidence filtering: zero-cost geographic prefilter (immune to Title-Case headline noise) followed by batched LLM stance classification (`supports`, `refutes`, `context`, `unrelated`) with graceful outage degradation. |
| `factcheck_lens.verdict` | Ordered bilingual (EN/ES) fact-checker rating classifier (`"mostly false"` / `"mayormente falso"` evaluated before `"false"` / `"falso"`) + majority-vote verdict aggregation with tie -> `mixed` handling. |
| `factcheck_lens.reasoning` | Decomposes claims into `premise_1`, `premise_2`, `conclusion`, and `fallacies`, forcing the model to cite evidence strictly by 1-based integer indices (`evidence_used: [1, 3]`) so URLs can never be fabricated. |
| `factcheck_lens.api` | Ready-to-mount FastAPI app (`GET /health`, `POST /v1/verify`) with Pydantic validation and full OpenAPI docs. |

---

## Installation

```bash
pip install -e ".[dev,server]"
```

## Quickstart

### Python Pipeline

```python
import asyncio
from factcheck_lens import EvidenceSource, VerificationPipeline

pipeline = VerificationPipeline(
    factcheck_provider=my_factcheck_client,
    web_search_providers=[my_search_client],
    stance_llm=my_fast_llm,
    reasoning_llm=my_reasoning_llm,
    trusted_domains=["reuters.com", "apnews.com", "colombiacheck.com"],
    validate_urls=True,
)

report = asyncio.run(
    pipeline.verify("En Colombia el voto no es obligatorio", language="es")
)
print(report.verdict, report.grounded, report.summary)
```

### Entity-Conflict Deduplication Guard

```python
from factcheck_lens import claims_conflict

assert claims_conflict(
    "En Colombia el voto es un derecho y no es obligatorio",
    "En Chile el voto es un derecho y no es obligatorio",
) is True
```

### FastAPI Service

```python
from factcheck_lens import VerificationPipeline, create_app

app = create_app(VerificationPipeline())
# Run with: uvicorn my_module:app --reload
```

---

## Running Tests

```bash
pytest -v
```

All unit and FastAPI integration tests mock HTTP transport and model providers so the suite runs offline in under one second.

## License

MIT — see [LICENSE](LICENSE).
