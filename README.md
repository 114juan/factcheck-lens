# factcheck-lens

`v0.1.0` · `Python 3.10+` · `FastAPI + Pydantic` · `MIT`

Python + FastAPI pipeline for checking news claims against live web sources. Bring your own search API, ClaimReview client, and LLM behind simple Python protocols.

Built to fix common RAG fact-checking bugs: country swaps in embedding search (`Colombia` vs. `Chile`), dead or redirected URLs, and LLMs citing links that do not exist.

## Flow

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

## Modules

| Module | What it solves |
| --- | --- |
| `factcheck_lens.entity_guard` | Stops embedding-similarity collisions like *"In Colombia voting is voluntary"* matching *"In Chile voting is voluntary"* by checking named-entity overlap (EN/ES geographic gazetteer + proper nouns). |
| `factcheck_lens.sources` | Zero-LLM query expansion, URL deduplication, trust-tier ranking, and async `httpx` redirect resolution that drops dead `404`/`5xx` links and bare homepages while keeping bot-gated `403`/`429` newsrooms. |
| `factcheck_lens.stance` | Two-stage filtering: zero-cost geographic prefilter (immune to Title-Case headline noise) plus batched LLM stance tagging (`supports`, `refutes`, `context`, `unrelated`) that falls back safely if the LLM provider times out. |
| `factcheck_lens.verdict` | Ordered bilingual (EN/ES) rating mapper (`"mostly false"` / `"mayormente falso"` checked before `"false"` / `"falso"`) and majority-vote verdicting with ties mapped to `mixed`. |
| `factcheck_lens.reasoning` | Breaks claims into `premise_1`, `premise_2`, `conclusion`, and `fallacies`, forcing the model to cite evidence strictly by 1-based integer index (`evidence_used: [1, 3]`) so it cannot invent URLs. |
| `factcheck_lens.api` | FastAPI app (`GET /health`, `POST /v1/verify`) with Pydantic validation and OpenAPI docs. |

## Install

```bash
pip install -e ".[dev,server]"
```

## Usage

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

### Entity-Conflict Guard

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

## Limitations

- Output accuracy depends heavily on the search and ClaimReview providers you plug in.
- The built-in geographic gazetteer covers major countries and demonyms, not every local town or regional alias.
- Live HTTP URL resolution (`validate_urls=True`) adds network latency unless cached upstream or turned off for offline runs.

## Tests

```bash
pytest -v
```

Unit and FastAPI tests mock HTTP transport and model providers so the suite runs offline in under one second.

## License

MIT. See [LICENSE](LICENSE).
