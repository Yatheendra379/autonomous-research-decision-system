# Autonomous Research & Decision System

**Public walkthrough:** https://research-decision-y379.web.app

**Source:** https://github.com/Yatheendra379/autonomous-research-decision-system

The Firebase site is a static walkthrough of recorded live results; new research and reviewer approval run locally. No local server is exposed. See [SECURITY.md](SECURITY.md) and the [Loom narration](docs/LOOM-SCRIPT.txt).

A runnable evidence-first reference implementation with four specialized agents: Researcher plans bounded searches, Analyst selects evidence, Critic rejects weak claims, and Report Generator orders verified claims. Uses local open-weight Llama models through Ollama, with no commercial model API dependency.

## Start

Python 3.10+ recommended (tested locally with the available Python version).

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit the two independent keys before use.
set -a
source .env
set +a
# Install Ollama separately, start it, then pull:
ollama pull llama3.2:3b
ollama pull llama3.2:1b
ollama pull nomic-embed-text
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000 for the research desk or /docs for the OpenAPI interface. Enter API_KEY in the desk. Upload evidence before researching, or configure SEARXNG_URL for a SearXNG instance with JSON search enabled. EXTERNAL_API_URL is an optional trusted GET endpoint accepting `q` and returning JSON. External web results use attributed search snippets; the service does not crawl arbitrary URLs.

Without Ollama, run `DEMO_MODE=1 uvicorn app.main:app --port 8000`. Demo mode uses deterministic hashed vectors and extractive quotes, explicitly labeled in every report. It does not simulate an LLM or prove live inference performance.

## API example

```sh
curl -H "X-API-Key: $API_KEY" -F file=@evidence.pdf http://localhost:8000/documents
curl -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"What does the evidence say about solar energy?","session_id":"study-1","high_impact":true}' \
  http://localhost:8000/research
curl -H "X-Reviewer-Key: $REVIEWER_KEY" -H 'Content-Type: application/json' \
  -d '{"actor":"reviewer@example.com","decision":"approved"}' \
  http://localhost:8000/reports/REPORT_ID/approval
```

High-impact requests return `pending_approval`; they never execute a real-world action. A separate reviewer key is mandatory to approve/reject. Each approval is persisted in an audit table. A conservative keyword heuristic supplements the explicit high-impact flag but cannot identify every high-impact request; callers must set the flag correctly. API credentials represent a single trusted workspace, not separate tenants. Do not expose this shared workspace publicly without tenant isolation and an identity provider.

## Retrieval, memory, and guardrails

PDF, DOCX (including tables), HTML, JSON, Markdown, text, CSV, and TSV ingestion. Documents are split into 450-word overlapping chunks and embedded in batches. Scanned PDFs need upstream OCR. The 20 MB upload limit and 10,000-chunk retrieval cap bound this reference implementation; larger corpora need a dedicated index.

Retrieval fuses BM25 and neural cosine ranks using reciprocal-rank fusion, then reranks 24 candidates by query coverage. Reranking is a transparent lexical second stage, not a neural cross-encoder. Embedding failures fall back to lexical retrieval. Documents should be reindexed when changing embedding models or demo mode. Local SQLite WAL stores chunks, vectors, report history, session questions, and approval audits. Past questions provide planning context; old reports are never treated as current evidence.

The Researcher produces a validated search plan; the orchestrator invokes the allowlisted document_search, web_search, and external_api functions concurrently. Model responses cannot select arbitrary network addresses or execute code. Evidence is untrusted input. The Analyst proposes exact quotations and evidence IDs. A deterministic gate discards invented IDs, unsupported text, and paraphrases; the Critic can further reject claims. Report Generator can order approved evidence only. This deliberately conservative design sacrifices narrative synthesis to prevent new unsupported factual prose. Recommendations are fixed review guidance, not autonomous high-impact advice.

Reports include quoted claims, source metadata, retrieval scores, limitations, citation validity, relevance, evidence count, and per-step model latency/token/failure traces. These evaluation signals measure support and coverage, not independent factual truth. Critic-based source reliability is fallible; URLs and source titles are retained for human inspection. /metrics exposes process-level counters; traces are durable inside reports. Production distributed metrics/tracing, source-authority scoring, calibrated entailment evaluation, and a benchmark corpus remain extensions.

## Latency and scaling

The complete agent pipeline (including semaphore queue time) has a 28-second cancellation deadline, leaving headroom for persistence and HTTP serialization. Timeout/model failure returns no claims or recommendation. Models get bounded attempts and a fallback model within the shared deadline. Tool HTTP calls are bounded; tools fail independently. Document ingestion is outside the research latency budget.

**A 30-second successful research SLA is not guaranteed on arbitrary hardware.** Preload small quantized Llama models, use GPU inference and a preindexed corpus, and benchmark the intended concurrency. Under overload the system may return a timed_out status. Slow storage/serialization can exceed the response budget. Inference cold starts and retries consume the shared budget.

Async FastAPI supports concurrent requests with configurable per-process admission. For a single host, run multiple Uvicorn workers with a shared local SQLite file. SQLite is a reference store, not a horizontally distributed vector service: for multi-host deployment replace it with Postgres/pgvector or a vector database, centralize admission/metrics, and add a reverse proxy with authentication/rate limits. Shared Ollama capacity must also scale.

## Tests

```sh
pytest -q
```

Tests cover citation grounding, abstention, hallucinated citations, model failure, persistent memory, concurrent requests, approval transitions, and long-document overlap. They run offline. Live Ollama, configured search/API integrations, GPU latency, and large-corpus quality require environment-specific integration testing.

## References

- Ollama chat/embedding API: https://github.com/ollama/ollama/blob/main/docs/api.md
- FastAPI async concurrency: https://fastapi.tiangolo.com/async/

## Local launcher and live integrations

Run `./start.sh` from the project folder. It creates `.env` with independent randomly generated API/reviewer keys on first launch, loads the configuration, and starts http://localhost:8000. Read API_KEY from `.env` to use the desk. Keep REVIEWER_KEY separate. The launcher binds only to localhost.

With no custom endpoints configured, live mode now searches Wikipedia introductory extracts and Crossref scholarly abstracts by default. Crossref results without abstracts are excluded. Set `ENABLE_WEB=0` for local-document-only research. Demo mode never calls public sources. Endpoint failures are retried and recorded; public service availability is outside the application's control. Configuring SEARXNG_URL or EXTERNAL_API_URL overrides the corresponding built-in provider.

All four Llama agents now use schema-constrained JSON. The Analyst selects excerpt IDs, and the application copies the exact excerpt from stored evidence, avoiding model transcription errors. The Critic returns source reliability assessments with reasons; these are explicitly labeled model assessments, not verified source truth. Tool traces now include latency and result counts.

## Live validation on December 9, 2026

Validated on this Mac using installed llama3.2:3b and nomic-embed-text (no demo model):

| Check | Result |
|---|---|
| Upload and neural embedding | Passed |
| No-evidence abstention | Passed, 204 ms |
| Local + Wikipedia + Crossref research | Passed, 14,542 ms, 8 sources, 3 verified excerpts |
| Two concurrent local research requests | Passed, 2,957 / 3,085 ms |
| Separate reviewer authorization | Passed |
| Pending → approved transition and duplicate rejection | Passed |

These measurements are specific smoke tests, not a general latency guarantee or a factuality benchmark. Search results, model scheduling, and cold starts vary. The default 4-request admission limit is not a demonstrated four-user performance SLA. A live tool/model retry occurred and was visible in telemetry. The browser desk includes readable evidence, source links, raw traces, and approval/rejection controls.

Repeat live acceptance checks with `.venv/bin/python scripts/validate_live.py`. This uses an isolated validation database and temporary test credentials in its own process, not the running server's configuration. Reports and results are written under `data/validation/`. The offline regression suite now contains 14 tests, including bounded timeout cancellation, model fallback, document parsing, unknown excerpt rejection, and external relevance filtering.

## Publish the walkthrough

Firebase Hosting publishes only `public/`, containing the static interface and sanitized recorded results. `.env`, application databases, uploads, virtual environments, and model files are never deployed.

```sh
firebase login
firebase deploy --only hosting --project research-decision-y379
```

Use your own Firebase project ID when reproducing this project under a different account. The Firebase configuration does not deploy Python or Ollama. Fully hosted live inference requires separately provisioned server/model infrastructure.
