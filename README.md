# Grounded Site Assistant

**A configuration-driven retrieval-augmented generation (RAG) assistant for any website.** It crawls a site, builds a hybrid (dense + BM25) knowledge base in Qdrant, and answers visitors' questions with cited sources through a streaming API and an embeddable widget. An admin dashboard covers evaluation, tracing and vector exploration.

[![CI](https://github.com/priyanshu0169/grounded-site-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/priyanshu0169/grounded-site-assistant/actions/workflows/ci.yml)

> **About this project.** Grounded Site Assistant is my personal project. I built it independently as a proof of concept, under the working name ImpelIQ, while working at Impelsys, for use with the company's public website. It is not an Impelsys product, and Impelsys does not own or endorse it. During development it was pointed only at publicly accessible websites. The site profiles, crawled content, evaluation data and vector stores from that work are not part of this repository: `config/site-profile.json` describes **Acme Learning**, a fictional company on a reserved `.example` domain, so the project runs and its tests pass without any real site data. The Python package and CLI are still called `shopsage` (see [Legacy identifiers](#legacy-identifiers)).

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Retrieval techniques](#retrieval-techniques)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Security and privacy](#security-and-privacy)
- [Known limitations](#known-limitations)
- [Legacy identifiers](#legacy-identifiers)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

## What it does

- **Crawls politely:** honours robots.txt, reads sitemaps, applies canonical-URL safety and include/exclude patterns, and builds navigation documents from site menus.
- **Snapshots every crawl** as dated, read-only markdown with a content-hash manifest. You can re-index without re-crawling, reproduce an evaluation on fixed content, or diff two crawls.
- **Ingests idempotently:** unchanged pages cost nothing to re-ingest, and changing a model or chunk setting re-processes everything through a pipeline signature. Pages removed from the site are pruned only after a clean crawl.
- **Answers with grounded citations:** query planning, hybrid search, reranking and a "don't know" floor. Sources are built from the exact chunks the model saw.
- **Streams answers** over Server-Sent Events to a dependency-free web-component widget, a legacy widget bundle and a WordPress plugin.
- **Measures itself:** retrieval metrics (MRR, nDCG, coverage, refusal accuracy), an LLM-as-a-judge for answers, saved runs, baselines and run-to-run comparison.
- **Admin dashboard** (Gradio, password-protected): chat playground with per-stage traces, evaluation runs and history, knowledge-base browser, and a 3D t-SNE/PCA vector explorer.

Everything site-specific lives in one JSON **site profile**: names, prompts, branding, what to crawl, content sections, product inventory and retrieval tuning. The code names no company.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (batch: shopsage ingest)"]
        direction LR
        Site[(Website)] --> Crawler["Crawler<br/>robots · sitemaps · canonical · nav"]
        Crawler -. "written alongside" .-> Snap[("data/snapshots<br/>dated markdown + manifest")]
        Crawler --> Skip{"Unchanged?<br/>content hash"}
        Skip -- changed --> Chunk["Chunk + LLM enrich<br/>structure-aware, headline/summary"]
        Chunk --> Embed["Embed<br/>dense + BM25 sparse"]
        Embed --> Q[("Qdrant<br/>site_id payload")]
        Crawler -. "after a clean crawl" .-> Prune["Prune pages removed from the site"]
        Prune --> Q
        Snap -. "shopsage index replays" .-> Chunk
    end

    subgraph Query["Question (per request)"]
        direction LR
        Ask["Question + history"] --> Plan["Plan<br/>rewrite · multi-query · type hints"]
        Plan --> Search["Hybrid search ×N<br/>RRF fusion"]
        Search --> Rerank["LLM rerank 0–10<br/>floor → no-answer"]
        Rerank --> Ctx["Diversify · recency · offerings<br/>optional compression<br/>numbered context"]
        Ctx --> Answer["Answer LLM<br/>streamed + citations"]
        Answer --> Hist[("History store<br/>PII redacted")]
    end

    Q --> Search
    Hist -. "history" .-> Ask
    Answer --> API["FastAPI<br/>/v1 chat · stream · config<br/>/health · /metrics"]
    API --> Widget["Web widget / WordPress"]
    API --> Admin["Gradio /admin<br/>(if ADMIN_ENABLED)"]
```

| Package | Responsibility |
| --- | --- |
| `scraper/` | Crawler: robots.txt, sitemaps, canonical safety, navigation documents, publication-date extraction |
| `ingestion/` | Chunking strategies (structural, contextual, LLM), BM25 encoder, idempotent pipeline, safe pruning, snapshots |
| `vector_store.py` | Every Qdrant call: hybrid search, site filter on reads, change detection |
| `rag/` | Query planner, retriever, reranker, compressor, recency, offerings, context builder, citations, traces, assistant, privacy |
| `conversation/` | History stores: in-memory, SQLite, Redis |
| `evaluation/` | Test data, metrics, LLM judge, test generation, run catalogue, baselines, comparison |
| `api/` | FastAPI app: `/v1` (widget contract), health, metrics, rate limits, error envelope |
| `ui/` | Gradio admin dashboard |
| `llm.py` | The only module that knows which LLM gateway is in use (LangChain, OpenAI-compatible) |
| `settings.py` / `site_profile.py` | Environment (secrets, infrastructure) versus site profile (behaviour) |

## Retrieval techniques

Query-time techniques are switched in `config/site-profile.json` → `retrieval` (`query_rewriting`, `multi_query`, `metadata_filtering`, `hybrid_search`, `reranking`, `context_compression`, `recency`) and can be toggled per run in the dashboard. Chunking is set in `ingestion` (`chunking_strategy`, `include_heading_path`) and the offering inventory in `content.offerings`. Each technique's value is measured on your content, not assumed.

| Technique | Module | What it fixes |
| --- | --- | --- |
| Contextual chunking | `ingestion/llm_chunking.py` | Structural chunks get an LLM-written headline and summary that place them in the page. A bio that never says "CFO" is still found for "Who is the CFO?". An LLM-boundary mode is checked against the source text and falls back if the model paraphrased. |
| Query rewriting | `rag/query_planner.py` | "And in healthcare?" becomes a standalone question using the conversation history. |
| Multi-query | `rag/query_planner.py` | Several phrasings, plus one query per part of a multi-part question. |
| Metadata filtering | `rag/query_planner.py`, `rag/retriever.py` | Content-type hints add an *extra* filtered search (a soft filter), so a wrong guess cannot hide the right page. |
| Hybrid search | `ingestion/sparse.py`, `vector_store.py` | Dense vectors for meaning, BM25 for exact terms (product names, acronyms), fused with reciprocal rank fusion. |
| LLM reranking | `rag/reranker.py` | Scores each candidate 0–10 against the question. If nothing clears the floor, the no-answer message is returned **without calling the answering model**. |
| Context compression | `rag/compressor.py` | Optional: keeps only the relevant sentences. |
| Hierarchical context | `ingestion/chunking.py`, `scraper/navigation.py` | Every chunk carries its `Page > Section > Subsection` trail. The crawler also builds one document per site-menu section, so a question asking for a complete list can retrieve the whole section. |
| Date-aware recency | `scraper/dates.py`, `rag/recency.py` | "Latest case studies" and "upcoming events" are ordered by trustworthy publication or event dates. Untrusted and malformed dates are recorded as such, never guessed. |
| Offering inventory | `rag/offerings.py` | A curated, evidence-quoted product inventory keeps a named product's defining excerpt in context and labels historical and renamed offerings. `shopsage check-offerings` verifies every quotation is still stored. |

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python 3.11+ (CI: 3.12), managed with [uv](https://docs.astral.sh/uv/) |
| LLM and embeddings | LangChain (`langchain-core`, `langchain-openai`) against any OpenAI-compatible gateway |
| Vector store | Qdrant: embedded on disk by default, or a server or Qdrant Cloud via `QDRANT_URL` |
| API | FastAPI, Uvicorn, Server-Sent Events, Prometheus metrics |
| Crawling | httpx, BeautifulSoup, lxml |
| Evaluation UI | Gradio, Plotly, scikit-learn (t-SNE/PCA), pandas |
| Conversation history | SQLite (default), Redis (optional, for several replicas) |
| Widget | Plain ES modules and a custom element; no build step, no runtime dependencies |
| Quality | pytest + pytest-asyncio, Ruff, Node's test runner, headless Chrome UI checks, GitHub Actions |

## Repository structure

```
.
├── src/shopsage/            application package (see the architecture table)
├── static/widget/           browser assets
│   ├── assistant/           visitor-assistant web component (ES modules)
│   └── shopsage(.min).js    legacy widget bundle (built output; its source is not in this repo)
├── integration/wordpress/   WordPress mu-plugin that embeds the assistant
├── config/site-profile.json fictional example site profile (Acme Learning)
├── evaluation/              README + example test-set format; real sets are git-ignored
├── tests/                   pytest suite + widget logic and browser tests
├── .env.example             every environment variable, documented
└── THIRD_PARTY_NOTICES.md   attribution for adapted course material
```

## Getting started

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/getting-started/installation/), and an API key for an OpenAI-compatible LLM and embedding endpoint. No Docker and no database server are needed.

```bash
uv sync                      # create .venv and install the locked dependencies
cp .env.example .env         # set LLM_API_KEY, EMBEDDING_API_KEY, models and base URLs
```

Point `config/site-profile.json` at your own website, or set `SITE_PROFILE_PATH` to a profile kept outside the repository. Then:

```bash
uv run shopsage preview --limit 3   # dry-run the crawl: what would be ingested?
uv run shopsage ingest              # crawl → snapshot → chunk → enrich → embed → store
uv run shopsage stats               # what the knowledge base holds
uv run shopsage ask "What do you offer?"
uv run shopsage serve               # API + admin UI on http://localhost:3100
```

Open http://localhost:3100/admin for the dashboard, and http://localhost:3100/docs for the interactive API docs.

Other commands: `crawl` (snapshot only, no LLM), `index` (rebuild Qdrant from a snapshot), `snapshots`, `export` (stored chunks as markdown), `visualize`, `evaluate`, `compare`, `baseline`, `check-tests`, `check-offerings`, `generate-tests`, `import-golden`. Run `uv run shopsage --help` for details.

> Embedded Qdrant allows one process at a time. Stop `serve` before `ingest`, `index`, `evaluate`, `export` or `stats`, or run Qdrant as a server and set `QDRANT_URL`.

Without uv: `python -m venv .venv`, activate it, run `pip install -e ".[redis]"`, then use the `shopsage` commands directly.

## Configuration

Two layers, kept apart on purpose:

- **Environment** (`.env`, see [.env.example](.env.example)): secrets and infrastructure. This covers the LLM, embedding and judge models and keys, Qdrant location, conversation store, CORS origins, proxy trust, rate limits, metrics token and admin credentials.
- **Site profile** (`config/site-profile.json`): behaviour. This covers identity and prompts, branding, crawl sources and patterns, content sections, the offering inventory, ingestion and retrieval settings, and feature flags.

The server refuses to start without `LLM_API_KEY` and `LLM_MODEL`, with metrics enabled and a `METRICS_TOKEN` shorter than 16 characters, or in production with the admin UI enabled and no password. Embedding dimensions are checked against the existing collection before any write.

## HTTP API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat` | `{message, conversationId?}` → `{conversationId, messageId, answer, sources, finishReason}` |
| `POST /v1/chat/stream` | SSE events `start`, `tool`, `delta`…, `done` or `error`, with a keepalive every 15 s |
| `GET /v1/config` | Widget configuration (names, copy, colours) |
| `GET /health`, `/health/ready`, `/health/info` | Liveness; readiness of Qdrant, the knowledge base and the history store; active profile |
| `GET /metrics` | Prometheus metrics (needs `METRICS_ENABLED` and a bearer `METRICS_TOKEN`) |
| `GET /widget/...` | Widget assets |
| `GET /admin` | Gradio dashboard (password-protected; mounted when `ADMIN_ENABLED`, the default) |
| `GET /docs` | OpenAPI docs |

Errors share one envelope, `{"error": {"code", "message", "requestId", "details"?}}`. Messages on 5xx errors are masked, and the cause is logged under the same `requestId`. `/v1` is rate-limited per client (429 with `RateLimit-*` and `Retry-After`). Concurrent streams are capped per client (429) and for the whole service (503). Request bodies are limited to 64 kB, and every response carries an `X-Request-Id`.

Embedding the visitor assistant on a website (the site's origin must be in `CORS_ALLOWED_ORIGINS`):

```html
<script type="module" src="https://<assistant-host>/widget/assistant/impelsys-assistant.js"></script>
```

## Evaluation

The loop is baseline → change → evaluate → compare. Test sets are specific to the site you ingest, so none ship with the code. See [evaluation/README.md](evaluation/README.md) to generate or import one.

```bash
uv run shopsage check-tests               # test set vs. knowledge base, no LLM: run first
uv run shopsage evaluate retrieval        # MRR, nDCG, keyword coverage, page hit rate, refusals, latency
uv run shopsage evaluate answers          # LLM judge: accuracy, completeness, relevance, groundedness
uv run shopsage compare retrieval         # newest run vs. baseline, with noise-aware deltas
uv run shopsage baseline retrieval        # accept the newest run as the baseline
uv run shopsage evaluate retrieval --min-pass-rate 80   # non-zero exit below the bar (retrieval only)
```

- **Retrieval metrics** are deterministic and need no LLM.
- **Answer metrics** use structured output from a judge model, which can be stronger than the answering model via `JUDGE_LLM_MODEL`. A pass requires accuracy ≥ 4 and groundedness ≥ 4.
- **Comparisons** warn when runs are not like for like (settings, models, test-set fingerprint, corpus size), and list the questions that newly pass or fail.

## Testing

```bash
uv run pytest -q                           # offline: fake LLM + embeddings, temporary Qdrant
uv run ruff check src tests
node --test tests/widget/logic.test.mjs    # widget logic
node tests/widget/browser/run.mjs          # headless Chrome, 7 viewports, mock API (needs Chrome)
```

Current results:
- **Python:** 451 passed and 3 skipped. The skipped tests inspect saved evaluation runs, which are not published.
- **Widget logic:** 50 tests passed.
- **Browser UI checks:** 216 passed.

No test calls a real model or the network.

GitHub Actions runs Ruff, the Python suite and the widget logic tests on every push and pull request. Dependabot proposes dependency updates.

## Deployment

- **Production settings:** `APP_ENV=production`, `LOG_FORMAT=json`, set `ADMIN_PASSWORD` and `METRICS_TOKEN`, restrict `CORS_ALLOWED_ORIGINS` to the website's origin, and set `TRUST_PROXY=true` behind a reverse proxy.
- **One instance:** embedded Qdrant with `CONVERSATION_STORE=sqlite`. Run `uv run shopsage serve --host 0.0.0.0` or `uvicorn shopsage.api.main:app`.
- **Several instances:** run Qdrant as a server (`QDRANT_URL`) and use `CONVERSATION_STORE=redis`. Rate-limit state is per process.
- **Refreshing content:** schedule `shopsage ingest` (cron or Task Scheduler). With embedded Qdrant, run `crawl` while serving, then stop briefly for `index`.
- **Backups:** keep `data/snapshots/` on backed-up storage. It lets you rebuild the vector store without depending on the website.

## Security and privacy

- Secrets only come from the environment. `.env`, runtime data, vector stores and evaluation outputs are git-ignored.
- Every stored point carries its `site_id`, and every search, count and listing requires one, so one site's assistant cannot answer from another site's content. Writes and deletes address points by ID.
- Emails, Luhn-valid card numbers and phone numbers are removed from stored conversation history. Log fields with secret-like names are masked, and model error text is length-bounded before logging.
- The widget renders answers as DOM nodes rather than through `innerHTML`.
- Admin UI password, metrics bearer token, CORS allow-list, per-client rate limits and stream caps.
- Prices in retrieved text are replaced with "[price not shown]" before they reach the model, so it cannot quote or compute them.

## Known limitations

- Commerce tools (product search, comparison, cart, order tracking) from the Node.js original were not ported. Their feature flags are accepted so older profiles still load.
- The legacy widget bundle in `static/widget/` is built output. Its source is not part of this repository.
- Embedded Qdrant is single-process (see above). Rate limiting is per process.
- A few widget and plugin identifiers keep legacy names for compatibility (see [Legacy identifiers](#legacy-identifiers)).
- No Dockerfile is provided. The project is designed to run without Docker.

## Legacy identifiers

These names come from the proof-of-concept deployment and from the project's earlier working name. They do not indicate ownership or endorsement by any company. The widget and plugin names are kept because existing embeds, WordPress installs and visitors' saved conversations depend on them. The package name is kept because every import, the CLI, the test suite and the deployment commands use it. They are names only and carry no site-specific behaviour or data.

| Identifier | Where | What depends on it |
| --- | --- | --- |
| `static/widget/assistant/impelsys-assistant.js` | Widget entry module | The `<script>` URL in existing embeds |
| `<impelsys-assistant>` / `ImpelsysAssistant` | Custom element tag and class (`element.js`) | Markup in existing pages |
| `impelsys-assistant:v1` | `localStorage` key (`session.js`) | Visitors' restored conversations |
| `integration/wordpress/impelsys-assistant.php` | WordPress mu-plugin file | Existing plugin installs |
| `IMPELSYS_ASSISTANT_BACKEND`, `IMPELSYS_ASSISTANT_HANDLE`, `impelsys_assistant_*` | WordPress constants and functions | `wp-config.php` settings on existing sites |
| `shopsage` | Python package, CLI command, `uvicorn shopsage.api.main:app` | Imports, scripts, scheduled `shopsage ingest` jobs |
| `static/widget/shopsage(.min).js` | Legacy widget bundle | Pages that still embed the older widget |

A rename to neutral names is planned as one change, with a migration note.

## Roadmap

- Rename the legacy identifiers above to neutral names, with compatibility aliases and a migration note for existing embeds.
- Package a container image and a reference deployment.
- Continuous evaluation in CI against a small public demo site.
- Pluggable retrieval sources beyond websites (documents, help-desk exports).

## Acknowledgements

The evaluation approach and parts of the LLM-chunking prompt were adapted from Ed Donner's *LLM Engineering* course materials (MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

No license is granted for this repository's own code. It is published for portfolio and review purposes.
