# InsureAssist – Production GenAI Chatbot: Full Build & Deploy Plan (₹0)

Nov 24, 2026

## Overview

**InsureAssist** is a production-grade chatbot that answers questions about insurance policies with clause-level citations and triages claims. It takes about 6 weeks of evenings and costs ₹0. Claude writes most of the code; this plan makes sure you understand every part well.

**What the chatbot does**

- **Policy Q&A with citations.** Upload policy PDFs; ask "Is hospitalisation abroad covered?"; get an answer that quotes the exact clause and page.
- **Structured extraction.** Pull policy number, sum insured, exclusions and waiting periods into JSON stored in Postgres.
- **Claims triage agent.** User describes an incident; the agent checks it against the policy with tools and returns *likely covered / not covered / needs review* with reasoning.
- **Chat UI.** A simple web chat with streaming answers and clickable citations.

**Why this project:** it combines FastAPI, Postgres, Redis, Celery and Docker. What makes it production-grade is the engineering around the LLM: async ingestion, caching, evals, observability, guardrails, CI/CD.

**Ground rule:** use only **public** policy documents (insurer websites, IRDAI). Never use confidential or client data.

## Architecture

Everything runs as Docker containers on one machine. FastAPI is the only entry point. Slow work (PDF ingestion) happens in a background worker, and every answer is built from clauses retrieved from Postgres.

&#91;embedded content: InsureAssist architecture · 8 containers on one VM\]

**Upload flow:** UI → FastAPI saves the PDF and puts a job on the Redis queue → Celery worker parses, chunks, embeds → rows and vectors land in Postgres → status becomes `ready`.

**Chat flow:** UI → FastAPI checks auth, guardrails and the semantic cache → on a miss, hybrid search in Postgres finds the top clauses → the reranker keeps the best 5 → LiteLLM sends prompt + clauses to Gemini (or Groq if Gemini fails) → tokens stream back to the UI with citations → the whole request is traced in Langfuse.

## Free tech stack

Every layer below has a free option that is enough for a portfolio project. Free-tier limits change often, so check each provider's limits page when signing up.

| Layer | Tool | Why this one | Free limit (Nov 2026) |
| --- | --- | --- | --- |
| API | FastAPI + Uvicorn | Async, streaming (SSE), auto docs; familiar and well documented | Open source |
| Chat UI | Streamlit (or a small React page) | A working chat UI in \~100 lines; focus stays on the backend | Open source |
| LLM gateway | LiteLLM | One API for all providers; automatic fallback when one rate-limits | Open source |
| Primary LLM | Gemini Flash (Google AI Studio) | Free, no billing, strong with long documents and JSON | Free tier, per-model daily limits |
| Fallback LLM | Groq – GPT-OSS 120B | Very fast; good for the agent loop | \~1K requests/day, 200K tokens/day |
| Eval LLM | Cerebras or Gemini Flash-Lite | High daily volume for repeated eval runs | \~1M tokens/day (Cerebras) |
| Last-resort LLM | OpenRouter :free models | Extra fallback when Gemini and Groq are rate-limited | \~50 requests/day |
| Embeddings | sentence-transformers `bge-small-en-v1.5` | Runs on CPU, no API, no limits | Free |
| Database + vectors | PostgreSQL 16 + pgvector | One DB for app data and vectors | Self-hosted, or Neon free (1 GB) |
| Cache + broker | Redis | Semantic cache, chat memory, rate limits, Celery broker | Self-hosted |
| Background jobs | Celery | PDF ingestion off the request path | Open source |
| PDF parsing | PyMuPDF (`pymupdf4llm`) | Fast, keeps page numbers for citations | Open source |
| Observability | Langfuse (self-hosted) | Traces every LLM call: prompt, tokens, latency | Free self-hosted |
| Evals | Ragas or DeepEval + pytest | Scores faithfulness and relevancy in CI | Open source |
| CI/CD | GitHub Actions | Lint, test, eval, build, deploy | Free for public repos |
| Hosting | Oracle Cloud Always Free ARM VM + Docker Compose | Runs everything on one always-on box | Always Free (capacity varies) |
| Fallback hosting | Render (API) + Neon (DB) + Upstash (Redis) | Zero server admin | Free; Render sleeps after 15 min |
| HTTPS + domain | Caddy + DuckDNS subdomain | Automatic TLS certificates | Free |

The Google AI Pro subscription adds $10/month of Google Cloud credits usable for the Gemini API, a safety net if free limits run out during eval runs.

## Concepts to understand before building

If you can explain these ten ideas in your own words, the code Claude writes will make sense. Spend Week 0 on them. Each one maps to a specific file in the repo.

1. **LLM call basics.** A model takes messages (system, user, assistant) and returns text. Cost and limits are counted in tokens (\~4 characters each). Temperature controls randomness; use 0–0.2 for factual answers. *File:* `app/llm/gateway.py`
2. **Why RAG.** The model doesn't know a given policy and will invent answers. RAG = find the relevant clauses first, put them in the prompt, and tell the model to answer only from them. *File:* `app/rag/pipeline.py`
3. **Embeddings.** A model turns text into a vector of numbers (384 numbers for bge-small). Similar meaning → vectors close together. "Hospitalisation abroad" lands near "treatment outside India" even with no shared words. *File:* `app/rag/embeddings.py`
4. **Chunking.** PDFs are split into pieces of \~500–800 tokens with \~100 tokens of overlap, keeping page number and section heading as metadata. Too big = noisy retrieval; too small = lost context. Policy docs chunk best along clause headings. *File:* `app/ingestion/chunker.py`
5. **Vector search (pgvector).** Store each chunk's vector in Postgres; find the nearest vectors to the question by cosine distance. An HNSW index makes it fast. *File:* `app/rag/retriever.py`
6. **Hybrid search + reranking.** Vector search misses exact terms (policy numbers, "Section 4.2"); keyword search (Postgres full-text) catches them. Merge both with Reciprocal Rank Fusion, then a cross-encoder reranker picks the best 5. *File:* `app/rag/retriever.py`
7. **Prompting for grounded answers.** System prompt: answer only from the given context, cite `[doc, page]` for every claim, say "not found in the policy" otherwise. *File:* `app/rag/prompts.py`
8. **Tool calling and agents.** The model can request a function call (e.g. `search_policy`, `get_policy_details`, `check_waiting_period`). Our code runs it and sends back the result; the loop repeats until the model answers. An agent = this loop + a goal + a step limit. *File:* `app/agent/`
9. **Evals.** A golden set of \~50 questions with expected answers. Metrics: faithfulness (is the answer supported by retrieved text?), answer relevancy, context recall (did we retrieve the right clause?). Re-run after every change; numbers, not feelings. *File:* `evals/`
10. **Observability and cost.** Every LLM call is traced: prompt, retrieved chunks, tokens, latency, cost. That is how you debug a wrong answer and how you prove a speed-up. *File:* `app/core/tracing.py`

**Free learning, \~10 hours total:** DeepLearning.AI short courses on RAG, agents and evaluation; Anthropic and OpenAI cookbooks on GitHub (RAG, tool use, citations); pgvector README; Ragas docs (metrics page).

## Repo structure

Give this layout to Claude in the first session so every later prompt lands in a predictable place. Each folder has one job; if you can say what each folder does, you understand the architecture.

```
insureassist/
├── app/
│   ├── main.py              # FastAPI app, routers, startup
│   ├── core/
│   │   ├── config.py        # pydantic-settings: all env vars in one place
│   │   ├── logging.py       # structured JSON logs with request_id
│   │   ├── security.py      # API key / JWT auth, rate limiting
│   │   └── tracing.py       # Langfuse setup
│   ├── api/
│   │   ├── documents.py     # POST /documents (upload), GET status
│   │   ├── chat.py          # POST /chat (SSE streaming)
│   │   ├── claims.py        # POST /claims/triage
│   │   └── health.py        # /health, /ready
│   ├── db/
│   │   ├── models.py        # SQLAlchemy: documents, chunks, policies, chats
│   │   ├── session.py       # async engine + session
│   │   └── migrations/      # Alembic
│   ├── ingestion/
│   │   ├── parser.py        # PDF → text per page (PyMuPDF)
│   │   ├── chunker.py       # clause-aware chunking + metadata
│   │   ├── extractor.py     # LLM → structured policy JSON
│   │   └── tasks.py         # Celery task: parse → chunk → embed → store
│   ├── rag/
│   │   ├── embeddings.py    # sentence-transformers wrapper
│   │   ├── retriever.py     # vector + keyword search, RRF, rerank
│   │   ├── prompts.py       # all prompt templates, versioned
│   │   └── pipeline.py      # question → context → answer + citations
│   ├── agent/
│   │   ├── tools.py         # functions the LLM may call
│   │   └── triage.py        # tool-calling loop with step limit
│   ├── llm/
│   │   ├── gateway.py       # LiteLLM router: Gemini → Groq → OpenRouter
│   │   └── cache.py         # Redis semantic cache
│   └── guardrails/
│       └── checks.py        # input size, injection patterns, off-topic
├── worker/                  # Celery app entrypoint
├── ui/streamlit_app.py      # chat UI
├── evals/
│   ├── golden_set.jsonl     # ~50 Q&A pairs written by hand
│   └── run_evals.py         # Ragas scores → results/*.json
├── tests/                   # pytest: unit + API tests
├── data/sample_policies/    # public PDFs only
├── docker/                  # Dockerfiles
├── docker-compose.yml       # api, worker, postgres, redis, langfuse, ui
├── Caddyfile                # HTTPS reverse proxy
├── .github/workflows/ci.yml
├── .env.example
├── CLAUDE.md                # rules for Claude Code in this repo
├── docs/decisions/          # one short ADR per big choice
└── README.md
```

## Phase-by-phase plan

Seven phases over about 6 weeks of evenings (\~10–12 hrs/week). Each phase ends with a working, committed, deployed-or-deployable state. Don't start the next phase until you can answer that phase's "Understand" questions without looking at the code.

### Phase 0 – Foundations and setup (Week 0, \~6 hrs)

- [ ] Take the DeepLearning.AI short courses on RAG and on agents (watch at 1.5x)
- [ ] Create accounts: Google AI Studio (API key), Groq, GitHub, Oracle Cloud (start now; ARM capacity can take days)
- [ ] Install Docker, Python 3.12, `uv`
- [ ] Download 10–15 public health/motor policy PDFs into `data/sample_policies/`
- [ ] Write `CLAUDE.md` (see the "Building with Claude" section)

**Done when:** a 10-line Python script calls Gemini through LiteLLM and prints an answer, and the same script works against Groq by changing one string.

### Phase 1 – Skeleton and infrastructure (Week 1, first half)

- [ ] FastAPI app with `/health`, config via pydantic-settings, structured logging
- [ ] `docker-compose.yml`: api, postgres (pgvector image), redis
- [ ] SQLAlchemy models + Alembic migration: `documents`, `chunks` (with `embedding vector(384)`), `policies`
- [ ] pytest setup, ruff, pre-commit; GitHub Actions running lint + tests

**Claude prompt:** *"Read CLAUDE.md. Set up Phase 1 only: FastAPI skeleton, docker-compose with pgvector/pgvector:pg16 and redis:7, async SQLAlchemy models for documents and chunks with a 384-dim vector column and HNSW index, one Alembic migration, and a health test. Explain each file in 2–3 lines when done."*

**Understand:** Why async SQLAlchemy? What does the HNSW index do, and what does it trade away? What happens at container start, in order?

**Done when:** `docker compose up` → `/health` returns 200 and checks DB + Redis; CI is green.

### Phase 2 – Ingestion pipeline (Week 1, second half)

- [ ] `POST /documents` saves the PDF and queues a Celery task; returns `document_id`
- [ ] Task: PyMuPDF → per-page text → clause-aware chunks (heading, page, char offsets) → bge-small embeddings in batches → bulk insert
- [ ] `GET /documents/{id}` shows status: queued / processing / ready / failed
- [ ] Idempotency: a file hash stops duplicate ingestion; retries with backoff on failure

**Understand:** Why is ingestion a background job and not inside the request? What happens if the worker dies halfway (how do retries + idempotency fix it)? Why keep page numbers on each chunk?

**Done when:** uploading 10 PDFs gives `ready` for all, and `SELECT count(*) FROM chunks` is sensible (hundreds, not 10 or 100,000).

### Phase 3 – RAG chat with citations (Week 2)

- [ ] Retriever v1: pure vector search, top-k=5
- [ ] Prompt with numbered context blocks; the answer must cite `[n]`; the API maps `[n]` → document + page
- [ ] `POST /chat` streams tokens via SSE; chat history kept in Redis (last 6 turns)
- [ ] LiteLLM router: Gemini Flash primary → Groq fallback, timeouts, retries
- [ ] Streamlit UI: upload, chat, citations shown as expandable source snippets
- [ ] Retriever v2: add Postgres full-text search, merge with RRF, rerank with `bge-reranker-base`

**Understand:** Walk one question through the system step by step. Why did hybrid search fix questions like "What is clause 4.2?" What does the model receive — print the final prompt once and read it.

**Done when:** 10 hand-picked questions get correct, cited answers; "What is the capital of France?" gets a polite out-of-scope reply.

### Phase 4 – Extraction and claims triage agent (Week 3)

- [x] Extraction: LLM fills a Pydantic `PolicySummary` schema (policy no., insurer, sum insured, waiting periods, exclusions); validate and retry on bad JSON
- [x] Tools: `search_policy(query)`, `get_policy_summary(policy_id)`, `check_waiting_period(policy_id, condition, months_since_start)`, `list_exclusions(policy_id)`
- [x] Agent loop: max 6 steps, every tool call logged, final answer as `{decision, reasoning, cited_clauses}`
- [x] `POST /claims/triage` + a UI tab

**Claude prompt:** *"Implement the triage agent as a plain tool-calling loop using LiteLLM, without LangChain or LangGraph. I want to see the loop. Add comments explaining each step of the loop."* Writing the loop by hand is what makes you able to explain it.

**Understand:** Who actually runs the tool — the model or our code? What stops an infinite loop? Why validate the JSON with Pydantic instead of trusting it?

**Done when:** 10 written incident scenarios produce sensible decisions with cited clauses.

### Phase 5 – Evals and observability (Week 4) – the phase that sets the project apart

- [x] Write `golden_set.jsonl`: 50 questions with expected answer + source page (30 factual, 10 tricky, 10 should-refuse)
- [x] `run_evals.py`: faithfulness, answer relevancy, retrieval hit rate and MRR (hand-written; Ragas deferred to a later v2), plus refusal accuracy; results saved per run with git SHA
- [x] Self-host Langfuse (v2); trace each request: retrieval, rerank, LLM call, tokens, latency, cost
- [x] Run the experiments: chunk size 400 vs 800, with vs without reranker, top-k 3 vs 8. Record a table in the README
- [x] CI: eval runs on PRs touching `app/rag/`; retrieval-only gate (no LLM, no secrets): fail if hit rate or MRR drops > 0.05; faithfulness stays a manual run

**Understand:** What is faithfulness measuring, and how can it be high while the answer is still wrong? Why did one config win? Show the Langfuse trace of a wrong answer and say where it went wrong (retrieval or generation).

**Done when:** a before/after metrics table exists with real numbers.

### Phase 6 – Production hardening (Week 5)

- [ ] Redis semantic cache: embed the question, reuse an answer if cosine similarity > 0.95 for the same document set; measure hit rate and latency saved
- [ ] Auth (API key or JWT), per-user rate limiting (Redis), upload limits (size, type, page count)
- [ ] Guardrails: input length cap, prompt-injection patterns, refusing off-topic; never put raw user text into the system prompt
- [ ] Errors: provider down → fallback → graceful message; timeouts everywhere
- [ ] Load test with Locust (20 concurrent users); record p50/p95 latency

**Understand:** Why can semantic caching return a wrong answer, and how does the threshold control that? What is prompt injection inside a PDF (indirect injection), and what does the system do about it?

### Phase 7 – Deploy, document, demo (Week 6)

- [ ] Deploy to Oracle VM (see the deployment section); HTTPS via Caddy; GitHub Actions deploys on merge to `main`
- [ ] README: problem, architecture diagram, how to run, eval table, latency/cost numbers, design decisions, limitations
- [ ] 2–3 minute demo video (Loom or OBS) linked at the top of the README
- [ ] 3–4 ADRs in `docs/decisions/`: pgvector vs a dedicated vector DB, plain loop vs LangGraph, LLM choice and fallback, chunking strategy

**Done when:** a stranger can open the link, upload a policy, and get a cited answer.

## Building with Claude without losing understanding

The risk with AI-built projects is a working repo its owner can't explain. The rule here is to let Claude type but make the decisions yourself. Follow this loop for every phase.

**The 5-step loop per phase**

1. **Plan first, no code.** Ask Claude: *"Before writing code, explain the design for Phase N: files, data flow, and the 2–3 choices you're making and their alternatives."* Push back on anything unclear. You decide, Claude doesn't.
2. **Build in small slices.** One endpoint or one module per prompt, not "build the whole RAG system".
3. **Read every diff.** Ask Claude to *"explain this file line by line as if I'm new to it"* for any file you couldn't rewrite yourself.
4. **Break it on purpose.** Stop Redis, upload a corrupt PDF, kill the worker mid-task, send a 50-page prompt. Watch what happens; fix it with Claude.
5. **Teach it back.** Write a 5–10 line note in `docs/learning-log.md` in your own words: what you built, why, and what surprised you. If you can't write it, you don't understand it yet.

**`CLAUDE.md` starter for the repo**

```markdown
# InsureAssist – rules for Claude
- Python 3.12, FastAPI, async SQLAlchemy 2.x, Pydantic v2, Celery, Redis, pgvector.
- No LangChain/LangGraph; LLM calls go only through app/llm/gateway.py (LiteLLM).
- Work one phase at a time; never touch files outside the current task.
- Every new function gets type hints, a docstring, and a pytest test.
- Config only via app/core/config.py; never hard-code keys.
- After each change: list files changed and explain each in 2-3 plain lines.
- Prefer simple, readable code over clever code. Comment the WHY, not the WHAT.
- Data: only public sample policies in data/sample_policies/.
```

**Prompts that build understanding**

- *"What would break if I removed this line?"*
- *"Give me 3 interview questions about this module and check my answers."*
- *"Draw the request flow for /chat as an ASCII sequence diagram."*
- *"I think this works like X — am I right?"* (explain first, then let Claude correct)

**Hard rule:** before each commit, you should be able to explain every file in the diff out loud. Interviewers ask "why" questions; Claude won't be in the room.

## Production-grade checklist

A demo is production-grade when it survives bad input, failing dependencies, and a reviewer reading the code. Tick these before calling it done.

**Security**

- [ ] Secrets only in `.env` (git-ignored) and GitHub Actions secrets; `.env.example` committed
- [ ] Auth on every endpoint except `/health`; per-user rate limit (e.g. 30 chat requests/min)
- [ ] Upload validation: PDF MIME + magic bytes, ≤ 10 MB, ≤ 200 pages
- [ ] Prompt-injection defence: user text and PDF text always go in the user/context role, never the system prompt; the system prompt tells the model to ignore instructions found inside documents
- [ ] Postgres and Redis not exposed to the internet (Docker network only); only ports 80/443 open

**Reliability**

- [ ] Timeouts on every external call (LLM 30 s, DB 5 s); retries with exponential backoff
- [ ] LLM fallback chain tested by blocking the primary provider
- [ ] Celery tasks idempotent (file hash) with retry limits and a `failed` status
- [ ] Health (`/health`) vs readiness (`/ready`: DB + Redis + model loaded)
- [ ] Docker `restart: unless-stopped`; nightly `pg_dump` backup to Oracle Object Storage (free 10 GB)

**Observability**

- [ ] JSON logs with `request_id` passed from API to worker
- [ ] Langfuse trace per request: retrieval results, prompt version, tokens, latency, cost, fallback used
- [ ] A `/metrics` endpoint or Langfuse dashboard showing p50/p95 latency, cache hit rate, error rate

**Quality**

- [ ] Test coverage ≥ 70% on `app/rag`, `app/agent`, `app/ingestion`
- [ ] Eval suite in CI with a pass threshold
- [ ] Prompts versioned in code (`PROMPT_VERSION = "v3"`) and logged with each trace
- [ ] Type-checked (mypy on core modules), ruff-clean

## Free deployment guide

Deploy everything as one Docker Compose stack on an Oracle Cloud Always Free ARM VM. If Oracle has no capacity, use the Render + Neon + Upstash fallback below.

### Option A – Oracle Cloud Always Free (recommended)

1. **Create the account.** A card is needed for verification; stay on Always Free resources and nothing is charged. Pick a home region with ARM capacity (it can't be changed later).
2. **Create the VM.** Shape `VM.Standard.A1.Flex`, 2 OCPU / 12 GB RAM, Ubuntu 24.04 aarch64. If you see "Out of capacity", retry later or in another availability domain. The fallback is the small AMD micro VM (enough for the API, but not for the embedding model + Langfuse).
3. **Open the network.** In the VCN security list allow 22 (your IP only), 80, 443. Also open them in Ubuntu's `iptables` (Oracle images block them by default; a common gotcha).
4. **Install** Docker + Compose plugin; clone the repo; copy `.env`.
5. **Domain + HTTPS.** Free subdomain from DuckDNS → points to the VM IP. Caddy in the compose file gets Let's Encrypt certificates automatically.
6. **Run** `docker compose -f docker-compose.prod.yml up -d`. Images must be built for `linux/arm64` (use `docker buildx` in CI, or build on the VM).
7. **CI/CD.** GitHub Actions on push to `main`: test → build arm64 images → push to GitHub Container Registry (free) → SSH to the VM → `docker compose pull && up -d`.
8. **Backups.** A cron job runs `pg_dump` nightly to Oracle Object Storage.

**Containers on the VM:** caddy, api, worker, ui, postgres (pgvector), redis, langfuse (+ its own Postgres). That fits in 12 GB; set memory limits per service.

### Option B – Managed free tiers (no server admin)

| Piece | Service | Catch |
| --- | --- | --- |
| API + UI | Render free web services | Sleeps after 15 min idle; first request takes 30–60 s |
| Postgres + pgvector | Neon free | 1 GB storage; scales to zero |
| Redis | Upstash free | 256 MB, 500K commands/month; **not** a Celery broker (polling burns the quota) |
| Background ingestion | FastAPI `BackgroundTasks` or Upstash QStash | Replaces Celery on this option |
| Observability | Langfuse Cloud hobby tier | Free tier limits apply |

On Option B, mention the cold start in the README so a recruiter doesn't think the app is broken.

**Cost guardrails:** no billing on the Gemini free key; Google Cloud budget alert at $10 if using the subscription credits; Oracle stays at ₹0 as long as only Always Free shapes are created.

## Interview questions to prepare

If you can answer these out loud without notes, you own the project. Practise them with Claude ("ask me these one by one and grade my answers").

**RAG and retrieval**

1. Walk me through what happens from the moment a user types a question to the streamed answer.
2. How did you choose chunk size and overlap? What did your experiments show?
3. Why hybrid search? Give an example query that vector search alone got wrong.
4. What does the reranker do, and what does it cost in latency?
5. How do you make sure citations point to the right page?
6. Why pgvector instead of Pinecone/Qdrant? When would you switch?

**LLMs and agents**

7. How does tool calling work? Who executes the tool?
8. How do you stop the agent looping forever or calling the wrong tool?
9. How do you handle the model returning invalid JSON?
10. What happens if Gemini is down or rate-limits you?
11. Why didn't you use LangChain?

**Quality and evals**

12. How do you know your answers are correct? What is faithfulness?
13. Show a failure case: was it a retrieval failure or a generation failure, and how did you tell?
14. How do you stop a prompt change from silently making things worse?

**Production**

15. Why is ingestion async? What happens if the worker crashes mid-file?
16. How does the semantic cache work, and when could it return a wrong answer?
17. What is prompt injection? How could a malicious PDF attack your system?
18. What would you change to serve 10,000 users? (separate worker pool, managed Postgres with read replicas, a GPU embedding service, queue-based autoscaling, per-tenant isolation)
19. What does one chat request cost, and how did you measure it?
20. What would you do differently if you rebuilt it?

## Deliverables

- [ ] Public GitHub repo with a clean commit history (small, meaningful commits per phase)
- [ ] README: problem → architecture diagram → demo GIF → how to run locally → eval results table → latency/cost numbers → design decisions → limitations and next steps
- [ ] 2–3 minute demo video linked at the top of the README
- [ ] Live URL (note the cold start if on Render)
- [ ] `docs/decisions/` ADRs and `docs/learning-log.md`
