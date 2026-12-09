# Load test (Phase 6)

20 virtual users ask questions about one policy for 2 minutes (5 new users per second).
The language model is replaced by a pretend one that "thinks" 0.4 s and streams a cited
answer, so the numbers show what **our own code** costs and no provider quota is spent.
Everything else is real: auth, rate limits, semantic cache, embedding, hybrid search,
reranking, Postgres and Redis.

Traffic mix per user (1-3 s pause between actions): 6 parts chat question, 2 parts document
list, 1 part health check. The 12 questions are six topics, each worded two ways.

## Results (4 CPU cores, Docker Desktop, one API process, 2026-12-09)

| | Cache on | Cache off |
|---|---|---|
| Chat requests answered | 685 | 228 |
| Failures | 0 | 0 |
| Chat throughput | 5.8 / s | 1.9 / s |
| Chat p50 | 77 ms | 6.3 s |
| Chat p95 | 730 ms | 9.1 s |
| Chat p99 | 5.8 s | 12 s |
| `/health` p50 | 6 ms | 1.4 s |
| Model calls needed | 23 of 685 (hit rate 97%) | 229 of 228 |

How to read it:

- **The cache is the big win**, but 97% is an upper bound. Only 12 distinct strings were
  asked, so after the first round nearly every question is an exact repeat. A single smoke test
  showed that a paraphrase ("Does the policy pay for maternity?" after "Is maternity treatment
  covered?") did **not** hit at the 0.95 threshold. Real hit rates depend on how often people
  repeat themselves.
- **Cache misses are CPU-bound.** Without the cache a chat takes about 6 s even with an instant
  model, and `/health` slows to 1.4 s: embedding and reranking compete for the same 4 cores and
  delay everything else in the single API process. Capacity for uncached questions is roughly
  2 per second on this machine.
- **The p99 of 5.8 s with the cache on** is the first seconds of the run: 20 users arrive
  with a cold cache, so many different questions are embedded and reranked at once. After that
  they are all hits.
- **A cold API is slow once.** The first question after the API starts took about 25 s because
  the embedding and rerank models load on first use. The run script sends one warm-up question
  first so this is not counted.
- A first run with tracing pointed at a stopped Langfuse showed about 2% connection errors.
  The same run with tracing off had none. Not investigated further; keep it in mind when
  Langfuse is slow or down in production.

Not measured: real model latency (a real Gemini or Groq call adds roughly 1-3 s per uncached
answer on top of these numbers), the claims agent, uploads, and more than one API process.

## Run it yourself (PowerShell)

Make a throwaway key and start the stack with the pretend model:

```powershell
$key = python -c "import secrets; print(secrets.token_urlsafe(24))"
$env:API_KEY_HASHES = python -c "import hashlib,sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest())" $key
docker compose -f docker-compose.yml -f loadtest/docker-compose.loadtest.yml up -d api worker
```

Upload the sample policy and wait until its status is `ready`:

```powershell
python -c "from pathlib import Path; from evals.ci_fixture import build_pdf; build_pdf(Path('sample.pdf'))"
curl.exe -F "file=@sample.pdf;type=application/pdf" -H "X-API-Key: $key" http://localhost:8000/documents
curl.exe -H "X-API-Key: $key" http://localhost:8000/documents
```

Send one question to load the models, then run Locust in Docker (use the document ID from above;
set `SEMANTIC_CACHE_ENABLED=false` before the first command to measure without the cache):

```powershell
docker run --rm --network insureassist_default -v "${PWD}/loadtest:/mnt/locust" -e API_KEY=$key -e DOCUMENT_ID=<id> locustio/locust:2.32.5 -f /mnt/locust/locustfile.py --headless -u 20 -r 5 -t 2m --host http://api:8000 --csv /mnt/locust/results/run --only-summary
```

The last line before the tables prints the model calls and the cache hit rate. CSV files go to
`loadtest/results/` (not committed). The test API has no provider keys and its rate limits are effectively off: it is
for load tests only.
