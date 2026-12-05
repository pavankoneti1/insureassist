# Learning log

Write 5–10 lines per phase in your own words: what you built, why, and what surprised you.
If you can't write it, you don't understand it yet.

## Phase 0 – Foundations and setup

1. What is a token, and why do providers charge and rate-limit by tokens?

2. Why does the project have its own `.venv`, and why did the old one break?

3. What is the difference between `pyproject.toml` and `uv.lock`?

4. How does one script talk to both Gemini and Groq?

5. What surprised me:

## Phase 4 – Extraction and claims triage agent

1. Who actually runs a tool: the model or our code?

2. What stops the agent loop from running forever?

3. Why validate the model's JSON with Pydantic instead of trusting it?

4. Why is the policy summary a database queue with a retry time, not a one-off call?

5. What surprised me:

## Phase 5 – Evals and observability

1. What does faithfulness measure, and how can it be high while the answer is still wrong?

2. Why did chunk 400, top-k 5, reranker on win? What did each change do to hit rate and MRR?

3. Take one wrong answer and its Langfuse trace: did it go wrong in retrieval or generation?

4. Why gate CI on retrieval only, and what can that gate not catch?

5. What surprised me:
