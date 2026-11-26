# InsureAssist – rules for Claude
 
## Project
Production-grade GenAI chatbot: insurance policy Q&A with clause/page citations,
structured policy extraction, and a claims triage agent.
The full plan is in docs/PLAN.md. Always read it before starting a phase.
 
## Environment
- Dev machine: Windows + PowerShell. Give PowerShell commands, not bash.
- Runs LOCALLY only for now (Docker Desktop). No cloud deployment until Phase 7.
- No local LLMs (Ollama does not work on this machine). LLMs are API-only:
  Gemini Flash (primary) -> Groq gpt-oss-120b (fallback), via LiteLLM.
- Embeddings: sentence-transformers bge-small-en-v1.5, running on CPU.
## Stack
Python 3.12, uv, FastAPI, async SQLAlchemy 2.x, Pydantic v2, Alembic,
PostgreSQL 16 + pgvector, Redis, Celery, PyMuPDF, Streamlit, pytest, ruff.
 
## Rules
- No LangChain/LangGraph. All LLM calls go only through app/llm/gateway.py (LiteLLM).
- Work on ONE phase / ONE checklist item at a time. Never touch files outside the current task.
- Before writing code for a new phase: explain the design (files, data flow,
  2-3 choices and their alternatives) and wait for my OK.
- Every new function: type hints, a docstring, and a pytest test.
- Config only via app/core/config.py (pydantic-settings). Never hard-code keys.
- After each change: list the files changed and explain each in 2-3 plain lines.
- Prefer simple, readable code over clever code. Comment the WHY, not the WHAT.
- Data: only public sample policies in data/sample_policies/.
- I am learning: when I ask "why", explain like a senior engineer teaching a junior.
 