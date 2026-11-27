"""Phase 0 check: call Gemini through LiteLLM, fall back to Groq if it fails.

Run:  uv run python scripts/hello_llm.py
"""
import os
import time

import litellm
from dotenv import load_dotenv
from litellm import completion

# Reads GEMINI_API_KEY / GROQ_API_KEY from .env into environment variables.
# LiteLLM picks the right key automatically from the model prefix (gemini/, groq/).
load_dotenv()
litellm.drop_params = True

PRIMARY = os.getenv("PRIMARY_MODEL", "gemini/gemini-3.5-flash-lite")
FALLBACK = os.getenv("FALLBACK_MODEL", "groq/openai/gpt-oss-120b")

MESSAGES = [
    {"role": "system", "content": "You are a concise insurance assistant."},
    {"role": "user", "content": "In 2 sentences: what is a waiting period in health insurance?"},
]


def ask(model: str) -> str:
    """Send MESSAGES to one model and return the reply text."""
    start = time.perf_counter()
    response = completion(
        model=model, messages=MESSAGES, temperature=0.1, timeout=30, num_retries=2
    )
    elapsed = time.perf_counter() - start
    usage = response.usage  # token counts: this is how cost and limits are measured
    print(
        f"[{model}] {elapsed:.2f}s | "
        f"in={usage.prompt_tokens} out={usage.completion_tokens} tokens"
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    try:
        print(ask(PRIMARY))
    except Exception as exc:  # rate limit, bad key, provider down...
        print(f"Primary failed ({type(exc).__name__}: {exc}). Trying fallback...")
        print(ask(FALLBACK))
