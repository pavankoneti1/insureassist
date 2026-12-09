"""A pretend language model and its call counter, for load tests. No side effects on import."""
import asyncio
import os
from collections.abc import AsyncIterator

from fastapi import APIRouter

from app.llm import gateway
from app.rag import prompts

# How long the pretend model "thinks" before its first word, then between words.
THINK_SECONDS = float(os.environ.get("MOCK_LLM_THINK_SECONDS", "0.4"))
WORD_SECONDS = float(os.environ.get("MOCK_LLM_WORD_SECONDS", "0.02"))
# Cites excerpt 1, which always exists when search found anything, so the answer passes the
# citation check and the cache accepts it.
ANSWER_WORDS = "According to the policy this is covered subject to its terms [1].".split()
REWRITE_MARKER = "Follow-up question: "

calls_made = {"model": 0}


async def pretend_model(messages: gateway.Messages, _settings: object) -> AsyncIterator[str]:
    """Stream a fixed cited answer, or hand a follow-up back unchanged when asked to rewrite."""
    calls_made["model"] += 1
    await asyncio.sleep(THINK_SECONDS)
    if messages[0]["content"] == prompts.REWRITE_SYSTEM_PROMPT:
        yield messages[1]["content"].rsplit(REWRITE_MARKER, 1)[-1]
        return
    for word in ANSWER_WORDS:
        await asyncio.sleep(WORD_SECONDS)
        yield word + " "


stats_router = APIRouter(prefix="/loadtest", tags=["loadtest"])


@stats_router.get("/stats")
async def stats() -> dict[str, int]:
    """How many times the pretend model ran. Questions answered from the cache never run it."""
    return dict(calls_made)
