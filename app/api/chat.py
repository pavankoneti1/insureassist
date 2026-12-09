"""Ask questions about one policy. The answer is streamed as Server-Sent Events.

Events, in order: "session", any number of "token", then "sources" or "error", then "done".

Needs an API key and is limited per key, because every answer costs model quota.
"""
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.documents import AppSettings, Database
from app.core.config import Settings
from app.core.logging import request_id_var
from app.core.rate_limit import llm_limit
from app.db import session
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.observability import tracing
from app.rag import guardrails, history, pipeline, semantic_cache
from app.rag.retriever import MAX_QUESTION_CHARACTERS

UNEXPECTED_ERROR_MESSAGE = "Something went wrong while answering. Please try again."

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"], dependencies=[Depends(llm_limit)])


class ChatRequest(BaseModel):
    """A question about one document."""

    document_id: uuid.UUID
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARACTERS, pattern=r"\S")
    # Send back the ID from an earlier reply to ask follow-up questions.
    session_id: uuid.UUID | None = None


def format_event(event: str, data: dict) -> str:
    """Write one Server-Sent Event. JSON keeps line breaks inside a single data line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def find_cached_answer(
    request: ChatRequest, turns: list[history.Turn], settings: Settings
) -> tuple[list[float] | None, semantic_cache.CachedAnswer | None]:
    """Look for a reusable answer. Returns the question's vector (for storing later) and any hit.

    Follow-ups are never cached: "what about abroad?" means something different in every
    conversation, so the same words must not share an answer.
    """
    if not settings.semantic_cache_enabled or turns:
        return None, None
    question = request.question.strip()
    started = time.perf_counter()
    vector = await semantic_cache.embed_question(question, settings)
    if vector is None:
        return None, None
    hit = await semantic_cache.lookup(request.document_id, question, vector, settings)
    # Numbers only, so the log shows the hit rate and lookup cost without storing questions.
    logger.info(
        "semantic cache lookup",
        extra={
            "cache_hit": hit is not None,
            "similarity": round(hit.similarity, 4) if hit else None,
            "lookup_ms": round((time.perf_counter() - started) * 1000, 1),
        },
    )
    return vector, hit


async def stream_events(
    request: ChatRequest, session_id: uuid.UUID, settings: Settings
) -> AsyncIterator[str]:
    """Produce the events for one answer and remember the turn if it succeeded."""
    yield format_event("session", {"session_id": str(session_id)})
    trace = tracing.start_trace(
        "chat",
        request.question.strip(),
        session_id=str(session_id),
        metadata={"document_id": str(request.document_id), "request_id": request_id_var.get()},
    )
    turns = await history.load_turns(session_id, request.document_id)
    question_vector, cached = await find_cached_answer(request, turns, settings)
    if cached is not None:
        # Same events as a fresh answer, so the screen cannot tell the difference.
        yield format_event("token", {"text": cached.answer})
        yield format_event("sources", cached.sources)
        trace.finish(
            cached.answer,
            {"cache_hit": True, "similarity": cached.similarity, "warning": None},
        )
        await history.save_turn(
            session_id, request.document_id, history.Turn(request.question.strip(), cached.answer)
        )
        yield format_event("done", {})
        return
    pieces: list[str] = []
    try:
        # The stream outlives the request's own database session, so it opens one.
        async with AsyncSession(session.get_engine()) as database:
            async for item in pipeline.stream_answer(
                database, request.document_id, request.question, settings, turns
            ):
                if isinstance(item, str):
                    pieces.append(item)
                    yield format_event("token", {"text": item})
                    continue
                sources = asdict(item)
                yield format_event("sources", sources)
                trace.finish(
                    "".join(pieces),
                    {
                        "cited": [citation.number for citation in item.citations],
                        "not_found": item.not_found,
                        "warning": item.warning,
                        "cache_hit": False,
                    },
                )
                # An unverified answer must not shape the next question, or be reused.
                if item.warning is None:
                    answer = "".join(pieces)
                    turn = history.Turn(request.question.strip(), answer)
                    await history.save_turn(session_id, request.document_id, turn)
                    # "I could not find this" depends on retrieval luck, so it is not reused.
                    if question_vector is not None and not item.not_found:
                        await semantic_cache.store(
                            request.document_id,
                            request.question.strip(),
                            question_vector,
                            answer,
                            sources,
                            settings,
                        )
    # The response has already started, so failures are reported as an event.
    except Exception as error:
        trace.finish(metadata={"error": type(error).__name__, "partial": bool(pieces)})
        if isinstance(error, (gateway.LLMUnavailableError, gateway.LLMInterruptedError)):
            message = str(error)
        else:
            logger.exception("chat failed")
            message = UNEXPECTED_ERROR_MESSAGE
        yield format_event(
            "error",
            # "incomplete" tells the screen not to trust the text already shown.
            {"message": message, "incomplete": bool(pieces), "request_id": request_id_var.get()},
        )
    yield format_event("done", {})


@router.post(
    "",
    response_class=StreamingResponse,
    responses={
        400: {"description": "The question looks like an attempt to instruct the model"},
        404: {"description": "No such document"},
        409: {"description": "The document is not ready yet"},
    },
)
async def chat(
    request: ChatRequest, database: Database, settings: AppSettings
) -> StreamingResponse:
    """Answer a question about a ready document, streaming the reply."""
    # First, so a refused question costs no database work and no model call.
    try:
        guardrails.check_user_text(request.question)
    except guardrails.UnsafeInputError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error
    # Checked before streaming starts, while a normal error status can still be sent.
    document = await database.get(Document, request.document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"The document is not ready (status: {document.status})."
        )
    return StreamingResponse(
        stream_events(request, request.session_id or uuid.uuid4(), settings),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
