"""Find the chunks of one policy that best answer a question.

Vector search matches meaning and keyword search matches exact words. Their results are
merged by rank, and a reranker picks the best ones.
"""
import asyncio
import logging
import re
import uuid
from dataclasses import dataclass, replace

from sqlalchemy import Select, Text, cast, func, literal, select, text
from sqlalchemy.dialects.postgresql import REGCONFIG, TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Chunk, Document, DocumentStatus
from app.observability import tracing
from app.rag import embeddings, guardrails, reranker

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MAX_QUESTION_CHARACTERS = 1000
# How many results each search contributes, and how many the reranker reads.
CANDIDATES = 20
# The customary constant of reciprocal rank fusion. Larger values flatten rank differences.
RRF_K = 60
SPACED_CODE = re.compile(r"\b(excl)\s+(\d)", re.IGNORECASE)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """One search result, with everything needed to cite it."""

    document_id: uuid.UUID
    filename: str
    chunk_index: int
    page_start: int
    page_end: int
    section_heading: str | None
    content: str
    # Higher is better. The scale depends on the last search step, so compare only
    # scores from the same search.
    score: float


def select_chunks(document_id: uuid.UUID, ranking: object) -> Select:
    """Select the citation columns of one ready document, plus a ranking value."""
    # Only the columns needed: the stored vectors are large and not used afterwards.
    return (
        select(
            Chunk.document_id,
            Document.filename,
            Chunk.chunk_index,
            Chunk.page_number,
            Chunk.page_end,
            Chunk.section_heading,
            Chunk.content,
            ranking,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.document_id == document_id, Document.status == DocumentStatus.READY)
    )


def to_chunk(row: object, score: float) -> RetrievedChunk:
    """Convert a database row into a search result."""
    return RetrievedChunk(
        document_id=row.document_id,
        filename=row.filename,
        chunk_index=row.chunk_index,
        page_start=row.page_number,
        page_end=row.page_end,
        section_heading=row.section_heading,
        content=row.content,
        score=score,
    )


async def search_by_vector(
    database: AsyncSession, document_id: uuid.UUID, query_vector: list[float], limit: int
) -> list[RetrievedChunk]:
    """Return the chunks closest in meaning, best first."""
    # The HNSW index finds candidates before the document filter is applied. Without this
    # setting, a search within one document could return fewer results than asked for.
    await database.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    statement = select_chunks(document_id, distance).order_by(distance).limit(limit)
    rows = (await database.execute(statement)).all()
    return [to_chunk(row, 1 - row.distance) for row in rows]


async def search_by_keywords(
    database: AsyncSession, document_id: uuid.UUID, question: str, limit: int
) -> list[RetrievedChunk]:
    """Return chunks containing words from the question, best first."""
    words = func.plainto_tsquery(
        literal("english", REGCONFIG), SPACED_CODE.sub(r"\1\2", question)
    )
    # Postgres would require every word. A chunk with any of them is a candidate, so the
    # "and" operators are turned into "or". The input is Postgres's own cleaned output.
    any_word = cast(func.replace(cast(words, Text), "&", "|"), TSQUERY)
    rank = func.ts_rank_cd(Chunk.search_vector, any_word).label("rank")
    statement = (
        select_chunks(document_id, rank)
        .where(Chunk.search_vector.bool_op("@@")(any_word))
        .order_by(rank.desc(), Chunk.chunk_index)
        .limit(limit)
    )
    rows = (await database.execute(statement)).all()
    return [to_chunk(row, row.rank) for row in rows]


def fuse_rankings(
    rankings: list[list[RetrievedChunk]], limit: int, k: int = RRF_K
) -> list[RetrievedChunk]:
    """Merge result lists by rank: each list gives a chunk 1 / (k + position) points.

    Scores from different searches are on different scales, so only positions are used.
    """
    points: dict[int, float] = {}
    chunks: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            points[chunk.chunk_index] = points.get(chunk.chunk_index, 0) + 1 / (k + position)
            chunks[chunk.chunk_index] = chunk
    # Equal points fall back to document order, so results are repeatable.
    best = sorted(points, key=lambda index: (-points[index], index))[:limit]
    return [replace(chunks[index], score=points[index]) for index in best]


def chunk_summary(chunks: list[RetrievedChunk]) -> list[dict]:
    """Describe search results for a trace: which chunks, on which pages, with what score."""
    return [
        {
            "chunk": chunk.chunk_index,
            "pages": f"{chunk.page_start}-{chunk.page_end}",
            "score": round(chunk.score, 4),
        }
        for chunk in chunks
    ]


async def rerank(
    question: str, candidates: list[RetrievedChunk], top_k: int, settings: Settings
) -> list[RetrievedChunk]:
    """Return the best candidates according to the reranker.

    If the reranker is switched off or fails, the merged order is kept.
    """
    with tracing.current_trace().span(
        "rerank", {"candidates": len(candidates), "enabled": settings.rerank_enabled}
    ) as span:
        kept = await rerank_candidates(question, candidates, top_k, settings)
        span.output = chunk_summary(kept)
    return kept


async def rerank_candidates(
    question: str, candidates: list[RetrievedChunk], top_k: int, settings: Settings
) -> list[RetrievedChunk]:
    """Do the reranking itself; see `rerank`."""
    if not settings.rerank_enabled or not candidates:
        return candidates[:top_k]
    passages = [
        embeddings.passage_text(chunk.section_heading, chunk.content) for chunk in candidates
    ]
    try:
        scores = await asyncio.to_thread(
            reranker.score_passages, question, passages, settings.reranker_model_dir
        )
    # Search still works without reranking, so any model problem only lowers quality.
    except Exception as error:
        logger.warning("reranking skipped", extra={"error": type(error).__name__})
        return candidates[:top_k]
    scored = [replace(chunk, score=score) for chunk, score in zip(candidates, scores, strict=True)]
    return sorted(scored, key=lambda chunk: chunk.score, reverse=True)[:top_k]


def clean_question(question: str) -> str:
    """Return the trimmed question. Raises ValueError if it is empty or too long."""
    question = question.strip()
    if not question or len(question) > MAX_QUESTION_CHARACTERS:
        raise ValueError(f"The question must have 1 to {MAX_QUESTION_CHARACTERS} characters.")
    return question


async def retrieve(
    database: AsyncSession,
    document_id: uuid.UUID,
    question: str,
    settings: Settings,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """Search one document both ways, merge the results and rerank them.

    Raises ValueError for an empty or very long question, or an unreasonable top_k.
    """
    question = clean_question(question)
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    # Model work uses the CPU, so it runs in a thread to keep other requests moving.
    trace = tracing.current_trace()
    with trace.span("embed_query", {"top_k": top_k}):
        query_vector = await asyncio.to_thread(
            embeddings.embed_query, question, settings.embedding_model_dir
        )
    # One session runs one query at a time, so the two searches are sequential.
    with trace.span("vector_search") as span:
        by_meaning = await search_by_vector(database, document_id, query_vector, CANDIDATES)
        span.output = chunk_summary(by_meaning)
    with trace.span("keyword_search") as span:
        by_words = await search_by_keywords(database, document_id, question, CANDIDATES)
        span.output = chunk_summary(by_words)
    with trace.span("fuse_rankings") as span:
        merged = fuse_rankings([by_meaning, by_words], CANDIDATES)
        span.output = chunk_summary(merged)
    ranked = await rerank(question, merged, top_k, settings)
    # A PDF is untrusted: excerpts that talk to the model are removed before any prompt is built.
    return guardrails.drop_suspicious_chunks(ranked)
