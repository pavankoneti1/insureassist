"""Find the chunks of one policy that are closest in meaning to a question."""
import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Document, DocumentStatus
from app.rag import embeddings

DEFAULT_TOP_K = 5
MAX_TOP_K = 20
MAX_QUESTION_CHARACTERS = 1000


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
    # Cosine similarity: higher is closer. Only meaningful compared with other results.
    score: float


async def search_by_vector(
    database: AsyncSession, document_id: uuid.UUID, query_vector: list[float], top_k: int
) -> list[RetrievedChunk]:
    """Return the nearest chunks of a ready document, best first."""
    # The HNSW index finds candidates before the document filter is applied. Without this
    # setting, a search within one document could return fewer than top_k results.
    await database.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
    distance = Chunk.embedding.cosine_distance(query_vector).label("distance")
    statement = (
        # Only the columns needed: the stored vectors are large and not used afterwards.
        select(
            Chunk.document_id,
            Document.filename,
            Chunk.chunk_index,
            Chunk.page_number,
            Chunk.page_end,
            Chunk.section_heading,
            Chunk.content,
            distance,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.document_id == document_id, Document.status == DocumentStatus.READY)
        .order_by(distance)
        .limit(top_k)
    )
    rows = (await database.execute(statement)).all()
    return [
        RetrievedChunk(
            document_id=row.document_id,
            filename=row.filename,
            chunk_index=row.chunk_index,
            page_start=row.page_number,
            page_end=row.page_end,
            section_heading=row.section_heading,
            content=row.content,
            score=1 - row.distance,
        )
        for row in rows
    ]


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
    model_dir: Path,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    """Embed the question and search one document with it.

    Raises ValueError for an empty or very long question, or an unreasonable top_k.
    """
    question = clean_question(question)
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    # Embedding uses the CPU, so it runs in a thread to keep other requests moving.
    query_vector = await asyncio.to_thread(embeddings.embed_query, question, model_dir)
    return await search_by_vector(database, document_id, query_vector, top_k)
