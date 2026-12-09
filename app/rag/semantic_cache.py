"""Reuse an earlier answer when a new question means the same thing as an old one.

Entries live in Redis per document. A question is embedded and compared with that document's
stored questions by cosine similarity. A hit needs both a high similarity and matching
numbers and negations, because embeddings treat "covered" and "not covered" as near twins.
Everything here fails open: if Redis or the model misbehaves the question is simply answered
the normal way.
"""
import asyncio
import base64
import json
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from redis.exceptions import RedisError

from app.core import redis_client
from app.core.config import Settings
from app.rag import embeddings, prompts

# Newest entries win. Each lookup reads and scans the whole list, so it is kept short.
MAX_ENTRIES_PER_DOCUMENT = 100
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
# Words that flip the meaning of a question without moving its embedding much.
NEGATIONS = frozenset(
    {"not", "no", "never", "without", "except", "excluding", "excluded", "exclude", "cannot",
     "cant", "dont", "doesnt", "isnt", "arent", "wont", "non"}
)
WORD = re.compile(r"[a-z]+")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CachedAnswer:
    """An answer found in the cache, with the sources event that went with it."""

    answer: str
    sources: dict[str, Any]
    similarity: float


def cache_key(document_id: uuid.UUID) -> str:
    """One list per document. The prompt version is in the key, so new wording starts fresh."""
    return f"semcache:{prompts.PROMPT_VERSION}:{document_id}"


def meaning_signature(question: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return the numbers and negation words in a question.

    Two questions may share a cached answer only if these match: "24 months" is not
    "36 months", and "covered" is not "not covered".
    """
    lowered = question.lower().replace("'", "")
    numbers = frozenset(number.replace(",", ".") for number in NUMBER.findall(lowered))
    negations = frozenset(word for word in WORD.findall(lowered) if word in NEGATIONS)
    return numbers, negations


def encode_vector(vector: list[float]) -> str:
    """Pack a vector into a short text, much smaller than a JSON list of floats."""
    return base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode("ascii")


def decode_vector(text: str) -> np.ndarray:
    """Unpack a vector written by encode_vector."""
    return np.frombuffer(base64.b64decode(text), dtype=np.float32)


async def embed_question(question: str, settings: Settings) -> list[float] | None:
    """Return the question's vector, or None if it cannot be computed (the cache is skipped)."""
    try:
        # Model work uses the CPU, so it runs in a thread to keep other requests moving.
        return await asyncio.to_thread(
            embeddings.embed_query, question, settings.embedding_model_dir
        )
    except Exception as error:
        logger.warning("semantic cache skipped: %s", type(error).__name__)
        return None


def best_match(
    entries: list[dict[str, Any]], question: str, vector: list[float], threshold: float
) -> CachedAnswer | None:
    """Return the most similar stored answer that passes the similarity and meaning checks."""
    wanted_signature = meaning_signature(question)
    query = np.asarray(vector, dtype=np.float32)
    best: CachedAnswer | None = None
    for entry in entries:
        # Vectors are normalised, so the dot product is the cosine similarity.
        similarity = float(np.dot(query, decode_vector(entry["vector"])))
        if similarity < threshold or (best and similarity <= best.similarity):
            continue
        if meaning_signature(entry["question"]) != wanted_signature:
            continue
        best = CachedAnswer(entry["answer"], entry["sources"], similarity)
    return best


async def lookup(
    document_id: uuid.UUID, question: str, vector: list[float], settings: Settings
) -> CachedAnswer | None:
    """Return a cached answer for a question about this document, or None."""
    try:
        async with asyncio.timeout(redis_client.OPTIONAL_TIMEOUT_SECONDS):
            stored = await redis_client.get_redis().lrange(cache_key(document_id), 0, -1)
        entries = [json.loads(item) for item in stored]
    except (RedisError, ValueError, TimeoutError) as error:
        logger.warning("semantic cache unreadable: %s", type(error).__name__)
        return None
    return best_match(entries, question, vector, settings.cache_similarity_threshold)


async def store(
    document_id: uuid.UUID,
    question: str,
    vector: list[float],
    answer: str,
    sources: dict[str, Any],
    settings: Settings,
) -> None:
    """Remember a verified answer. Only call this for answers that passed the citation check."""
    key = cache_key(document_id)
    entry = {
        "question": question,
        "vector": encode_vector(vector),
        "answer": answer,
        "sources": sources,
    }
    try:
        # A transaction, so the list can never be left without its size limit or expiry.
        async with asyncio.timeout(redis_client.OPTIONAL_TIMEOUT_SECONDS):
            async with redis_client.get_redis().pipeline(transaction=True) as commands:
                commands.rpush(key, json.dumps(entry))
                commands.ltrim(key, -MAX_ENTRIES_PER_DOCUMENT, -1)
                commands.expire(key, settings.cache_ttl_seconds)
                await commands.execute()
    except (RedisError, TimeoutError) as error:
        logger.warning("semantic cache not saved: %s", type(error).__name__)
