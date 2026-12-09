"""Recent chat turns, kept in Redis per chat session and policy.

History is a convenience: if Redis is unavailable, the chat still answers without it.
"""
import asyncio
import json
import logging
import uuid
from dataclasses import asdict, dataclass

from redis.exceptions import RedisError

from app.core import redis_client

MAX_TURNS = 6
EXPIRY_SECONDS = 24 * 60 * 60
# Long answers are shortened: only the gist is needed to understand a follow-up.
MAX_STORED_ANSWER_CHARACTERS = 2000

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Turn:
    """One question and its answer."""

    question: str
    answer: str


def history_key(session_id: uuid.UUID, document_id: uuid.UUID) -> str:
    """Switching to another policy starts a separate history."""
    return f"chat:{session_id}:{document_id}"


async def load_turns(session_id: uuid.UUID, document_id: uuid.UUID) -> list[Turn]:
    """Return the most recent turns, oldest first. Empty if Redis cannot be read."""
    try:
        async with asyncio.timeout(redis_client.OPTIONAL_TIMEOUT_SECONDS):
            stored = await redis_client.get_redis().lrange(
                history_key(session_id, document_id), -MAX_TURNS, -1
            )
    except (RedisError, TimeoutError) as error:
        logger.warning("chat history unavailable", extra={"error": type(error).__name__})
        return []
    return [Turn(**json.loads(item)) for item in stored]


async def save_turn(session_id: uuid.UUID, document_id: uuid.UUID, turn: Turn) -> None:
    """Add a turn, keep only the newest ones and restart the expiry timer."""
    key = history_key(session_id, document_id)
    stored = Turn(turn.question, turn.answer[:MAX_STORED_ANSWER_CHARACTERS])
    try:
        # A transaction, so the list can never be left without its limit or expiry.
        async with asyncio.timeout(redis_client.OPTIONAL_TIMEOUT_SECONDS):
            async with redis_client.get_redis().pipeline(transaction=True) as commands:
                commands.rpush(key, json.dumps(asdict(stored)))
                commands.ltrim(key, -MAX_TURNS, -1)
                commands.expire(key, EXPIRY_SECONDS)
                await commands.execute()
    except (RedisError, TimeoutError) as error:
        logger.warning("chat history not saved", extra={"error": type(error).__name__})
