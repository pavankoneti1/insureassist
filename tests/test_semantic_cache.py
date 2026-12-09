"""Tests for the semantic cache and how /chat uses it. Redis, model and pipeline are faked."""
import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import redis_client
from app.core.config import Settings, get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.main import create_app
from app.rag import history, pipeline, prompts, semantic_cache

DOCUMENT_ID = uuid.uuid4()
SETTINGS = Settings(_env_file=None)
VECTOR = [1.0, 0.0, 0.0]
SOURCES = {"citations": [], "invalid_numbers": [], "not_found": False, "warning": None}
GOOD = pipeline.AnswerCheck([], [], False, None)
NOT_FOUND = pipeline.AnswerCheck([], [], True, None)
WARNED = pipeline.AnswerCheck([], [], False, pipeline.NO_SOURCE_WARNING)


def entry(question: str, vector: list[float], answer: str = "24 months [1].") -> dict:
    """A stored cache entry."""
    return {
        "question": question,
        "vector": semantic_cache.encode_vector(vector),
        "answer": answer,
        "sources": SOURCES,
    }


def test_vectors_survive_packing() -> None:
    """Packing a vector into text and back keeps its values."""
    restored = semantic_cache.decode_vector(semantic_cache.encode_vector([0.25, -0.5, 1.0]))

    assert restored.tolist() == [0.25, -0.5, 1.0]


def test_signature_finds_numbers_and_negations() -> None:
    """The two things that flip a question's meaning are picked out."""
    numbers, negations = semantic_cache.meaning_signature("Isn't a 24 month wait NOT covered?")

    assert numbers == {"24"}
    assert negations == {"isnt", "not"}


def test_similar_question_above_threshold_is_a_hit() -> None:
    """Same meaning, same numbers: the stored answer is reused."""
    stored = [entry("What is the waiting period?", [1.0, 0.0])]

    hit = semantic_cache.best_match(stored, "How long is the waiting period?", [0.99, 0.14], 0.95)

    assert hit is not None
    assert hit.answer == "24 months [1]."
    assert hit.similarity > 0.95


def test_question_below_threshold_is_a_miss() -> None:
    """Related but different questions do not share answers."""
    stored = [entry("What is the waiting period?", [1.0, 0.0])]

    assert semantic_cache.best_match(stored, "Is dental covered?", [0.8, 0.6], 0.95) is None


def test_negation_blocks_a_near_identical_question() -> None:
    """High similarity is not enough: "covered" and "not covered" must not share an answer."""
    stored = [entry("Is maternity covered?", [1.0, 0.0])]

    assert semantic_cache.best_match(stored, "Is maternity not covered?", [1.0, 0.0], 0.95) is None


def test_different_numbers_block_a_hit() -> None:
    """A 24 month question and a 36 month question are different questions."""
    stored = [entry("Is cataract covered after 24 months?", [1.0, 0.0])]

    miss = semantic_cache.best_match(
        stored, "Is cataract covered after 36 months?", [1.0, 0.0], 0.95
    )

    assert miss is None


def test_the_most_similar_passing_entry_wins() -> None:
    """With two good matches, the closer one is returned."""
    stored = [
        entry("Waiting period?", [0.97, 0.243], "far"),
        entry("What is the waiting period?", [1.0, 0.0], "near"),
    ]

    hit = semantic_cache.best_match(stored, "The waiting period?", [1.0, 0.0], 0.95)

    assert hit is not None
    assert hit.answer == "near"


def fake_redis(monkeypatch: pytest.MonkeyPatch, stored: list[dict] | Exception) -> MagicMock:
    """A Redis whose list holds the entries (or raises), with a recording pipeline."""
    commands = MagicMock()
    commands.execute = AsyncMock()
    client = MagicMock()
    if isinstance(stored, Exception):
        client.lrange = AsyncMock(side_effect=stored)
    else:
        client.lrange = AsyncMock(return_value=[json.dumps(item).encode() for item in stored])
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=commands)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=False)
    client.commands = commands
    monkeypatch.setattr(redis_client, "get_redis", lambda: client)
    return client


def test_lookup_reads_this_documents_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hit comes from the document's own key, which includes the prompt version."""
    client = fake_redis(monkeypatch, [entry("What is the waiting period?", VECTOR)])

    hit = asyncio.run(
        semantic_cache.lookup(DOCUMENT_ID, "What is the waiting period?", VECTOR, SETTINGS)
    )

    assert hit is not None
    client.lrange.assert_awaited_once_with(
        f"semcache:{prompts.PROMPT_VERSION}:{DOCUMENT_ID}", 0, -1
    )


def test_lookup_fails_open_when_redis_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Redis outage is a miss, not an error."""
    fake_redis(monkeypatch, RedisConnectionError("down"))

    assert asyncio.run(semantic_cache.lookup(DOCUMENT_ID, "q", VECTOR, SETTINGS)) is None


def test_store_trims_the_list_and_sets_an_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The list stays short and old entries expire."""
    client = fake_redis(monkeypatch, [])

    asyncio.run(
        semantic_cache.store(DOCUMENT_ID, "q?", VECTOR, "answer [1]", SOURCES, SETTINGS)
    )

    key = f"semcache:{prompts.PROMPT_VERSION}:{DOCUMENT_ID}"
    client.commands.ltrim.assert_called_once_with(key, -semantic_cache.MAX_ENTRIES_PER_DOCUMENT, -1)
    client.commands.expire.assert_called_once_with(key, SETTINGS.cache_ttl_seconds)
    saved = json.loads(client.commands.rpush.call_args.args[1])
    assert saved["answer"] == "answer [1]"


def test_store_does_not_raise_when_redis_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Failing to remember an answer must not fail the question."""
    client = fake_redis(monkeypatch, [])
    client.commands.execute.side_effect = RedisConnectionError("down")

    asyncio.run(semantic_cache.store(DOCUMENT_ID, "q?", VECTOR, "a [1]", SOURCES, SETTINGS))


@pytest.mark.parametrize("threshold", [0, 1.5, -0.1])
def test_threshold_must_be_between_zero_and_one(threshold: float) -> None:
    """A mistyped threshold stops the app at startup."""
    with pytest.raises(ValueError):
        Settings(_env_file=None, cache_similarity_threshold=threshold)


# --- how /chat uses the cache ---


@pytest.fixture
def chat_setup(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Fake history, database, embedding, cache lookup/store and pipeline. Returns the fakes."""
    fakes = {
        "save_turn": AsyncMock(),
        "lookup": AsyncMock(return_value=None),
        "store": AsyncMock(),
        "pipeline_calls": [],
    }
    monkeypatch.setattr(history, "load_turns", AsyncMock(return_value=[]))
    monkeypatch.setattr(history, "save_turn", fakes["save_turn"])
    monkeypatch.setattr(session, "get_engine", MagicMock())
    monkeypatch.setattr(semantic_cache, "embed_question", AsyncMock(return_value=VECTOR))
    monkeypatch.setattr(semantic_cache, "lookup", fakes["lookup"])
    monkeypatch.setattr(semantic_cache, "store", fakes["store"])
    return fakes


def fake_pipeline(monkeypatch: pytest.MonkeyPatch, calls: list, *items: object) -> None:
    """The pipeline yields the items and records that it was called."""

    async def answer(*arguments: object) -> AsyncIterator[object]:
        calls.append(arguments)
        for item in items:
            yield item

    monkeypatch.setattr(pipeline, "stream_answer", answer)


def post_question(question: str = "Waiting period?") -> list[tuple[str, dict]]:
    """Ask through the real app, with the cache switched on."""
    database = MagicMock()
    database.get = AsyncMock(return_value=Document(status=DocumentStatus.READY))
    application = create_app()
    application.dependency_overrides[session.get_session] = lambda: database
    application.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    response = TestClient(application).post(
        "/chat", json={"document_id": str(DOCUMENT_ID), "question": question}
    )
    parsed = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        parsed.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


def test_a_hit_replays_the_answer_without_calling_the_pipeline(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """A cache hit sends the usual events and spends no model call, but still saves history."""
    chat_setup["lookup"].return_value = semantic_cache.CachedAnswer("24 months [1].", SOURCES, 0.97)
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], "never", GOOD)

    received = post_question()

    assert [name for name, _ in received] == ["session", "token", "sources", "done"]
    assert received[1][1] == {"text": "24 months [1]."}
    assert received[2][1] == SOURCES
    assert chat_setup["pipeline_calls"] == []
    assert chat_setup["save_turn"].await_args.args[2] == history.Turn(
        "Waiting period?", "24 months [1]."
    )
    chat_setup["store"].assert_not_awaited()


def test_a_miss_answers_normally_and_stores_the_verified_answer(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """After a fresh, verified answer the cache learns it."""
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], "24 months [1].", GOOD)

    post_question()

    assert len(chat_setup["pipeline_calls"]) == 1
    document_id, question, vector, answer, sources, _ = chat_setup["store"].await_args.args
    assert (document_id, question, vector, answer) == (
        DOCUMENT_ID, "Waiting period?", VECTOR, "24 months [1]."
    )
    assert sources["warning"] is None


def test_unverified_answers_are_never_cached(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """A warned answer would be repeated to everyone, so it is not stored."""
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], "36 months", WARNED)

    post_question()

    chat_setup["store"].assert_not_awaited()


def test_not_found_answers_are_never_cached(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """"Not found" can be bad retrieval luck, so it is asked again next time."""
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], prompts.NOT_FOUND_REPLY, NOT_FOUND)

    post_question()

    chat_setup["store"].assert_not_awaited()


def test_follow_up_questions_skip_the_cache(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """With earlier turns the same words mean something else, so no lookup and no store."""
    monkeypatch.setattr(
        history, "load_turns", AsyncMock(return_value=[history.Turn("Cataract?", "A [1].")])
    )
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], "36 months [1].", GOOD)

    post_question("What about abroad?")

    chat_setup["lookup"].assert_not_awaited()
    chat_setup["store"].assert_not_awaited()
    assert len(chat_setup["pipeline_calls"]) == 1


def test_no_vector_means_the_cache_is_skipped(
    monkeypatch: pytest.MonkeyPatch, chat_setup: dict
) -> None:
    """If the model cannot embed the question, it is answered the normal way."""
    monkeypatch.setattr(semantic_cache, "embed_question", AsyncMock(return_value=None))
    fake_pipeline(monkeypatch, chat_setup["pipeline_calls"], "24 months [1].", GOOD)

    post_question()

    chat_setup["lookup"].assert_not_awaited()
    chat_setup["store"].assert_not_awaited()
