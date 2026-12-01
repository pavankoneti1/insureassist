"""Tests for chat history and question rewriting. Redis and the model are faked."""
import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import redis_client
from app.core.config import Settings
from app.llm import gateway
from app.rag import history, pipeline, prompts, retriever, rewriter

SESSION_ID, DOCUMENT_ID = uuid.uuid4(), uuid.uuid4()
TURNS = [history.Turn("Waiting period for existing diseases?", "24 months [1].")]


def fake_redis(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    """A client and the command pipeline it hands out."""
    commands = MagicMock()
    commands.execute = AsyncMock()
    client = MagicMock()
    client.lrange = AsyncMock(return_value=[])
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=commands)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(redis_client, "get_redis", lambda: client)
    return client, commands


def fake_model(monkeypatch: pytest.MonkeyPatch, *pieces: object) -> MagicMock:
    """A gateway that yields the pieces, raising any exception among them."""

    async def reply(_messages: list, _settings: Settings) -> AsyncIterator[str]:
        """Stream the pieces."""
        for item in pieces:
            if isinstance(item, Exception):
                raise item
            yield item

    model = MagicMock(side_effect=reply)
    monkeypatch.setattr(gateway, "stream_reply", model)
    return model


def rewrite(question: str, turns: list[history.Turn]) -> str:
    """Run the rewriter."""
    return asyncio.run(rewriter.rewrite_question(question, turns, Settings(_env_file=None)))


def test_history_is_separate_for_each_session_and_policy() -> None:
    """The key holds both IDs."""
    key = history.history_key(SESSION_ID, DOCUMENT_ID)

    assert str(SESSION_ID) in key and str(DOCUMENT_ID) in key
    assert key != history.history_key(SESSION_ID, uuid.uuid4())


def test_recent_turns_are_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the newest turns are requested, as bytes from Redis."""
    client, _ = fake_redis(monkeypatch)
    client.lrange.return_value = [json.dumps({"question": "q", "answer": "a"}).encode()]

    turns = asyncio.run(history.load_turns(SESSION_ID, DOCUMENT_ID))

    assert turns == [history.Turn("q", "a")]
    assert client.lrange.await_args.args[1:] == (-history.MAX_TURNS, -1)


def test_saving_limits_length_count_and_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Append, trim and expiry run in one transaction."""
    client, commands = fake_redis(monkeypatch)

    asyncio.run(history.save_turn(SESSION_ID, DOCUMENT_ID, history.Turn("q", "a" * 5000)))

    key = history.history_key(SESSION_ID, DOCUMENT_ID)
    client.pipeline.assert_called_once_with(transaction=True)
    stored = json.loads(commands.rpush.call_args.args[1])
    assert len(stored["answer"]) == history.MAX_STORED_ANSWER_CHARACTERS
    commands.ltrim.assert_called_once_with(key, -history.MAX_TURNS, -1)
    commands.expire.assert_called_once_with(key, history.EXPIRY_SECONDS)
    commands.execute.assert_awaited_once()


def test_chat_works_without_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Redis outage loses history but raises nothing."""
    client, commands = fake_redis(monkeypatch)
    client.lrange.side_effect = RedisConnectionError("down")
    commands.execute.side_effect = RedisConnectionError("down")

    assert asyncio.run(history.load_turns(SESSION_ID, DOCUMENT_ID)) == []
    asyncio.run(history.save_turn(SESSION_ID, DOCUMENT_ID, TURNS[0]))


def test_first_question_is_not_sent_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """No history means nothing to rewrite and no cost."""
    model = fake_model(monkeypatch)

    assert rewrite("What is covered?", []) == "What is covered?"
    model.assert_not_called()


def test_follow_up_is_rewritten_with_the_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first line of the reply, without quotes, becomes the question."""
    model = fake_model(monkeypatch, '"Can the waiting period ', 'be reduced?"\nextra')

    assert rewrite("Can it be reduced?", TURNS) == "Can the waiting period be reduced?"
    system, user = model.call_args.args[0]
    assert system["content"] == prompts.REWRITE_SYSTEM_PROMPT
    assert TURNS[0].question in user["content"]
    assert user["content"].endswith("Follow-up question: Can it be reduced?")


def test_long_earlier_answers_are_shortened() -> None:
    """History does not waste tokens."""
    messages = prompts.build_rewrite_messages("q", [history.Turn("q1", "z" * 5000)])

    assert messages[1]["content"].count("z") == prompts.MAX_ANSWER_CHARACTERS_IN_REWRITE


@pytest.mark.parametrize(
    "reply",
    [
        ("",),
        ("   \n",),
        ("x" * 1001,),
        (gateway.LLMUnavailableError("down"),),
        ("Can the", gateway.LLMInterruptedError("cut")),
    ],
    ids=["empty", "blank", "too long", "unavailable", "interrupted"],
)
def test_original_question_is_used_when_rewriting_fails(
    monkeypatch: pytest.MonkeyPatch, reply: tuple
) -> None:
    """A bad rewrite never blocks the answer."""
    fake_model(monkeypatch, *reply)

    assert rewrite("Can it be reduced?", TURNS) == "Can it be reduced?"


def test_pipeline_searches_and_answers_the_rewritten_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Search and the answer prompt both use the standalone question."""
    monkeypatch.setattr(
        rewriter, "rewrite_question", AsyncMock(return_value="Standalone question?")
    )
    chunk = retriever.RetrievedChunk(DOCUMENT_ID, "p.pdf", 1, 1, 1, None, "text", 0.5)
    retrieve = AsyncMock(return_value=[chunk])
    monkeypatch.setattr(retriever, "retrieve", retrieve)
    model = fake_model(monkeypatch, "Yes [1].")

    async def run() -> None:
        """Consume the pipeline."""
        async for _ in pipeline.stream_answer(
            AsyncMock(), DOCUMENT_ID, " Can it? ", Settings(_env_file=None), TURNS
        ):
            pass

    asyncio.run(run())

    assert rewriter.rewrite_question.await_args.args[:2] == ("Can it?", TURNS)
    assert retrieve.await_args.args[2] == "Standalone question?"
    assert model.call_args.args[0][1]["content"].endswith("Question: Standalone question?")


def test_bad_question_is_rejected_before_any_model_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation comes first."""
    model = fake_model(monkeypatch)

    async def run() -> None:
        """Consume the pipeline."""
        async for _ in pipeline.stream_answer(
            AsyncMock(), DOCUMENT_ID, "  ", Settings(_env_file=None), TURNS
        ):
            pass

    with pytest.raises(ValueError):
        asyncio.run(run())

    model.assert_not_called()
