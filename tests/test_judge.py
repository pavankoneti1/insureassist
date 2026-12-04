"""Tests for the judge. The model is replaced by canned replies."""

import asyncio
import json
import uuid
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.llm import gateway
from app.rag.retriever import RetrievedChunk
from evals import judge

CHUNKS = [RetrievedChunk(uuid.uuid4(), "p.pdf", 0, 7, 7, None, "PED waits 24 months.", 1.0)]
SETTINGS = Settings(_env_file=None)


def fake_judge(monkeypatch: pytest.MonkeyPatch, reply: dict) -> AsyncMock:
    """The model replies with this JSON."""
    model = AsyncMock(return_value=json.dumps(reply))
    monkeypatch.setattr(gateway, "complete_json", model)
    return model


def test_faithfulness_is_the_share_of_supported_claims(monkeypatch: pytest.MonkeyPatch) -> None:
    model = fake_judge(
        monkeypatch,
        {
            "claims": [
                {"claim": "PED waits 24 months", "supported": True},
                {"claim": "Cover is cashless", "supported": False},
            ]
        },
    )

    answer = "24 months [1]. Cashless."
    score = asyncio.run(judge.judge_faithfulness("Q?", answer, CHUNKS, SETTINGS))

    assert score == 0.5
    messages, _settings, schema, max_tokens = model.await_args.args
    assert schema is judge.FaithfulnessVerdict
    assert max_tokens == judge.JUDGE_MAX_OUTPUT_TOKENS
    assert messages[0]["content"] == judge.FAITHFULNESS_SYSTEM_PROMPT
    assert "PED waits 24 months." in messages[1]["content"]
    assert answer in messages[1]["content"]


def test_an_answer_without_claims_has_no_faithfulness_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_judge(monkeypatch, {"claims": []})

    assert asyncio.run(judge.judge_faithfulness("Q?", "A", CHUNKS, SETTINGS)) is None


@pytest.mark.parametrize(("verdict", "score"), [("fully", 1.0), ("partly", 0.5), ("no", 0.0)])
def test_relevancy_verdicts_become_scores(
    monkeypatch: pytest.MonkeyPatch, verdict: str, score: float
) -> None:
    fake_judge(monkeypatch, {"verdict": verdict})

    assert asyncio.run(judge.judge_relevancy("Q?", "A", SETTINGS)) == score


def test_an_unknown_verdict_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A judge that invents a grade must not be silently turned into a number."""
    fake_judge(monkeypatch, {"verdict": "maybe"})

    with pytest.raises(ValueError):
        asyncio.run(judge.judge_relevancy("Q?", "A", SETTINGS))


def test_excerpts_are_numbered_from_one() -> None:
    text = judge.format_excerpts(CHUNKS * 2)

    assert '<excerpt number="1">' in text
    assert '<excerpt number="2">' in text
