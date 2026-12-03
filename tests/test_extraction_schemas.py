"""Tests for the policy summary schema. It is the gate between model output and the database."""
import pytest
from pydantic import ValidationError

from app.ingestion import schemas
from app.ingestion.schemas import Exclusion, PolicySummary, WaitingPeriod

FULL_SUMMARY = """{
  "policy_number": "  P/123  ",
  "insurer": "Bajaj Allianz",
  "sum_insured": "Rs. 5,00,000",
  "waiting_periods": [{"condition": "Diabetes", "months": 24, "page": 9}],
  "exclusions": [{"code": "Excl 18", "title": "Cosmetic surgery", "page": 12}]
}"""


def test_full_summary_is_read_from_json_and_trimmed() -> None:
    """The text a model returns becomes typed objects, with stray spaces removed."""
    summary = PolicySummary.model_validate_json(FULL_SUMMARY)

    assert summary.policy_number == "P/123"
    assert summary.waiting_periods == [WaitingPeriod(condition="Diabetes", months=24, page=9)]
    assert summary.exclusions[0].code == "Excl 18"
    assert summary.exclusions[0].description == ""


def test_facts_the_policy_does_not_state_stay_empty() -> None:
    """A model that finds nothing must not be forced to invent something."""
    summary = PolicySummary.model_validate_json("{}")

    assert summary.policy_number is None
    assert summary.insurer is None
    assert summary.sum_insured is None
    assert summary.waiting_periods == []
    assert summary.exclusions == []


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"insurer": "A", "premium": 100}',
        '{"waiting_periods": [{"condition": "Asthma", "months": 12, "page": 1, "note": "x"}]}',
        '{"waiting_periods": [{"condition": "Asthma", "months": -1, "page": 1}]}',
        '{"waiting_periods": [{"condition": "Asthma", "months": 500, "page": 1}]}',
        '{"waiting_periods": [{"condition": "Asthma", "months": "soon", "page": 1}]}',
        '{"waiting_periods": [{"condition": "Asthma", "months": 12, "page": 0}]}',
        '{"waiting_periods": [{"condition": "  ", "months": 12, "page": 1}]}',
        '{"exclusions": [{"title": "War", "page": 0}]}',
        '{"exclusions": [{"description": "no title", "page": 3}]}',
        '{"exclusions": "none"}',
        "not json at all",
    ],
    ids=[
        "unknown field",
        "unknown field in a waiting period",
        "negative months",
        "absurd months",
        "months as words",
        "page zero",
        "blank condition",
        "exclusion page zero",
        "exclusion without title",
        "list expected",
        "not json",
    ],
)
def test_wrong_output_is_rejected(bad_json: str) -> None:
    """Each of these makes the extractor retry instead of storing nonsense."""
    with pytest.raises(ValidationError):
        PolicySummary.model_validate_json(bad_json)


def test_very_long_text_is_rejected() -> None:
    """A model that rambles cannot fill the database."""
    too_long = "x" * (schemas.SHORT_TEXT_LIMIT + 1)

    with pytest.raises(ValidationError):
        PolicySummary(insurer=too_long)
    with pytest.raises(ValidationError):
        Exclusion(title="War", description="x" * (schemas.LONG_TEXT_LIMIT + 1), page=1)


def test_lists_are_bounded() -> None:
    """One more than the limit is refused."""
    periods = [WaitingPeriod(condition="c", months=1, page=1)] * (schemas.MAX_WAITING_PERIODS + 1)

    with pytest.raises(ValidationError):
        PolicySummary(waiting_periods=periods)


def test_the_schema_can_be_sent_to_a_provider() -> None:
    """The gateway passes this class as response_format, which needs a JSON schema."""
    json_schema = PolicySummary.model_json_schema()

    assert set(json_schema["properties"]) == {
        "policy_number",
        "insurer",
        "sum_insured",
        "waiting_periods",
        "exclusions",
    }
