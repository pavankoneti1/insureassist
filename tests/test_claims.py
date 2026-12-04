"""Tests for POST /claims/triage. The database and the agent are faked: no model is called."""
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.agent import triage
from app.core.config import Settings, get_settings
from app.db import session
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.main import create_app
from app.rag.prompts import MAX_INCIDENT_CHARACTERS, TRIAGE_PROMPT_VERSION

DOCUMENT_ID = uuid.uuid4()
INCIDENT = "Policy is 30 months old and I need cataract surgery."
RESULT = triage.TriageResult(
    decision=triage.Decision.LIKELY_COVERED,
    reasoning="Covered by chunk-1.",
    cited_clauses=[triage.CitedClause(id="chunk-1", label="Eye", pages="3", text="Covered.")],
    tool_calls=[triage.ToolCallRecord(step=1, tool="search_policy", arguments="{}", ok=True)],
    steps_used=2,
)


@pytest.fixture
def agent(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Replace the agent, so no model is called. Returns the recorder."""
    fake = AsyncMock(return_value=RESULT)
    monkeypatch.setattr(triage, "triage_claim", fake)
    return fake


def client(
    document_status: DocumentStatus | None = DocumentStatus.READY, raise_errors: bool = True
) -> tuple[TestClient, MagicMock]:
    """An app whose database holds one document, or none."""
    database = MagicMock()
    found = None if document_status is None else Document(status=document_status)
    database.get = AsyncMock(return_value=found)
    application = create_app()
    application.dependency_overrides[session.get_session] = lambda: database
    application.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    return TestClient(application, raise_server_exceptions=raise_errors), database


def check(test_client: TestClient, **changes: object) -> object:
    """Post an incident."""
    body = {"document_id": str(DOCUMENT_ID), "incident": INCIDENT} | changes
    return test_client.post("/claims/triage", json=body)


def test_a_ready_policy_gets_the_agents_opinion(agent: AsyncMock) -> None:
    """The result comes back whole, and the agent is bound to the requested document."""
    test_client, database = client()

    response = check(test_client)

    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "likely_covered"
    assert body["cited_clauses"] == [
        {"id": "chunk-1", "label": "Eye", "pages": "3", "text": "Covered."}
    ]
    assert body["tool_calls"][0] == {
        "step": 1,
        "tool": "search_policy",
        "arguments": "{}",
        "ok": True,
    }
    assert body["steps_used"] == 2
    assert body["prompt_version"] == TRIAGE_PROMPT_VERSION
    arguments = agent.await_args.args
    assert arguments[0] is database
    assert arguments[1] == DOCUMENT_ID
    assert arguments[2] == INCIDENT


def test_an_unknown_document_is_404_and_costs_no_quota(agent: AsyncMock) -> None:
    """Checked before the agent runs."""
    response = check(client(None)[0])

    assert response.status_code == 404
    agent.assert_not_awaited()


@pytest.mark.parametrize(
    "document_status",
    [DocumentStatus.QUEUED, DocumentStatus.PROCESSING, DocumentStatus.FAILED],
)
def test_a_document_that_is_not_ready_is_409(
    agent: AsyncMock, document_status: DocumentStatus
) -> None:
    """There is nothing to search yet."""
    response = check(client(document_status)[0])

    assert response.status_code == 409
    assert document_status.value in response.json()["detail"]
    agent.assert_not_awaited()


@pytest.mark.parametrize(
    "error",
    [gateway.LLMQuotaExhaustedError("limit reached"), gateway.LLMUnavailableError("models down")],
    ids=["daily limit", "outage"],
)
def test_model_trouble_is_a_503_with_our_message(agent: AsyncMock, error: Exception) -> None:
    """The user is told to try again later, without provider details."""
    agent.side_effect = error

    response = check(client()[0])

    assert response.status_code == 503
    assert response.json()["detail"] == str(error)


def test_an_unexpected_failure_is_a_plain_500(agent: AsyncMock) -> None:
    """No internal text leaks to the caller."""
    agent.side_effect = KeyError("secret internal detail")

    response = check(client(raise_errors=False)[0])

    assert response.status_code == 500
    assert "secret" not in response.text


@pytest.mark.parametrize(
    "changes",
    [
        {"incident": ""},
        {"incident": "   \n "},
        {"incident": "x" * (MAX_INCIDENT_CHARACTERS + 1)},
        {"document_id": "not-a-uuid"},
    ],
    ids=["empty", "blank", "too long", "bad id"],
)
def test_bad_requests_are_rejected_before_anything_runs(
    agent: AsyncMock, changes: dict[str, object]
) -> None:
    """Validation happens first: no lookup and no model call."""
    test_client, database = client()

    response = check(test_client, **changes)

    assert response.status_code == 422
    agent.assert_not_awaited()
    database.get.assert_not_awaited()


def test_missing_fields_are_rejected(agent: AsyncMock) -> None:
    """Both fields are required."""
    test_client, _ = client()

    no_document = {"incident": INCIDENT}
    no_incident = {"document_id": str(DOCUMENT_ID)}
    assert test_client.post("/claims/triage", json=no_document).status_code == 422
    assert test_client.post("/claims/triage", json=no_incident).status_code == 422
    agent.assert_not_awaited()


def test_the_endpoint_is_documented() -> None:
    """It appears in the API docs, with its error statuses."""
    schema = client()[0].get("/openapi.json").json()

    operation = schema["paths"]["/claims/triage"]["post"]
    assert {"404", "409", "503"} <= set(operation["responses"])
