"""Tests for the summary queue: the SQL is inspected, the extractor and database are faked."""
import asyncio
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

from app.core.config import Settings
from app.db.models import ExtractionStatus
from app.ingestion import extractor, summaries
from app.ingestion.schemas import PolicySummary
from app.llm import gateway

POLICY_ID = uuid.uuid4()
DOCUMENT_ID = uuid.uuid4()
CLAIMED = summaries.ClaimedPolicy(POLICY_ID, DOCUMENT_ID)
SETTINGS = Settings(_env_file=None)
SUMMARY = PolicySummary.model_validate_json(
    '{"insurer": "Bajaj", "waiting_periods": [{"condition": "Asthma", "months": 24, "page": 3}],'
    ' "exclusions": [{"title": "War", "page": 4}]}'
)


def fake_database(first_row: object = None) -> AsyncMock:
    """A session whose statements return the given row."""
    database = AsyncMock()
    result = MagicMock()
    result.first.return_value = first_row
    database.execute.return_value = result
    return database


def executed_sql(database: AsyncMock) -> tuple[str, dict]:
    """The last executed statement as Postgres SQL, with its parameters."""
    compiled = database.execute.await_args.args[0].compile(dialect=postgresql.dialect())
    return str(compiled), compiled.params


# --- the SQL ---


def test_documents_without_a_row_get_a_pending_one() -> None:
    """Existing rows are left alone, and the work is saved."""
    database = fake_database()

    asyncio.run(summaries.queue_missing_policies(database))

    sql, params = executed_sql(database)
    # Only these two columns are set: status and attempts come from the table's defaults.
    assert sql.startswith("INSERT INTO policies (id, document_id) SELECT gen_random_uuid()")
    assert "WHERE documents.status = " in sql
    assert "ON CONFLICT (document_id) DO NOTHING" in sql
    assert params["status_1"] == "ready"
    database.commit.assert_awaited_once()


def test_claim_takes_one_due_row_without_waiting_for_locked_ones() -> None:
    """Two workers get different rows: the oldest due one, skipping any that is locked."""
    row = SimpleNamespace(id=POLICY_ID, document_id=DOCUMENT_ID)
    database = fake_database(row)

    claimed = asyncio.run(summaries.claim_next_policy(database))

    assert claimed == CLAIMED
    sql, params = executed_sql(database)
    assert sql.startswith("UPDATE policies SET extraction_status=")
    assert "FOR UPDATE SKIP LOCKED" in sql
    assert "ORDER BY policies.created_at, policies.id" in sql
    assert "LIMIT " in sql
    assert "policies.retry_after <= now()" in sql
    assert "policies.updated_at < now() -" in sql
    assert "RETURNING policies.id, policies.document_id" in sql
    assert {"pending", "waiting", "processing"} <= set(params.values())
    database.commit.assert_awaited_once()


def test_claim_returns_nothing_when_no_summary_is_due() -> None:
    """The sweep ends when the queue is empty."""
    assert asyncio.run(summaries.claim_next_policy(fake_database(None))) is None


def test_done_stores_the_facts_and_clears_the_retry_state() -> None:
    """Lists are stored as plain JSON, and old errors and retry times disappear."""
    database = fake_database()

    asyncio.run(summaries.mark_done(database, POLICY_ID, SUMMARY))

    sql, params = executed_sql(database)
    assert params["extraction_status"] == "done"
    assert params["insurer"] == "Bajaj"
    assert params["waiting_periods"] == [{"condition": "Asthma", "months": 24, "page": 3}]
    assert params["exclusions"][0]["title"] == "War"
    assert params["retry_after"] is None
    assert params["error_message"] is None
    assert "attempts" not in params
    database.commit.assert_awaited_once()


def test_waiting_sets_a_retry_time_and_uses_no_attempt() -> None:
    """A reached daily limit is not the policy's fault."""
    database = fake_database()

    asyncio.run(summaries.mark_waiting(database, POLICY_ID, "limit reached"))

    sql, params = executed_sql(database)
    assert params["extraction_status"] == "waiting"
    assert params["error_message"] == "limit reached"
    assert "retry_after=(now() + " in sql
    assert "attempts" not in sql


def test_a_failed_attempt_is_counted_and_decided_in_one_statement() -> None:
    """Back to pending, or failed for good: one UPDATE, so two workers cannot both retry."""
    database = fake_database()

    asyncio.run(summaries.record_failed_attempt(database, POLICY_ID, "bad reply"))

    sql, params = executed_sql(database)
    assert "attempts=(policies.attempts + " in sql
    assert "CASE WHEN (policies.attempts + " in sql
    assert params["error_message"] == "bad reply"
    assert {"failed", "pending"} <= set(params.values())
    assert summaries.MAX_ATTEMPTS in params.values()


# --- one policy ---


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    """Replace every database change and the extractor with recorders."""
    fakes = {
        "extract": AsyncMock(return_value=SUMMARY),
        "mark_done": AsyncMock(),
        "mark_waiting": AsyncMock(),
        "record_failed_attempt": AsyncMock(),
    }
    monkeypatch.setattr(summaries.extractor, "extract_summary", fakes["extract"])
    for name in ("mark_done", "mark_waiting", "record_failed_attempt"):
        monkeypatch.setattr(summaries, name, fakes[name])
    return fakes


def process(database: AsyncMock | None = None) -> ExtractionStatus:
    """Process the claimed policy."""
    return asyncio.run(summaries.process_policy(database or AsyncMock(), CLAIMED, SETTINGS))


def test_a_good_extraction_is_stored(recorded: dict[str, AsyncMock]) -> None:
    """The summary goes to the database and the policy is done."""
    assert process() == ExtractionStatus.DONE

    assert recorded["mark_done"].await_args.args[1:] == (POLICY_ID, SUMMARY)
    recorded["mark_waiting"].assert_not_awaited()
    recorded["record_failed_attempt"].assert_not_awaited()


def test_a_reached_limit_makes_the_policy_wait(recorded: dict[str, AsyncMock]) -> None:
    """No attempt is used, and the reason is ours, not the provider's."""
    recorded["extract"].side_effect = gateway.LLMQuotaExhaustedError("secret provider text")
    database = AsyncMock()

    assert process(database) == ExtractionStatus.WAITING

    database.rollback.assert_awaited_once()
    assert recorded["mark_waiting"].await_args.args[1:] == (POLICY_ID, summaries.LIMIT_REASON)
    recorded["record_failed_attempt"].assert_not_awaited()


def test_a_provider_outage_also_waits(recorded: dict[str, AsyncMock]) -> None:
    """Models that are down are not the policy's fault either."""
    recorded["extract"].side_effect = gateway.LLMUnavailableError("down")

    assert process() == ExtractionStatus.WAITING

    assert recorded["mark_waiting"].await_args.args[2] == summaries.UNAVAILABLE_REASON


def test_unusable_replies_cost_an_attempt(recorded: dict[str, AsyncMock]) -> None:
    """The extractor's own message is stored, and the policy goes back in the queue."""
    recorded["extract"].side_effect = extractor.ExtractionError("replies were not valid")

    assert process() == ExtractionStatus.PENDING

    assert recorded["record_failed_attempt"].await_args.args[1:] == (
        POLICY_ID,
        "replies were not valid",
    )
    recorded["mark_waiting"].assert_not_awaited()


def test_a_crash_is_recorded_without_its_message(
    recorded: dict[str, AsyncMock], caplog: pytest.LogCaptureFixture
) -> None:
    """A bug costs an attempt, and no internal error text is stored for users to see."""
    recorded["extract"].side_effect = KeyError("secret internal detail")
    database = AsyncMock()

    assert process(database) == ExtractionStatus.PENDING

    database.rollback.assert_awaited_once()
    stored = recorded["record_failed_attempt"].await_args.args[2]
    assert stored == summaries.UNEXPECTED_REASON
    assert "secret" not in stored
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_logs_have_counts_but_no_policy_text(
    recorded: dict[str, AsyncMock], caplog: pytest.LogCaptureFixture
) -> None:
    """Only IDs and numbers."""
    caplog.set_level(logging.INFO, logger="app.ingestion.summaries")

    process()

    record = caplog.records[-1]
    assert (record.waiting_periods, record.exclusions) == (1, 1)
    assert "Bajaj" not in " ".join(str(vars(item)) for item in caplog.records)


# --- the sweep ---


@pytest.fixture
def sweep_steps(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Fake the queue, so each test only decides what claims and processing return."""
    steps = SimpleNamespace(
        queue_missing=AsyncMock(),
        claim=AsyncMock(),
        process=AsyncMock(),
    )
    monkeypatch.setattr(summaries, "queue_missing_policies", steps.queue_missing)
    monkeypatch.setattr(summaries, "claim_next_policy", steps.claim)
    monkeypatch.setattr(summaries, "process_policy", steps.process)
    return steps


def sweep(limit: int = summaries.MAX_PER_SWEEP) -> summaries.SweepResult:
    """Run a sweep."""
    return asyncio.run(summaries.run_sweep(AsyncMock(), SETTINGS, limit))


def test_sweep_creates_missing_rows_then_works_until_the_queue_is_empty(
    sweep_steps: SimpleNamespace,
) -> None:
    """Every due summary is processed, and the sweep counts what happened."""
    sweep_steps.claim.side_effect = [CLAIMED, CLAIMED, CLAIMED, None]
    sweep_steps.process.side_effect = [
        ExtractionStatus.DONE,
        ExtractionStatus.PENDING,
        ExtractionStatus.DONE,
    ]

    result = sweep()

    assert result == summaries.SweepResult(extracted=2, rejected=1, stopped_early=False)
    sweep_steps.queue_missing.assert_awaited_once()
    assert sweep_steps.process.await_count == 3


def test_sweep_stops_at_the_first_refusal(sweep_steps: SimpleNamespace) -> None:
    """The next policy would be refused too, and each try uses up quota."""
    sweep_steps.claim.return_value = CLAIMED
    sweep_steps.process.side_effect = [ExtractionStatus.DONE, ExtractionStatus.WAITING]

    result = sweep()

    assert result == summaries.SweepResult(extracted=1, rejected=0, stopped_early=True)
    assert sweep_steps.process.await_count == 2


def test_sweep_is_bounded(sweep_steps: SimpleNamespace) -> None:
    """One sweep cannot hold the worker for long, however long the queue is."""
    sweep_steps.claim.return_value = CLAIMED
    sweep_steps.process.return_value = ExtractionStatus.DONE

    result = sweep(limit=3)

    assert result.extracted == 3
    assert sweep_steps.claim.await_count == 3


def test_an_empty_queue_does_nothing(sweep_steps: SimpleNamespace) -> None:
    """No model call and no error."""
    sweep_steps.claim.return_value = None

    assert sweep() == summaries.SweepResult()
    sweep_steps.process.assert_not_awaited()


def test_retry_timing_fits_the_daily_limit() -> None:
    """A waiting policy is retried within a day, and an abandoned one is noticed quickly."""
    assert summaries.RETRY_DELAY.total_seconds() <= 24 * 3600
    assert summaries.STALE_AFTER.total_seconds() < summaries.RETRY_DELAY.total_seconds()
