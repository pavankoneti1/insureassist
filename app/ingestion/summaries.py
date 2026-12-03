"""Policy summaries: which ones are due for extraction, and how each attempt ends.

The policies table is the work queue. A summary the model could not make today stays in
the table with a retry time, so nothing is lost if the daily limit is reached or a worker
dies. Two workers can run at once: each takes a different row.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import and_, case, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.models import Document, DocumentStatus, ExtractionStatus, Policy
from app.ingestion import extractor
from app.ingestion.schemas import PolicySummary
from app.llm import gateway

# Wrong replies from the model, or crashes, that a policy may have before it is given up on.
MAX_ATTEMPTS = 3
# How long to leave a policy alone after the language models refused. Gemini's daily
# limit resets about once a day, so asking sooner mostly wastes calls.
RETRY_DELAY = timedelta(hours=1)
# A policy unchanged in "processing" for this long is assumed to have lost its worker.
# It must stay longer than the slowest extraction.
STALE_AFTER = timedelta(minutes=15)
# Bounds one sweep, so it cannot hold the worker for long; the next sweep continues.
MAX_PER_SWEEP = 10
# Stored in the database and shown to users, so they never contain a raw error message.
LIMIT_REASON = "The language models' daily limit was reached. It will be tried again later."
UNAVAILABLE_REASON = "No language model could answer. It will be tried again later."
UNEXPECTED_REASON = "Extraction failed unexpectedly."

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClaimedPolicy:
    """A summary row this worker now holds."""

    policy_id: uuid.UUID
    document_id: uuid.UUID


@dataclass(frozen=True)
class SweepResult:
    """What one sweep did."""

    extracted: int = 0
    rejected: int = 0
    # True if the language models refused, so the rest of the queue was left for later.
    stopped_early: bool = False


async def queue_missing_policies(database: AsyncSession) -> None:
    """Give every ready document a pending summary row. Documents that have one are skipped.

    Done here and not at upload, so a crash between "ready" and "row created" heals itself.
    """
    ready_documents = select(func.gen_random_uuid(), Document.id).where(
        Document.status == DocumentStatus.READY
    )
    await database.execute(
        postgres_insert(Policy)
        # The database's own defaults (pending, no attempts) apply: nothing is computed here.
        .from_select(["id", "document_id"], ready_documents, include_defaults=False)
        .on_conflict_do_nothing(index_elements=["document_id"])
    )
    await database.commit()


async def claim_next_policy(database: AsyncSession) -> ClaimedPolicy | None:
    """Take the oldest summary that is due, or None if nothing is.

    Due means: pending, waiting with its retry time passed, or abandoned by a dead worker.
    SKIP LOCKED makes a second worker take another row instead of waiting or doubling up.
    """
    is_due = or_(
        Policy.extraction_status == ExtractionStatus.PENDING,
        and_(
            Policy.extraction_status == ExtractionStatus.WAITING,
            Policy.retry_after <= func.now(),
        ),
        and_(
            Policy.extraction_status == ExtractionStatus.PROCESSING,
            Policy.updated_at < func.now() - STALE_AFTER,
        ),
    )
    next_due = (
        select(Policy.id)
        .where(is_due)
        .order_by(Policy.created_at, Policy.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    statement = (
        update(Policy)
        .where(Policy.id == next_due)
        .values(extraction_status=ExtractionStatus.PROCESSING, updated_at=func.now())
        .returning(Policy.id, Policy.document_id)
    )
    row = (await database.execute(statement)).first()
    await database.commit()
    return ClaimedPolicy(row.id, row.document_id) if row else None


async def mark_done(database: AsyncSession, policy_id: uuid.UUID, summary: PolicySummary) -> None:
    """Store the extracted facts."""
    facts = summary.model_dump(mode="json")
    await database.execute(
        update(Policy)
        .where(Policy.id == policy_id)
        .values(
            extraction_status=ExtractionStatus.DONE,
            policy_number=facts["policy_number"],
            insurer=facts["insurer"],
            sum_insured=facts["sum_insured"],
            waiting_periods=facts["waiting_periods"],
            exclusions=facts["exclusions"],
            retry_after=None,
            error_message=None,
            updated_at=func.now(),
        )
    )
    await database.commit()


async def mark_waiting(database: AsyncSession, policy_id: uuid.UUID, reason: str) -> None:
    """Try again after RETRY_DELAY. Not counted as an attempt: the policy did nothing wrong."""
    await database.execute(
        update(Policy)
        .where(Policy.id == policy_id)
        .values(
            extraction_status=ExtractionStatus.WAITING,
            retry_after=func.now() + RETRY_DELAY,
            error_message=reason,
            updated_at=func.now(),
        )
    )
    await database.commit()


async def record_failed_attempt(database: AsyncSession, policy_id: uuid.UUID, reason: str) -> None:
    """Count one failed attempt: back to pending, or failed for good after MAX_ATTEMPTS.

    One UPDATE decides, so two workers cannot both see "attempt 2" and both retry.
    """
    status_type = Policy.extraction_status.type
    next_status = case(
        (
            Policy.attempts + 1 >= MAX_ATTEMPTS,
            literal(ExtractionStatus.FAILED, status_type),
        ),
        else_=literal(ExtractionStatus.PENDING, status_type),
    )
    await database.execute(
        update(Policy)
        .where(Policy.id == policy_id)
        .values(
            attempts=Policy.attempts + 1,
            extraction_status=next_status,
            error_message=reason,
            updated_at=func.now(),
        )
    )
    await database.commit()


async def process_policy(
    database: AsyncSession, claimed: ClaimedPolicy, settings: Settings
) -> ExtractionStatus:
    """Extract one claimed policy and record how it went. Returns the status it ended in."""
    details = {"policy_id": str(claimed.policy_id), "document_id": str(claimed.document_id)}
    try:
        summary = await extractor.extract_summary(database, claimed.document_id, settings)
    except gateway.LLMUnavailableError as error:
        # Neither a bad document nor a bad reply: waiting can fix it, so no attempt is used.
        is_limit = isinstance(error, gateway.LLMQuotaExhaustedError)
        reason = LIMIT_REASON if is_limit else UNAVAILABLE_REASON
        await database.rollback()
        await mark_waiting(database, claimed.policy_id, reason)
        logger.warning("summary waiting", extra=details | {"error": type(error).__name__})
        return ExtractionStatus.WAITING
    except extractor.ExtractionError as error:
        await database.rollback()
        await record_failed_attempt(database, claimed.policy_id, str(error))
        logger.warning("summary attempt failed", extra=details)
        return ExtractionStatus.PENDING
    # A bug or a database error must not leave the row stuck, or kill the whole sweep.
    except Exception as error:
        await database.rollback()
        await record_failed_attempt(database, claimed.policy_id, UNEXPECTED_REASON)
        logger.exception("summary attempt crashed", extra=details | {"error": type(error).__name__})
        return ExtractionStatus.PENDING

    await mark_done(database, claimed.policy_id, summary)
    logger.info(
        "summary extracted",
        extra=details
        | {
            "waiting_periods": len(summary.waiting_periods),
            "exclusions": len(summary.exclusions),
        },
    )
    return ExtractionStatus.DONE


async def run_sweep(
    database: AsyncSession, settings: Settings, limit: int = MAX_PER_SWEEP
) -> SweepResult:
    """Extract the summaries that are due, oldest first, up to `limit`.

    Stops at the first refusal by the language models: the next policy would be refused
    too, and every try uses up quota.
    """
    await queue_missing_policies(database)
    extracted = rejected = 0
    for _ in range(limit):
        claimed = await claim_next_policy(database)
        if claimed is None:
            break
        outcome = await process_policy(database, claimed, settings)
        if outcome is ExtractionStatus.WAITING:
            logger.info("summary sweep stopped early", extra={"extracted": extracted})
            return SweepResult(extracted, rejected, stopped_early=True)
        if outcome is ExtractionStatus.DONE:
            extracted += 1
        else:
            rejected += 1
    logger.info("summary sweep finished", extra={"extracted": extracted, "rejected": rejected})
    return SweepResult(extracted, rejected)
