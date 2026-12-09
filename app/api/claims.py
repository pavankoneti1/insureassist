"""Check an incident against one policy with the triage agent.

Needs an API key. Each request makes up to six model calls, so the per-key limit is the low one.
"""
import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.agent import triage
from app.api.documents import AppSettings, Database
from app.core.rate_limit import llm_limit
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.rag import guardrails
from app.rag.prompts import MAX_INCIDENT_CHARACTERS

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/claims", tags=["claims"], dependencies=[Depends(llm_limit)])


class TriageRequest(BaseModel):
    """An incident to check against one policy."""

    document_id: uuid.UUID
    incident: str = Field(min_length=1, max_length=MAX_INCIDENT_CHARACTERS, pattern=r"\S")


@router.post(
    "/triage",
    responses={
        400: {"description": "The incident looks like an attempt to instruct the model"},
        404: {"description": "No such document"},
        409: {"description": "The document is not ready yet"},
        503: {"description": "No language model could answer, for example at its daily limit"},
        504: {"description": "The check took too long"},
    },
)
async def triage_claim(
    request: TriageRequest, database: Database, settings: AppSettings
) -> triage.TriageResult:
    """Return a first opinion on whether the policy covers the incident.

    The opinion is for a claims officer to check: it cites the clauses it relied on and
    lists every tool the agent used.
    """
    # Checked before any model is called, so a wrong request costs no quota.
    try:
        guardrails.check_user_text(request.incident)
    except guardrails.UnsafeInputError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error
    document = await database.get(Document, request.document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"The document is not ready (status: {document.status})."
        )
    try:
        # One deadline for the whole agent loop, on top of each model call's own timeout.
        return await asyncio.wait_for(
            triage.triage_claim(database, request.document_id, request.incident, settings),
            settings.triage_timeout_seconds,
        )
    except TimeoutError as error:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT,
            "The claim check took too long. Please try again, or shorten the description.",
        ) from error
    except gateway.LLMUnavailableError as error:
        # Quota or an outage: the message is ours, never the provider's.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
