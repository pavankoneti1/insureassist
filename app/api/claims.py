"""Check an incident against one policy with the triage agent.

No authentication yet (planned for Phase 6): the API must only be reachable from this machine.
Each request makes up to six model calls, so it needs a rate limit before it is ever public.
"""
import logging
import uuid

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.agent import triage
from app.api.documents import AppSettings, Database
from app.db.models import Document, DocumentStatus
from app.llm import gateway
from app.rag.prompts import MAX_INCIDENT_CHARACTERS

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/claims", tags=["claims"])


class TriageRequest(BaseModel):
    """An incident to check against one policy."""

    document_id: uuid.UUID
    incident: str = Field(min_length=1, max_length=MAX_INCIDENT_CHARACTERS, pattern=r"\S")


@router.post(
    "/triage",
    responses={
        404: {"description": "No such document"},
        409: {"description": "The document is not ready yet"},
        503: {"description": "No language model could answer, for example at its daily limit"},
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
    document = await database.get(Document, request.document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    if document.status != DocumentStatus.READY:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"The document is not ready (status: {document.status})."
        )
    try:
        return await triage.triage_claim(database, request.document_id, request.incident, settings)
    except gateway.LLMUnavailableError as error:
        # Quota or an outage: the message is ours, never the provider's.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
