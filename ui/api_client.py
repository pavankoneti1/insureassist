"""Calls from the chat screen to the InsureAssist API."""
import json
from collections.abc import Iterable, Iterator

import httpx

# Answers can pause while the model thinks or the embedding model loads.
TIMEOUT = httpx.Timeout(120, connect=5)
# A claim check makes several model calls one after another, so it can take a minute or more.
TRIAGE_TIMEOUT = httpx.Timeout(180, connect=5)
UNREACHABLE_MESSAGE = "The InsureAssist server cannot be reached. Please try again shortly."
DOCUMENT_LIMIT = 100


class ApiError(RuntimeError):
    """A request failed. The message can be shown to the user."""


def create_client(base_url: str, api_key: str | None = None) -> httpx.Client:
    """Return an HTTP client for the API. The key, if any, is sent with every call."""
    headers = {"X-API-Key": api_key} if api_key else {}
    return httpx.Client(base_url=base_url, timeout=TIMEOUT, headers=headers)


def error_message(response: httpx.Response) -> str:
    """Take the API's explanation from an error reply, if it gave a readable one."""
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    if isinstance(detail, str):
        return detail
    return f"The request failed (status {response.status_code})."


def send(client: httpx.Client, method: str, url: str, **options: object) -> httpx.Response:
    """Make one request, turning every failure into ApiError."""
    try:
        response = client.request(method, url, **options)
    except httpx.HTTPError as error:
        raise ApiError(UNREACHABLE_MESSAGE) from error
    if response.is_error:
        raise ApiError(error_message(response))
    return response


def list_documents(client: httpx.Client) -> list[dict]:
    """Return the uploaded documents, newest first."""
    return send(client, "GET", "/documents", params={"limit": DOCUMENT_LIMIT}).json()


def upload_document(client: httpx.Client, filename: str, content: bytes) -> tuple[dict, bool]:
    """Upload a PDF. Returns the document and whether it is new."""
    response = send(
        client, "POST", "/documents", files={"file": (filename, content, "application/pdf")}
    )
    return response.json(), response.status_code == httpx.codes.ACCEPTED


def parse_events(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Turn Server-Sent Event lines into (name, data) pairs."""
    name = ""
    for line in lines:
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            yield name, json.loads(line.removeprefix("data: "))


def stream_chat(
    client: httpx.Client, document_id: str, question: str, session_id: str | None
) -> Iterator[tuple[str, dict]]:
    """Ask a question and yield events as they arrive.

    Raises ApiError if the request is refused or the connection breaks.
    """
    body = {"document_id": document_id, "question": question, "session_id": session_id}
    finished = False
    try:
        with client.stream("POST", "/chat", json=body) as response:
            if response.is_error:
                response.read()
                raise ApiError(error_message(response))
            for name, data in parse_events(response.iter_lines()):
                finished = name == "done"
                yield name, data
    except (httpx.HTTPError, json.JSONDecodeError) as error:
        raise ApiError("The connection was lost. Please ask again.") from error
    if not finished:
        raise ApiError("The answer ended unexpectedly. Please ask again.")


def triage_claim(client: httpx.Client, document_id: str, incident: str) -> dict:
    """Ask the agent for a first opinion on an incident. Raises ApiError if it cannot."""
    body = {"document_id": document_id, "incident": incident}
    return send(client, "POST", "/claims/triage", json=body, timeout=TRIAGE_TIMEOUT).json()
