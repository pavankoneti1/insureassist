"""Tests for the /health endpoint."""
from fastapi.testclient import TestClient

from app.main import create_app


def test_health_returns_ok() -> None:
    """GET /health answers 200 with status ok."""
    response = TestClient(create_app()).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_rejects_writes() -> None:
    """/health is read-only."""
    response = TestClient(create_app()).post("/health")

    assert response.status_code == 405
