"""Tests for application settings and the behaviour that depends on them."""
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.main import create_app


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    """Clear the cached settings so one test's environment cannot leak into another."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_are_for_local_development(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without any variables the app runs as a local InsureAssist."""
    monkeypatch.delenv("APP_NAME", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "InsureAssist"
    assert settings.environment == "local"


def test_invalid_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in ENVIRONMENT fails loudly."""
    monkeypatch.setenv("ENVIRONMENT", "prodution")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached() -> None:
    """The same object is returned every time."""
    assert get_settings() is get_settings()


@pytest.mark.parametrize(("environment", "status"), [("local", 200), ("production", 404)])
def test_api_docs_are_hidden_in_production(
    monkeypatch: pytest.MonkeyPatch, environment: str, status: int
) -> None:
    """/docs and /openapi.json are available locally and hidden in production."""
    monkeypatch.setenv("ENVIRONMENT", environment)
    # Production refuses to start without keys.
    monkeypatch.setenv("API_KEY_HASHES", "0" * 64)
    client = TestClient(create_app())

    assert client.get("/docs").status_code == status
    assert client.get("/openapi.json").status_code == status
