"""Tests for the experiment database helpers that need no database."""

import os

import pytest

from app.core.config import get_settings
from evals import eval_database


@pytest.fixture(autouse=True)
def restore_environment(monkeypatch: pytest.MonkeyPatch):
    """Keep the DATABASE_URL change from leaking into other tests."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://insure:pw@postgres:5432/insureassist")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_experiment_url_differs_only_in_the_database_name() -> None:
    assert eval_database.database_url("insureassist_eval") == (
        "postgresql+asyncpg://insure:pw@postgres:5432/insureassist_eval"
    )


def test_use_eval_database_points_the_whole_process_at_it() -> None:
    eval_database.use_eval_database()

    assert os.environ["DATABASE_URL"].endswith("/" + eval_database.EVAL_DATABASE_NAME)
    assert get_settings().database_url.get_secret_value().endswith(
        "/" + eval_database.EVAL_DATABASE_NAME
    )
