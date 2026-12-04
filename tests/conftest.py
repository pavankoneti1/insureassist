"""Shared test setup."""

import pytest

from app.observability import tracing


@pytest.fixture(autouse=True)
def no_real_tracing():
    """Keep tests from sending traces to a real Langfuse, even if .env holds its keys."""
    tracing.set_sender_for_tests(None)
    yield
    tracing.set_sender_for_tests(None)
    tracing._current.set(None)
