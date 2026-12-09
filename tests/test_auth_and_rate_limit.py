"""Tests for API-key authentication and per-key rate limiting."""
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import auth, rate_limit
from app.core.config import Settings, get_settings
from app.db import session
from app.main import create_app

KEY = "test-key-for-unit-tests"
OTHER_KEY = "another-key"


class FakeRedis:
    """An in-memory counter with the pipeline calls the limiter uses."""

    def __init__(self, fail: bool = False) -> None:
        self.counts: dict[str, int] = {}
        self.fail = fail
        self.pending: list[str] = []

    def pipeline(self, transaction: bool = True) -> "FakeRedis":
        """Return itself as the pipeline."""
        return self

    async def __aenter__(self) -> "FakeRedis":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def incr(self, key: str) -> None:
        """Queue a count."""
        self.pending.append(key)

    def expire(self, key: str, seconds: int, nx: bool = False) -> None:
        """Ignore the expiry; the window key already changes every minute."""

    async def execute(self) -> list[int]:
        """Apply the queued count."""
        if self.fail:
            raise RedisConnectionError("down")
        key = self.pending.pop()
        self.counts[key] = self.counts.get(key, 0) + 1
        return [self.counts[key], True]


def settings_with(**changes: object) -> Settings:
    """Settings that ignore the real .env file."""
    return Settings(_env_file=None, **changes)


def client_for(settings: Settings) -> TestClient:
    """An app using these settings. /documents is the probe route."""
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: settings
    # list_documents needs a database; an empty result is enough for these tests.
    application.dependency_overrides[session.get_session] = lambda: FakeDatabase()
    return TestClient(application)


class FakeDatabase:
    """A database whose queries return no rows."""

    async def scalars(self, statement: object) -> "FakeDatabase":
        """Return an empty result."""
        return self

    def all(self) -> list:
        """No documents."""
        return []


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    """Keep cached settings from leaking between tests."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def keyed_settings(**changes: object) -> Settings:
    """Settings that accept KEY only."""
    return settings_with(api_key_hashes=auth.hash_api_key(KEY), **changes)


def test_hash_is_sha256_hex() -> None:
    """The hash is the well-known SHA-256 of the key."""
    assert auth.hash_api_key("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_allowed_hashes_ignore_blanks_and_case() -> None:
    """Spaces, empty parts and capitals in the setting do not matter."""
    settings = settings_with(api_key_hashes=" AB12 ,, cd34 ")

    assert settings.allowed_key_hashes == frozenset({"ab12", "cd34"})


def test_find_matching_hash_accepts_only_known_keys() -> None:
    """A right key matches its hash; a wrong key matches nothing."""
    allowed = frozenset({auth.hash_api_key(KEY)})

    assert auth.find_matching_hash(KEY, allowed) == auth.hash_api_key(KEY)
    assert auth.find_matching_hash(OTHER_KEY, allowed) is None


def test_missing_key_is_rejected() -> None:
    """With keys configured, a call without a key gets 401."""
    response = client_for(keyed_settings()).get("/documents")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "ApiKey"


def test_wrong_key_is_rejected_with_the_same_message() -> None:
    """A wrong key looks the same as a missing one."""
    client = client_for(keyed_settings())

    missing = client.get("/documents")
    wrong = client.get("/documents", headers={auth.API_KEY_HEADER: OTHER_KEY})

    assert wrong.status_code == 401
    assert wrong.json() == missing.json()


def test_valid_key_is_accepted() -> None:
    """The right key reaches the route."""
    response = client_for(keyed_settings()).get(
        "/documents", headers={auth.API_KEY_HEADER: KEY}
    )

    assert response.status_code == 200


def test_every_protected_router_demands_a_key() -> None:
    """Chat, claims and documents all refuse an anonymous call."""
    client = client_for(keyed_settings())

    assert client.post("/chat", json={}).status_code == 401
    assert client.post("/claims/triage", json={}).status_code == 401
    assert client.post("/documents").status_code == 401


def test_a_route_added_later_is_protected_by_default() -> None:
    """Nobody has to remember to attach auth: a brand-new route is already locked."""
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: keyed_settings()

    @application.get("/brand-new")
    async def brand_new() -> dict[str, str]:
        """A route with no auth code of its own."""
        return {"ok": "yes"}

    client = TestClient(application)

    assert client.get("/brand-new").status_code == 401
    assert client.get("/brand-new", headers={auth.API_KEY_HEADER: KEY}).status_code == 200


def test_docs_page_is_not_blocked_by_the_global_check() -> None:
    """FastAPI's own /docs route is outside the dependency, so local docs still open."""
    assert client_for(keyed_settings()).get("/docs").status_code == 200


def test_health_stays_open() -> None:
    """Health checks need no key, so monitoring keeps working."""
    response = client_for(keyed_settings()).get("/health")

    assert response.status_code != 401


def test_open_mode_without_keys_allows_calls() -> None:
    """On a laptop with no keys configured the API is open."""
    assert client_for(settings_with()).get("/documents").status_code == 200


def test_production_refuses_to_start_without_keys() -> None:
    """A production app with no keys would be wide open, so it does not start."""
    with pytest.raises(RuntimeError):
        auth.check_startup_settings(settings_with(environment="production"))


def test_production_starts_with_keys() -> None:
    """Keys present: startup check passes."""
    auth.check_startup_settings(keyed_settings(environment="production"))


@pytest.mark.anyio
async def test_limit_allows_up_to_the_limit_then_blocks() -> None:
    """The third call in a window is refused when the limit is two."""
    redis = FakeRedis()

    results = [
        await rate_limit.check_rate_limit(redis, "me", "llm", 2, now_seconds=120.0)
        for _ in range(3)
    ]

    assert [result.allowed for result in results] == [True, True, False]
    assert results[2].retry_after_seconds >= 1


@pytest.mark.anyio
async def test_new_window_resets_the_count() -> None:
    """After the minute passes the caller can call again."""
    redis = FakeRedis()
    await rate_limit.check_rate_limit(redis, "me", "llm", 1, now_seconds=120.0)

    result = await rate_limit.check_rate_limit(redis, "me", "llm", 1, now_seconds=181.0)

    assert result.allowed


@pytest.mark.anyio
async def test_callers_and_buckets_are_counted_separately() -> None:
    """One caller's calls, or one route group's, do not use up another's."""
    redis = FakeRedis()
    await rate_limit.check_rate_limit(redis, "me", "llm", 1, now_seconds=0.0)

    other_caller = await rate_limit.check_rate_limit(redis, "you", "llm", 1, now_seconds=0.0)
    other_bucket = await rate_limit.check_rate_limit(redis, "me", "general", 1, now_seconds=0.0)

    assert other_caller.allowed
    assert other_bucket.allowed


@pytest.mark.anyio
async def test_limiter_fails_open_when_redis_is_down() -> None:
    """A Redis outage must not block every request."""
    result = await rate_limit.check_rate_limit(
        FakeRedis(fail=True), "me", "llm", 1, now_seconds=0.0
    )

    assert result.allowed


def test_route_answers_429_with_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over the limit, the API says 429 and when to come back."""
    redis = FakeRedis()
    monkeypatch.setattr(rate_limit, "get_redis", lambda: redis)
    client = client_for(keyed_settings(rate_limit_per_minute=1))
    headers = {auth.API_KEY_HEADER: KEY}

    first = client.get("/documents", headers=headers)
    second = client.get("/documents", headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1


def test_wrong_key_does_not_use_up_a_valid_keys_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejected calls are refused before counting, so attackers cannot lock a user out."""
    redis = FakeRedis()
    monkeypatch.setattr(rate_limit, "get_redis", lambda: redis)
    client = client_for(keyed_settings(rate_limit_per_minute=1))

    client.get("/documents", headers={auth.API_KEY_HEADER: OTHER_KEY})
    good = client.get("/documents", headers={auth.API_KEY_HEADER: KEY})

    assert good.status_code == 200
