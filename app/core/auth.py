"""API-key authentication. Keys are checked against SHA-256 hashes from the settings."""
import hashlib
import hmac
import logging
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

API_KEY_HEADER = "X-API-Key"
ANONYMOUS = "anonymous"
# Everything else needs a key. Monitoring must reach /health without one.
PUBLIC_PATHS = frozenset({"/health"})
# Enough of the hash to tell callers apart in logs and rate-limit keys, never enough to guess a key.
IDENTITY_LENGTH = 12

logger = logging.getLogger(__name__)
# auto_error=False: a missing header gets our own 401 and wording.
api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def hash_api_key(api_key: str) -> str:
    """Return the SHA-256 hex digest of a key (fast is fine: keys are long and random)."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def find_matching_hash(api_key: str, allowed_hashes: frozenset[str]) -> str | None:
    """Return the allowed hash that matches the key, comparing every one in constant time."""
    presented = hash_api_key(api_key)
    matched: str | None = None
    # No early exit: the time taken must not reveal which entry matched.
    for allowed in allowed_hashes:
        if hmac.compare_digest(presented, allowed):
            matched = allowed
    return matched


def check_startup_settings(settings: Settings) -> None:
    """Stop the app from starting in production without any API key."""
    if settings.environment == "production" and not settings.allowed_key_hashes:
        raise RuntimeError("API_KEY_HASHES must be set when ENVIRONMENT=production.")
    if not settings.allowed_key_hashes:
        logger.warning("no API keys configured: the API is open to anyone who can reach it")


async def require_api_key(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    api_key: Annotated[str | None, Security(api_key_header)] = None,
) -> str:
    """Reject calls without a valid key. Returns a short caller ID for rate limiting.

    Attached to the whole app, so a route added later is protected without anyone remembering.
    Paths in PUBLIC_PATHS are the only exception. With no keys configured (laptop use) every
    caller is "anonymous".
    """
    allowed_hashes = settings.allowed_key_hashes
    if request.url.path in PUBLIC_PATHS or not allowed_hashes:
        return ANONYMOUS
    matched = find_matching_hash(api_key, allowed_hashes) if api_key else None
    if matched is None:
        # One message for "missing" and "wrong", so callers learn nothing about valid keys.
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "A valid API key is required.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return matched[:IDENTITY_LENGTH]


Caller = Annotated[str, Depends(require_api_key)]
