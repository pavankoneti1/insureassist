"""All application settings, read from environment variables and .env in one place."""
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. A wrong value stops the app at startup, not in the middle of a request."""

    # extra="ignore": .env also holds values that this class does not declare.
    # env_ignore_empty: a line such as "PRIMARY_MODEL=" keeps the default.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    app_name: str = "InsureAssist"
    environment: Literal["local", "test", "production"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Defaults point at the Docker ports on the laptop and carry no password.
    # Compose overrides both with the in-network addresses.
    # SecretStr keeps the database password out of logs and error messages.
    database_url: SecretStr = SecretStr("postgresql+asyncpg://insure@localhost:5433/insureassist")
    redis_url: SecretStr = SecretStr("redis://localhost:6380/0")

    # Uploaded PDFs. The API and (from slice 2) the worker share this folder.
    upload_dir: Path = Path("data/uploads")
    max_upload_mb: PositiveInt = 10
    max_pdf_pages: PositiveInt = 200

    # The embedding model and its vocabulary. Fetch with scripts/download_model.py.
    embedding_model_dir: Path = Path("models/bge-small-en-v1.5")

    # Reorders search results. Can be switched off to compare quality and speed.
    reranker_model_dir: Path = Path("models/ms-marco-MiniLM-L-6-v2")
    rerank_enabled: bool = True

    # Language models, tried in this order. A model whose key is missing is skipped.
    primary_model: str = "gemini/gemini-3.5-flash-lite"
    fallback_model: str = "groq/openai/gpt-oss-120b"
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    llm_timeout_seconds: PositiveFloat = 30

    # Langfuse records a trace of each request. Tracing is off unless both keys are set.
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    # Traces hold questions, excerpts and answers. Turn this off to keep only timings and counts.
    trace_capture_text: bool = True

    # Longest a single database statement may run. The worker shares this limit.
    db_statement_timeout_seconds: PositiveInt = 30
    # Longest a claim check may take in total. It makes several model calls one after another.
    triage_timeout_seconds: PositiveFloat = 120

    # Where the chat screen finds the API.
    api_url: str = "http://localhost:8000"

    # Comma-separated SHA-256 hashes of the API keys that may call the API. Only hashes are
    # stored, so a leaked .env does not leak working keys. Empty means "no keys": the API is
    # open on a laptop and refuses to start in production.
    api_key_hashes: str = ""
    # The chat screen sends this key. It is the plain key, so it lives only in .env.
    api_key: SecretStr | None = None
    # Reuse an earlier answer to a same-meaning question about the same document. A higher
    # threshold means fewer, safer hits; below about 0.9 different questions start to match.
    semantic_cache_enabled: bool = True
    cache_similarity_threshold: Annotated[float, Field(gt=0, le=1)] = 0.95
    cache_ttl_seconds: PositiveInt = 24 * 60 * 60

    # Per key and minute. Chat and claim checks cost model quota, so they get a lower limit.
    rate_limit_per_minute: PositiveInt = 60
    llm_rate_limit_per_minute: PositiveInt = 10

    @property
    def allowed_key_hashes(self) -> frozenset[str]:
        """The configured key hashes as a set, lower-cased, without blanks."""
        parts = (part.strip().lower() for part in self.api_key_hashes.split(","))
        return frozenset(part for part in parts if part)


@lru_cache
def get_settings() -> Settings:
    """Return the settings, reading the environment only once per process."""
    return Settings()
