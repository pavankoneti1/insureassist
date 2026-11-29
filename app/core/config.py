"""All application settings, read from environment variables and .env in one place."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. A wrong value stops the app at startup, not in the middle of a request."""

    # extra="ignore": .env also holds values that this class does not declare.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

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


@lru_cache
def get_settings() -> Settings:
    """Return the settings, reading the environment only once per process."""
    return Settings()
