"""All application settings, read from environment variables and .env in one place."""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings. A wrong value stops the app at startup, not in the middle of a request."""

    # extra="ignore": .env also holds LLM keys that this class does not declare yet.
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "InsureAssist"
    environment: Literal["local", "test", "production"] = "local"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, reading the environment only once per process."""
    return Settings()
