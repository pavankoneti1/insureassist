"""FastAPI entry point.  Run:  uvicorn app.main:app --reload"""
from fastapi import FastAPI

from app.api import health
from app.core.config import get_settings


def create_app() -> FastAPI:
    """Build the application and attach its routers."""
    settings = get_settings()
    # The interactive docs describe every endpoint, so they are hidden in production.
    docs_url = None if settings.environment == "production" else "/docs"
    openapi_url = None if settings.environment == "production" else "/openapi.json"

    application = FastAPI(
        title=settings.app_name, docs_url=docs_url, redoc_url=None, openapi_url=openapi_url
    )
    application.include_router(health.router)
    return application


app = create_app()
