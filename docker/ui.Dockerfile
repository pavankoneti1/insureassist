# The chat screen has its own small image: no database drivers, models or API keys.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

WORKDIR /code
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/code \
    PATH="/code/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group ui --no-install-project

# Only the settings module is shared with the application.
COPY app/__init__.py app/
COPY app/core/__init__.py app/core/config.py app/core/
COPY ui ./ui

# Streamlit needs a home directory for its own small files.
RUN useradd --system --create-home appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "ui/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--server.maxUploadSize=10", "--browser.gatherUsageStats=false", \
     "--client.toolbarMode=minimal"]
