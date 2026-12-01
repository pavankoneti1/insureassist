FROM python:3.12-slim

# uv installs the exact versions from uv.lock, the same ones used on the laptop.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

WORKDIR /code
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/code/.venv/bin:$PATH"

# Dependencies are installed before the code is copied, so Docker can reuse this
# slow layer when only the code changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project

# The embedding model is built into the image, so the worker never downloads it while running.
COPY scripts/download_model.py ./scripts/
RUN python scripts/download_model.py models/bge-small-en-v1.5 && chmod -R a+rX models
ENV HF_HUB_OFFLINE=1

COPY alembic.ini ./
COPY app ./app
COPY worker ./worker

# Run as an ordinary user: a break-in must not get root inside the container.
RUN useradd --system --no-create-home appuser
# The only folder the app may write to. A new Docker volume copies this ownership.
RUN mkdir -p data/uploads && chown appuser data/uploads
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
