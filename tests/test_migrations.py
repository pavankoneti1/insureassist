"""Tests for migrations, using Alembic's offline mode: it prints SQL and needs no database."""
import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from app.core.config import get_settings
from app.db.models import SEARCH_VECTOR_SQL

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    """Make sure env.py reads the settings again."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def alembic_config(output: io.StringIO) -> Config:
    """Load the project's Alembic settings and capture the generated SQL."""
    config = Config(str(PROJECT_ROOT / "alembic.ini"), output_buffer=output)
    config.set_main_option("script_location", str(PROJECT_ROOT / "app" / "db" / "migrations"))
    return config


def test_there_is_exactly_one_latest_revision() -> None:
    """Two heads would make "upgrade head" fail."""
    assert len(ScriptDirectory.from_config(alembic_config(io.StringIO())).get_heads()) == 1


def test_upgrade_creates_extension_tables_and_index() -> None:
    """The first migration produces the expected SQL, extension first."""
    output = io.StringIO()

    command.upgrade(alembic_config(output), "head", sql=True)

    sql = output.getvalue()
    assert sql.index("CREATE EXTENSION IF NOT EXISTS vector") < sql.index("CREATE TABLE chunks")
    assert "CREATE TABLE documents" in sql
    assert "embedding VECTOR(384) NOT NULL" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "ON DELETE CASCADE" in sql


def test_page_end_is_filled_before_it_becomes_required() -> None:
    """Existing rows get a value, so the migration also works on a table with data."""
    output = io.StringIO()

    command.upgrade(alembic_config(output), "0001:0002", sql=True)

    sql = output.getvalue()
    added = sql.index("ADD COLUMN page_end INTEGER")
    filled = sql.index("UPDATE chunks SET page_end = page_number")
    required = sql.index("ALTER COLUMN page_end SET NOT NULL")
    assert added < filled < required


def test_claimed_by_is_an_optional_column() -> None:
    """Existing documents need no value."""
    output = io.StringIO()

    command.upgrade(alembic_config(output), "0002:0003", sql=True)

    assert "ADD COLUMN claimed_by VARCHAR(64);" in output.getvalue()


def test_search_column_is_generated_and_indexed() -> None:
    """Postgres maintains the column, with the same expression as the model."""
    output = io.StringIO()

    command.upgrade(alembic_config(output), "0003:0004", sql=True)

    sql = output.getvalue()
    assert "search_vector TSVECTOR GENERATED ALWAYS AS" in sql
    assert "STORED" in sql
    assert "USING gin (search_vector)" in sql
    migration = ScriptDirectory.from_config(alembic_config(io.StringIO())).get_revision("0004")
    assert migration.module.SEARCH_VECTOR_SQL == SEARCH_VECTOR_SQL


def test_downgrade_removes_both_tables() -> None:
    """The migration can be undone."""
    output = io.StringIO()

    command.downgrade(alembic_config(output), "0001:base", sql=True)

    sql = output.getvalue()
    assert sql.index("DROP TABLE chunks") < sql.index("DROP TABLE documents")


def test_policies_table_is_created_and_existing_documents_are_queued() -> None:
    """Ready documents from before the migration get a pending row to be extracted."""
    output = io.StringIO()

    command.upgrade(alembic_config(output), "0004:0005", sql=True)

    sql = output.getvalue()
    assert sql.index("CREATE TABLE policies") < sql.index("INSERT INTO policies")
    assert "CONSTRAINT uq_policies_document_id UNIQUE (document_id)" in sql
    assert "ON DELETE CASCADE" in sql
    assert "extraction_status VARCHAR(20) DEFAULT 'pending' NOT NULL" in sql
    assert "waiting_periods JSONB" in sql
    assert "CREATE INDEX ix_policies_extraction_status_retry_after" in sql
    assert "FROM documents WHERE status = 'ready'" in sql


def test_policies_downgrade_removes_the_table() -> None:
    """The table can be undone; the facts can be extracted again."""
    output = io.StringIO()

    command.downgrade(alembic_config(output), "0005:0004", sql=True)

    sql = output.getvalue()
    assert sql.index("DROP INDEX ix_policies_extraction_status_retry_after") < sql.index(
        "DROP TABLE policies"
    )
