"""Tests for embeddings and the model download. No model is loaded or downloaded."""
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import download_model
import numpy
import pytest

from app.core.config import Settings
from app.rag import embeddings


@pytest.fixture(autouse=True)
def fresh_model_cache() -> Iterator[None]:
    """Keep fake models from leaking between tests."""
    embeddings.load_model.cache_clear()
    yield
    embeddings.load_model.cache_clear()


def fake_model(monkeypatch: pytest.MonkeyPatch, dimensions: int) -> MagicMock:
    """A model that returns vectors of the given length."""
    model = MagicMock()
    model.encode.side_effect = lambda texts, **_: numpy.ones((len(texts), dimensions))
    monkeypatch.setattr(embeddings, "load_model", lambda _model_dir: model)
    return model


def test_model_is_loaded_once_from_disk_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """No network access, and one load per process."""
    library = ModuleType("sentence_transformers")
    library.SentenceTransformer = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", library)

    first = embeddings.load_model(Path("models/x"))
    second = embeddings.load_model(Path("models/x"))

    assert first is second
    library.SentenceTransformer.assert_called_once_with(
        str(Path("models/x")), device="cpu", local_files_only=True
    )


def test_passages_are_encoded_in_normalised_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """One plain list of numbers per text."""
    model = fake_model(monkeypatch, embeddings.EMBEDDING_DIMENSIONS)

    vectors = embeddings.embed_passages(["a", "b"], Path("m"))

    assert len(vectors) == 2
    assert type(vectors[0]) is list
    assert len(vectors[0]) == embeddings.EMBEDDING_DIMENSIONS
    options = model.encode.call_args.kwargs
    assert options["batch_size"] == embeddings.BATCH_SIZE
    assert options["normalize_embeddings"] is True


def test_wrong_vector_size_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A different model cannot silently write bad vectors."""
    fake_model(monkeypatch, 768)

    with pytest.raises(ValueError, match="768"):
        embeddings.embed_passages(["a"], Path("m"))


def test_no_texts_do_not_load_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing to do means no work."""
    monkeypatch.setattr(embeddings, "load_model", MagicMock(side_effect=AssertionError))

    assert embeddings.embed_passages([], Path("m")) == []


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        (None, "body"),
        ("SECTION D", "SECTION D\nbody"),
        ("h" * 500, "h" * embeddings.MAX_HEADING_CHARACTERS + "\nbody"),
    ],
)
def test_heading_is_added_and_limited(heading: str | None, expected: str) -> None:
    """Long headings are shortened so the chunk still fits the model."""
    assert embeddings.passage_text(heading, "body") == expected


def test_download_is_pinned_to_one_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every machine gets identical files, and only the needed ones."""
    snapshot = MagicMock()
    monkeypatch.setattr(download_model, "snapshot_download", snapshot)

    download_model.download_models(Path("target"))

    assert snapshot.call_count == len(download_model.MODELS)
    for call, model in zip(snapshot.call_args_list, download_model.MODELS, strict=True):
        assert call.args == (model.repository,)
        assert call.kwargs["revision"] == model.revision
        assert len(model.revision) == 40
        assert call.kwargs["local_dir"] == Path("target") / model.folder
        assert "model.safetensors" in call.kwargs["allow_patterns"]
        assert "onnx/*" in call.kwargs["ignore_patterns"]


def test_downloaded_folders_match_the_settings() -> None:
    """The application looks where the script saves."""
    settings = Settings(_env_file=None)
    expected = {download_model.DEFAULT_ROOT / m.folder for m in download_model.MODELS}

    assert {settings.embedding_model_dir, settings.reranker_model_dir} == expected
