"""Unit tests for the FastAPI embedding generation endpoint and validation."""

from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    MAX_BATCH_SIZE,
    MAX_TEXT_LENGTH,
    embedding_service,
)
from app.main import app

client = TestClient(app)


def _fake_model(vectors):
    model = MagicMock()
    model.encode.return_value = vectors
    model.get_sentence_embedding_dimension.return_value = DEFAULT_EMBEDDING_DIMENSIONS
    return model


def test_single_and_batch_embedding_generation(monkeypatch):
    vec1 = [0.01] * DEFAULT_EMBEDDING_DIMENSIONS
    vec2 = [-0.02] * DEFAULT_EMBEDDING_DIMENSIONS

    monkeypatch.setattr(embedding_service, "_model", _fake_model([vec1]))
    monkeypatch.setattr(embedding_service, "_load_error", None)
    res_single = client.post("/nlp/embeddings/generate/", json={"texts": ["Title: Paper A"]})
    assert res_single.status_code == 200
    data_single = res_single.json()
    assert data_single["model"] == DEFAULT_EMBEDDING_MODEL
    assert data_single["dimensions"] == DEFAULT_EMBEDDING_DIMENSIONS
    assert len(data_single["embeddings"]) == 1
    assert len(data_single["embeddings"][0]) == DEFAULT_EMBEDDING_DIMENSIONS

    monkeypatch.setattr(embedding_service, "_model", _fake_model([vec1, vec2]))
    res_batch = client.post(
        "/nlp/embeddings/generate/",
        json={"texts": ["Title: Paper A", "Name: Faculty B"]},
    )
    assert res_batch.status_code == 200
    data_batch = res_batch.json()
    assert len(data_batch["embeddings"]) == 2
    assert len(data_batch["embeddings"][1]) == DEFAULT_EMBEDDING_DIMENSIONS


def test_validation_empty_malformed_batch_and_length_limits(monkeypatch):
    monkeypatch.setattr(embedding_service, "_model", _fake_model([[0.0] * DEFAULT_EMBEDDING_DIMENSIONS]))
    monkeypatch.setattr(embedding_service, "_load_error", None)

    assert client.post("/nlp/embeddings/generate/", json={"texts": []}).status_code == 422
    assert client.post("/nlp/embeddings/generate/", json={"texts": ["   "]}).status_code == 422
    assert client.post("/nlp/embeddings/generate/", json={"invalid": "payload"}).status_code == 422
    assert (
        client.post(
            "/nlp/embeddings/generate/",
            json={"texts": ["x"] * (MAX_BATCH_SIZE + 1)},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/nlp/embeddings/generate/",
            json={"texts": ["a" * (MAX_TEXT_LENGTH + 1)]},
        ).status_code
        == 422
    )


def test_rejects_wrong_dimension_and_non_finite_values(monkeypatch):
    monkeypatch.setattr(embedding_service, "_model", _fake_model([[0.01] * 128]))
    monkeypatch.setattr(embedding_service, "_load_error", None)
    assert client.post("/nlp/embeddings/generate/", json={"texts": ["Hello"]}).status_code == 500

    bad_vec = [0.01] * DEFAULT_EMBEDDING_DIMENSIONS
    bad_vec[0] = float("nan")
    monkeypatch.setattr(embedding_service, "_model", _fake_model([bad_vec]))
    assert client.post("/nlp/embeddings/generate/", json={"texts": ["Hello"]}).status_code == 500

    inf_vec = [0.01] * DEFAULT_EMBEDDING_DIMENSIONS
    inf_vec[1] = float("inf")
    monkeypatch.setattr(embedding_service, "_model", _fake_model([inf_vec]))
    assert client.post("/nlp/embeddings/generate/", json={"texts": ["Hello"]}).status_code == 500


def test_rejects_output_count_mismatch(monkeypatch):
    vec1 = [0.01] * DEFAULT_EMBEDDING_DIMENSIONS
    monkeypatch.setattr(embedding_service, "_model", _fake_model([vec1]))
    monkeypatch.setattr(embedding_service, "_load_error", None)
    res = client.post("/nlp/embeddings/generate/", json={"texts": ["One", "Two"]})
    assert res.status_code == 500


def test_model_unavailable_and_readiness_endpoints(monkeypatch):
    monkeypatch.setattr(embedding_service, "_model", None)
    monkeypatch.setattr(embedding_service, "_load_error", "Simulated load failure")

    # Process health must stay OK even if model failed to load
    assert client.get("/health/").status_code == 200
    assert client.get("/health/").json() == {"service": "nlp", "status": "ok"}

    ready_down = client.get("/health/ready/")
    assert ready_down.status_code == 503
    assert ready_down.json()["ready"] is False

    gen_down = client.post("/nlp/embeddings/generate/", json={"texts": ["Hello"]})
    assert gen_down.status_code == 503

    monkeypatch.setattr(embedding_service, "_model", _fake_model([[0.01] * DEFAULT_EMBEDDING_DIMENSIONS]))
    monkeypatch.setattr(embedding_service, "_load_error", None)
    ready_up = client.get("/health/ready/")
    assert ready_up.status_code == 200
    assert ready_up.json()["ready"] is True
    assert ready_up.json()["model"] == DEFAULT_EMBEDDING_MODEL
    assert ready_up.json()["dimensions"] == DEFAULT_EMBEDDING_DIMENSIONS
