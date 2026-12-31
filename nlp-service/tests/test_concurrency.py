"""Deterministic Stage A tests for NLP inference concurrency and cancellation safety."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from app import main as nlp_main
from app.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    InferenceConcurrencyLimiter,
    embedding_service,
    parse_nlp_max_concurrent_requests,
)


def _fake_model(vectors):
    model = MagicMock()
    model.encode.return_value = vectors
    model.get_sentence_embedding_dimension.return_value = DEFAULT_EMBEDDING_DIMENSIONS
    return model


def test_parse_nlp_max_concurrent_requests_validation():
    assert parse_nlp_max_concurrent_requests(2) == 2
    assert parse_nlp_max_concurrent_requests("1") == 1
    assert parse_nlp_max_concurrent_requests("16") == 16
    for bad in ("", "abc", "2.0", "true", True, False, 0, -2, 17, "0", "17"):
        with pytest.raises(ValueError):
            parse_nlp_max_concurrent_requests(bad)


def test_concurrency_limit_overload_503_and_health_stays_responsive(monkeypatch):
    limiter = InferenceConcurrencyLimiter(max_concurrent=1)
    monkeypatch.setattr(nlp_main, "inference_limiter", limiter)

    entered = threading.Event()
    release = threading.Event()
    vec = [0.01] * DEFAULT_EMBEDDING_DIMENSIONS

    def _blocking_encode(texts, **kwargs):
        entered.set()
        release.wait(timeout=5.0)
        return [vec for _ in texts]

    model = MagicMock()
    model.encode.side_effect = _blocking_encode
    model.get_sentence_embedding_dimension.return_value = DEFAULT_EMBEDDING_DIMENSIONS
    monkeypatch.setattr(embedding_service, "_model", model)
    monkeypatch.setattr(embedding_service, "_load_error", None)

    client = TestClient(nlp_main.app)
    first_result: dict[str, int] = {}

    def _run_first():
        res = client.post("/nlp/embeddings/generate/", json={"texts": ["Paper A"]})
        first_result["status"] = res.status_code

    t1 = threading.Thread(target=_run_first)
    t1.start()
    assert entered.wait(timeout=5.0)
    assert limiter.active_count() == 1

    # Excess inference request fails fast with HTTP 503 + Retry-After.
    res_busy = client.post("/nlp/embeddings/generate/", json={"texts": ["Paper B"]})
    assert res_busy.status_code == 503
    assert res_busy.headers.get("retry-after") == "1"
    assert res_busy.json()["code"] == "nlp_overloaded"

    # Health endpoints remain unaffected and responsive while inference is saturated.
    assert client.get("/health/").status_code == 200
    assert client.get("/health/ready/").status_code == 200

    release.set()
    t1.join(timeout=5.0)
    assert first_result["status"] == 200
    assert limiter.active_count() == 0


def test_permit_held_until_background_inference_finishes_and_released_on_error(monkeypatch):
    limiter = InferenceConcurrencyLimiter(max_concurrent=1)
    monkeypatch.setattr(nlp_main, "inference_limiter", limiter)

    entered = threading.Event()
    release = threading.Event()

    def _failing_encode(texts, **kwargs):
        entered.set()
        release.wait(timeout=5.0)
        raise RuntimeError("simulated inference crash")

    model = MagicMock()
    model.encode.side_effect = _failing_encode
    model.get_sentence_embedding_dimension.return_value = DEFAULT_EMBEDDING_DIMENSIONS
    monkeypatch.setattr(embedding_service, "_model", model)
    monkeypatch.setattr(embedding_service, "_load_error", None)

    # Simulate an HTTP caller cancelling/stopping its wait while the worker thread
    # executing synchronous generate_embeddings() is still inside model.encode().
    payload = nlp_main.GenerateEmbeddingsRequest(texts=["Paper C"])
    worker_exc: list[BaseException] = []

    def _worker():
        try:
            nlp_main.generate_embeddings(payload)
        except BaseException as exc:
            worker_exc.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    assert entered.wait(timeout=5.0)

    # Even if an upstream caller gave up waiting, the permit MUST remain occupied.
    assert limiter.active_count() == 1
    assert limiter.try_acquire() is None

    release.set()
    t.join(timeout=5.0)
    assert len(worker_exc) == 1
    assert limiter.active_count() == 0

    # After failure cleanup, a new request succeeds and releases its permit cleanly.
    monkeypatch.setattr(embedding_service, "_model", _fake_model([[0.02] * DEFAULT_EMBEDDING_DIMENSIONS]))
    client = TestClient(nlp_main.app)
    res_ok = client.post("/nlp/embeddings/generate/", json={"texts": ["Paper D"]})
    assert res_ok.status_code == 200
    assert limiter.active_count() == 0


def test_double_release_is_idempotent():
    limiter = InferenceConcurrencyLimiter(max_concurrent=1)
    permit = limiter.try_acquire()
    assert permit is not None
    assert limiter.active_count() == 1
    permit.release()
    permit.release()
    assert limiter.active_count() == 0
    # Semaphore max stays 1 (no extra permit created).
    p1 = limiter.try_acquire()
    assert p1 is not None
    assert limiter.try_acquire() is None
    p1.release()
    assert limiter.active_count() == 0
