"""Thread-safe, process-local admission control for Ollama-backed Q&A endpoints.

Designed for a single-process `backend-qa` Gunicorn worker using `gthread`.
Uses a condition-protected active/waiting budget so excess traffic fails fast
with controlled JSON HTTP 503 + `Retry-After` rather than exhausting threads.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import threading
import time
from typing import Iterator

from django.conf import settings
from django.db import connections
import httpx
from rest_framework import status
from rest_framework.response import Response

from config.env_validation import validate_float_value, validate_int_value

logger = logging.getLogger(__name__)

DEFAULT_QA_MAX_CONCURRENT: int = 2
DEFAULT_QA_MAX_WAITING: int = 2
DEFAULT_QA_QUEUE_WAIT_SECONDS: float = 2.0
DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS: float = 5.0

OVERLOADED_MESSAGE: str = (
    "The Research Assistant is currently busy handling other requests. "
    "Please retry in a few seconds."
)

_qa_slot_held: contextvars.ContextVar[bool] = contextvars.ContextVar("qa_slot_held", default=False)
_controller_lock = threading.Lock()
_controller: _QAAdmissionController | None = None


class QAOverloadedError(RuntimeError):
    """Raised when Q&A active and waiting capacity are saturated."""

    def __init__(self, message: str = OVERLOADED_MESSAGE, *, retry_after: int = 2) -> None:
        super().__init__(message)
        self.code = "qa_overloaded"
        self.retry_after = max(1, int(retry_after))


class _QAAdmissionLease:
    """Idempotent single-release slot handle bound to the controller that issued it."""

    def __init__(self, controller: _QAAdmissionController) -> None:
        self._controller = controller
        self._released = False

    def release(self) -> None:
        with self._controller._cond:
            if self._released:
                return
            self._released = True
            if self._controller._active > 0:
                self._controller._active -= 1
            active = self._controller._active
            waiting = self._controller._waiting
            max_c = self._controller.max_concurrent
            max_w = self._controller.max_waiting
            self._controller._cond.notify()
        logger.info(
            "qa_admission event=released active=%d waiting=%d max_concurrent=%d max_waiting=%d",
            active,
            waiting,
            max_c,
            max_w,
        )


class _QAAdmissionController:
    def __init__(
        self,
        *,
        max_concurrent: int,
        max_waiting: int,
        queue_wait_seconds: float,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_waiting = max_waiting
        self.queue_wait_seconds = queue_wait_seconds
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0

    @property
    def config_key(self) -> tuple[int, int, float]:
        return (self.max_concurrent, self.max_waiting, self.queue_wait_seconds)

    def _retry_after_seconds(self) -> int:
        return max(1, min(10, int(math.ceil(self.queue_wait_seconds))))

    def acquire(self) -> _QAAdmissionLease:
        retry_after = self._retry_after_seconds()
        with self._cond:
            if self._active < self.max_concurrent:
                self._active += 1
                active, waiting = self._active, self._waiting
                acquired_immediate = True
            elif self._waiting >= self.max_waiting:
                active, waiting = self._active, self._waiting
                logger.warning(
                    "qa_admission event=rejected_queue_full active=%d waiting=%d max_concurrent=%d max_waiting=%d",
                    active,
                    waiting,
                    self.max_concurrent,
                    self.max_waiting,
                )
                raise QAOverloadedError(retry_after=retry_after)
            else:
                acquired_immediate = False
                self._waiting += 1
                logger.info(
                    "qa_admission event=queued active=%d waiting=%d max_concurrent=%d max_waiting=%d",
                    self._active,
                    self._waiting,
                    self.max_concurrent,
                    self.max_waiting,
                )
                deadline = time.monotonic() + self.queue_wait_seconds
                try:
                    while True:
                        if self._active < self.max_concurrent:
                            self._active += 1
                            active = self._active
                            waiting = self._waiting - 1
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            logger.warning(
                                "qa_admission event=rejected_queue_timeout active=%d waiting=%d max_concurrent=%d max_waiting=%d",
                                self._active,
                                self._waiting - 1,
                                self.max_concurrent,
                                self.max_waiting,
                            )
                            raise QAOverloadedError(retry_after=retry_after)
                        self._cond.wait(timeout=remaining)
                finally:
                    self._waiting -= 1
        logger.info(
            "qa_admission event=%s active=%d waiting=%d max_concurrent=%d max_waiting=%d",
            "acquired" if acquired_immediate else "acquired_after_wait",
            active,
            waiting,
            self.max_concurrent,
            self.max_waiting,
        )
        return _QAAdmissionLease(self)

    def snapshot(self) -> dict[str, int | float]:
        with self._cond:
            return {
                "max_concurrent": self.max_concurrent,
                "max_waiting": self.max_waiting,
                "queue_wait_seconds": self.queue_wait_seconds,
                "active": self._active,
                "waiting": self._waiting,
            }


def get_qa_admission_config() -> tuple[int, int, float]:
    """Read and strictly validate Stage A Q&A admission settings."""
    max_concurrent = validate_int_value(
        "QA_MAX_CONCURRENT",
        getattr(settings, "QA_MAX_CONCURRENT", DEFAULT_QA_MAX_CONCURRENT),
        min_value=1,
        max_value=8,
    )
    max_waiting = validate_int_value(
        "QA_MAX_WAITING",
        getattr(settings, "QA_MAX_WAITING", DEFAULT_QA_MAX_WAITING),
        min_value=0,
        max_value=8,
    )
    queue_wait_seconds = validate_float_value(
        "QA_QUEUE_WAIT_SECONDS",
        getattr(settings, "QA_QUEUE_WAIT_SECONDS", DEFAULT_QA_QUEUE_WAIT_SECONDS),
        min_value=0.5,
        max_value=30.0,
    )
    return max_concurrent, max_waiting, queue_wait_seconds


def get_ollama_connect_timeout() -> float:
    """Read and validate the short Ollama TCP/TLS connect timeout."""
    return validate_float_value(
        "OLLAMA_CONNECT_TIMEOUT_SECONDS",
        getattr(settings, "OLLAMA_CONNECT_TIMEOUT_SECONDS", DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS),
        min_value=1.0,
        max_value=15.0,
    )


def build_ollama_httpx_timeout(read_timeout_s: float) -> httpx.Timeout:
    """Construct an httpx.Timeout with a short connect timeout and bounded read timeout."""
    read_s = max(0.5, float(read_timeout_s))
    connect_s = min(get_ollama_connect_timeout(), read_s)
    return httpx.Timeout(connect=connect_s, read=read_s, write=connect_s, pool=connect_s)


def release_idle_db_connections() -> None:
    """Close open DB connections not inside an active atomic block before blocking on Ollama."""
    for conn in connections.all(initialized_only=True):
        if conn.connection is not None and not conn.in_atomic_block:
            conn.close()


def _get_controller() -> _QAAdmissionController:
    global _controller
    cfg = get_qa_admission_config()
    with _controller_lock:
        if _controller is None or _controller.config_key != cfg:
            _controller = _QAAdmissionController(
                max_concurrent=cfg[0],
                max_waiting=cfg[1],
                queue_wait_seconds=cfg[2],
            )
        return _controller


def reset_qa_admission_state() -> None:
    """Reset the process-local controller singleton (for test cleanup)."""
    global _controller
    with _controller_lock:
        _controller = None


def get_qa_admission_snapshot() -> dict[str, int | float]:
    """Return current active/waiting counts and limits (for tests and diagnostics)."""
    return _get_controller().snapshot()


@contextlib.contextmanager
def qa_admission_slot() -> Iterator[None]:
    """Acquire a bounded Q&A admission slot for the duration of the block.

    Re-entrant within the same request execution context so outer views that
    already hold a slot (e.g. v1 AssistantAskView) do not deadlock if an inner
    helper (e.g. query_planner Ollama fallback) also calls this guard.
    """
    if _qa_slot_held.get():
        yield
        return

    controller = _get_controller()
    lease = controller.acquire()
    token = _qa_slot_held.set(True)
    try:
        yield
    finally:
        _qa_slot_held.reset(token)
        lease.release()


def build_qa_overloaded_v2_ask_response(
    exc: QAOverloadedError,
    *,
    duration_ms: float = 0.0,
) -> Response:
    """Return a frontend-compatible JSON 503 payload for `/api/v1/assistant/v2/ask/`."""
    msg = str(exc) or OVERLOADED_MESSAGE
    resp = Response(
        {
            "status": "service_unavailable",
            "domain_state": None,
            "execution_mode": None,
            "interpreted_as": "",
            "result_type": None,
            "data": None,
            "suggestions": [],
            "clarification": None,
            "provenance": None,
            "safe_trace": [],
            "warnings": [msg],
            "error_code": exc.code,
            "next_conversation_context": None,
            "duration_ms": duration_ms,
            "answer": msg,
            "citations": [],
            "evidence": None,
            "verification_status": "not_applicable",
            "verification_issues": [],
            "detail": msg,
        },
        status=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    resp["Retry-After"] = str(exc.retry_after)
    return resp


def build_qa_overloaded_v2_plan_response(
    exc: QAOverloadedError,
    *,
    duration_ms: float = 0.0,
) -> Response:
    """Return a frontend-compatible JSON 503 payload for `/api/v1/assistant/v2/plan/`."""
    msg = str(exc) or OVERLOADED_MESSAGE
    resp = Response(
        {
            "domain_state": None,
            "execution_mode": "PLANNED",
            "interpreted_as": "",
            "plan": None,
            "validation_errors": [],
            "repair_attempts": 0,
            "safe_trace": [],
            "warnings": [msg],
            "error_code": exc.code,
            "duration_ms": duration_ms,
            "detail": msg,
        },
        status=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    resp["Retry-After"] = str(exc.retry_after)
    return resp


def build_qa_overloaded_v1_response(exc: QAOverloadedError) -> Response:
    """Return a frontend-compatible JSON 503 payload for v1 assistant endpoints."""
    msg = str(exc) or OVERLOADED_MESSAGE
    resp = Response(
        {
            "status": "error",
            "error_code": exc.code,
            "answer": msg,
            "citations": [],
            "insufficient_evidence": False,
            "warnings": [msg],
            "model": None,
            "plan": None,
            "evidence": {
                "publications": [],
                "related_suggestions": [],
                "faculty": [],
                "analytics": [],
                "evidence_ids": {"publications": [], "faculty": []},
            },
            "detail": msg,
        },
        status=status.HTTP_503_SERVICE_UNAVAILABLE,
    )
    resp["Retry-After"] = str(exc.retry_after)
    return resp


__all__ = [
    "DEFAULT_OLLAMA_CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_QA_MAX_CONCURRENT",
    "DEFAULT_QA_MAX_WAITING",
    "DEFAULT_QA_QUEUE_WAIT_SECONDS",
    "OVERLOADED_MESSAGE",
    "QAOverloadedError",
    "build_ollama_httpx_timeout",
    "build_qa_overloaded_v1_response",
    "build_qa_overloaded_v2_ask_response",
    "build_qa_overloaded_v2_plan_response",
    "get_ollama_connect_timeout",
    "get_qa_admission_config",
    "get_qa_admission_snapshot",
    "qa_admission_slot",
    "release_idle_db_connections",
    "reset_qa_admission_state",
]
