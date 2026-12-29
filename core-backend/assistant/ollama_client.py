"""Model-agnostic, deadline-aware Ollama client for QA-4 Query IR planning.

Security & transaction guarantees:
  - Uses `httpx.Client(follow_redirects=False)`.
  - Calls `POST {base_url}/api/chat` with `stream=False`, unmutated
    `format=PLANNER_JSON_SCHEMA`, and `options={"temperature": 0, "num_ctx": 4096}`.
  - Strictly executes outside `transaction.atomic()` and `read_only_timeout_block()`.
  - Enforces per-call timeout = `min(planner_timeout_s, remaining_deadline_s)` and
    refuses to start a request when `remaining_deadline_s < 2.0`.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from django.conf import settings
import httpx

from assistant.planner_schema import PLANNER_JSON_SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL: str = "http://host.docker.internal:11434"
DEFAULT_PLANNER_MODEL: str = "llama3.2:latest"
DEFAULT_PLANNER_TIMEOUT_SECONDS: float = 25.0
MIN_OLLAMA_DEADLINE_S: float = 2.0
PLANNER_NUM_CTX: int = 4096


class OllamaPlannerError(RuntimeError):
    """Structured error raised for Ollama transport, timeout, HTTP, or JSON failures."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def get_ollama_planner_config() -> tuple[str, str, float]:
    """Read Ollama planner configuration from Django settings without mutating v1 defaults."""
    base_url = str(
        getattr(settings, "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL) or DEFAULT_OLLAMA_BASE_URL
    ).strip().rstrip("/")
    model = str(
        getattr(settings, "QUERY_PLANNER_OLLAMA_MODEL", None)
        or getattr(settings, "OLLAMA_ANSWER_MODEL", DEFAULT_PLANNER_MODEL)
        or DEFAULT_PLANNER_MODEL
    ).strip()
    timeout_raw = getattr(
        settings, "ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS", DEFAULT_PLANNER_TIMEOUT_SECONDS
    )
    try:
        planner_timeout = float(timeout_raw)
    except (TypeError, ValueError):
        planner_timeout = DEFAULT_PLANNER_TIMEOUT_SECONDS
    if planner_timeout <= 0:
        planner_timeout = DEFAULT_PLANNER_TIMEOUT_SECONDS
    return base_url, model, planner_timeout


def _parse_and_log_ollama_response(
    response: httpx.Response,
    *,
    model: str,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    if response.status_code == 404:
        logger.warning("QA-4 Ollama model '%s' not found (HTTP 404).", model)
        raise OllamaPlannerError(
            "Configured query planner model is not available.",
            code="model_not_found",
        )
    if response.status_code >= 300:
        logger.warning("QA-4 Ollama planner returned HTTP %s.", response.status_code)
        raise OllamaPlannerError(
            "Query planner upstream service returned an error.",
            code="upstream_error",
        )

    try:
        envelope = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise OllamaPlannerError(
            "Query planner returned an unreadable response envelope.",
            code="malformed_planner_output",
        ) from exc

    if not isinstance(envelope, dict):
        raise OllamaPlannerError(
            "Query planner returned an unexpected response shape.",
            code="malformed_planner_output",
        )

    # Integer-only token diagnostics (zero prompt, user text, or raw JSON logged).
    prompt_eval = envelope.get("prompt_eval_count")
    eval_cnt = envelope.get("eval_count")
    usage: dict[str, int | None] = {
        "prompt_eval_count": prompt_eval if isinstance(prompt_eval, int) and not isinstance(prompt_eval, bool) else None,
        "eval_count": eval_cnt if isinstance(eval_cnt, int) and not isinstance(eval_cnt, bool) else None,
    }
    if usage["prompt_eval_count"] is not None or usage["eval_count"] is not None:
        logger.info(
            "QA-4 Ollama planner tokens: prompt_eval_count=%s eval_count=%s",
            usage["prompt_eval_count"],
            usage["eval_count"],
        )

    message = envelope.get("message")
    raw_content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise OllamaPlannerError(
            "Query planner returned empty output.",
            code="malformed_planner_output",
        )

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise OllamaPlannerError(
            "Query planner returned malformed JSON.",
            code="malformed_planner_output",
        ) from exc

    if not isinstance(parsed, dict):
        raise OllamaPlannerError(
            "Query planner JSON output must be an object.",
            code="malformed_planner_output",
        )
    return parsed, usage


def call_ollama_planner_with_usage(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    remaining_deadline_s: float,
    model_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    """Invoke Ollama /api/chat and return `(parsed_plan, integer_token_usage)`."""
    if remaining_deadline_s < MIN_OLLAMA_DEADLINE_S:
        raise OllamaPlannerError(
            "Insufficient request time remaining to invoke the query planner.",
            code="timeout",
        )

    base_url, default_model, planner_timeout_s = get_ollama_planner_config()
    model = (model_override or default_model).strip()
    effective_timeout = min(planner_timeout_s, float(remaining_deadline_s))

    body = {
        "model": model,
        "stream": False,
        "format": PLANNER_JSON_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": PLANNER_NUM_CTX,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }

    try:
        with httpx.Client(timeout=effective_timeout, follow_redirects=False) as client:
            response = client.post(f"{base_url}/api/chat", json=body)
    except httpx.TimeoutException as exc:
        logger.warning("QA-4 Ollama planner timed out (timeout=%.2fs).", effective_timeout)
        raise OllamaPlannerError("Query planner request timed out.", code="timeout") from exc
    except httpx.RequestError as exc:
        logger.warning("QA-4 Ollama planner unreachable (%s).", type(exc).__name__)
        raise OllamaPlannerError(
            "Query planner service is currently unavailable.",
            code="service_unavailable",
        ) from exc

    return _parse_and_log_ollama_response(response, model=model)


def call_ollama_planner(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    remaining_deadline_s: float,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Invoke Ollama /api/chat with strict structured JSON output and bounded timeout."""
    parsed, _ = call_ollama_planner_with_usage(
        system_prompt=system_prompt,
        user_payload=user_payload,
        remaining_deadline_s=remaining_deadline_s,
        model_override=model_override,
    )
    return parsed


__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_PLANNER_MODEL",
    "DEFAULT_PLANNER_TIMEOUT_SECONDS",
    "MIN_OLLAMA_DEADLINE_S",
    "OllamaPlannerError",
    "PLANNER_NUM_CTX",
    "call_ollama_planner",
    "call_ollama_planner_with_usage",
    "get_ollama_planner_config",
]
