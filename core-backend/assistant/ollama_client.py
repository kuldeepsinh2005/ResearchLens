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

from assistant.admission import build_ollama_httpx_timeout, release_idle_db_connections
from assistant.planner_schema import PLANNER_JSON_SCHEMA

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL: str = "http://host.docker.internal:11434"
DEFAULT_PLANNER_MODEL: str = "llama3.2:latest"
DEFAULT_PLANNER_TIMEOUT_SECONDS: float = 25.0
MIN_OLLAMA_DEADLINE_S: float = 2.0
PLANNER_NUM_CTX: int = 4096
QUERY_SPEC_NUM_PREDICT: int = 640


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
    log_label: str = "planner",
) -> tuple[dict[str, Any], dict[str, int | None]]:
    label_prefix = "QA-5 Ollama answer" if log_label == "answer" else "QA-4 Ollama planner"
    role_desc = "Answer generator" if log_label == "answer" else "Query planner"
    if response.status_code == 404:
        logger.warning("%s model '%s' not found (HTTP 404).", label_prefix, model)
        raise OllamaPlannerError(
            f"Configured {role_desc.lower()} model is not available.",
            code="model_not_found",
        )
    if response.status_code >= 300:
        logger.warning("%s returned HTTP %s.", label_prefix, response.status_code)
        raise OllamaPlannerError(
            f"{role_desc} upstream service returned an error.",
            code="upstream_error",
        )

    try:
        envelope = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise OllamaPlannerError(
            f"{role_desc} returned an unreadable response envelope.",
            code="malformed_planner_output",
        ) from exc

    if not isinstance(envelope, dict):
        raise OllamaPlannerError(
            f"{role_desc} returned an unexpected response shape.",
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
            "%s tokens: prompt_eval_count=%s eval_count=%s",
            label_prefix,
            usage["prompt_eval_count"],
            usage["eval_count"],
        )

    message = envelope.get("message")
    raw_content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise OllamaPlannerError(
            f"{role_desc} returned empty output.",
            code="malformed_planner_output",
        )

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise OllamaPlannerError(
            f"{role_desc} returned malformed JSON.",
            code="malformed_planner_output",
        ) from exc

    if not isinstance(parsed, dict):
        raise OllamaPlannerError(
            f"{role_desc} JSON output must be an object.",
            code="malformed_planner_output",
        )
    return parsed, usage


def call_ollama_chat_json(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    json_schema: dict[str, Any],
    remaining_deadline_s: float,
    timeout_s: float,
    model: str,
    num_predict: int = 512,
    log_label: str = "planner",
    include_num_predict: bool = True,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    """Low-level deadline-aware Ollama /api/chat JSON helper (strictly outside DB timeouts)."""
    label_prefix = "QA-5 Ollama answer" if log_label == "answer" else "QA-4 Ollama planner"
    role_desc = "Answer generator" if log_label == "answer" else "Query planner"
    if remaining_deadline_s < MIN_OLLAMA_DEADLINE_S:
        raise OllamaPlannerError(
            f"Insufficient request time remaining to invoke the {role_desc.lower()}.",
            code="timeout",
        )

    base_url = str(
        getattr(settings, "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL) or DEFAULT_OLLAMA_BASE_URL
    ).strip().rstrip("/")
    effective_timeout = min(float(timeout_s), float(remaining_deadline_s))
    options: dict[str, Any] = {
        "temperature": 0,
        "num_ctx": PLANNER_NUM_CTX,
    }
    if include_num_predict:
        options["num_predict"] = int(num_predict)

    body: dict[str, Any] = {
        "model": model.strip(),
        "stream": False,
        "format": json_schema,
        "options": options,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    if getattr(settings, "OLLAMA_DISABLE_THINKING", False):
        body["think"] = False

    release_idle_db_connections()
    client_timeout = build_ollama_httpx_timeout(effective_timeout)
    try:
        with httpx.Client(timeout=client_timeout, follow_redirects=False) as client:
            response = client.post(f"{base_url}/api/chat", json=body)
    except httpx.TimeoutException as exc:
        logger.warning("%s timed out (timeout=%.2fs).", label_prefix, effective_timeout)
        raise OllamaPlannerError(f"{role_desc} request timed out.", code="timeout") from exc
    except httpx.RequestError as exc:
        logger.warning("%s unreachable (%s).", label_prefix, type(exc).__name__)
        raise OllamaPlannerError(
            f"{role_desc} service is currently unavailable.",
            code="service_unavailable",
        ) from exc

    return _parse_and_log_ollama_response(response, model=model.strip(), log_label=log_label)


def call_ollama_planner_with_usage(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    remaining_deadline_s: float,
    model_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, int | None]]:
    """Invoke Ollama /api/chat and return `(parsed_plan, integer_token_usage)`."""
    _, default_model, planner_timeout_s = get_ollama_planner_config()
    model = (model_override or default_model).strip()
    return call_ollama_chat_json(
        system_prompt=system_prompt,
        user_payload=user_payload,
        json_schema=PLANNER_JSON_SCHEMA,
        remaining_deadline_s=remaining_deadline_s,
        timeout_s=planner_timeout_s,
        model=model,
        log_label="planner",
        include_num_predict=False,
    )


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


def call_ollama_query_spec(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    json_schema: dict[str, Any],
    remaining_deadline_s: float,
    num_predict: int = QUERY_SPEC_NUM_PREDICT,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Invoke Ollama /api/chat with a bounded `num_predict` for flat `QuerySpec` planning."""
    _, default_model, planner_timeout_s = get_ollama_planner_config()
    model = (model_override or default_model).strip()
    parsed, _ = call_ollama_chat_json(
        system_prompt=system_prompt,
        user_payload=user_payload,
        json_schema=json_schema,
        remaining_deadline_s=remaining_deadline_s,
        timeout_s=planner_timeout_s,
        model=model,
        num_predict=num_predict,
        log_label="planner",
        include_num_predict=True,
    )
    return parsed


__all__ = [
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_PLANNER_MODEL",
    "DEFAULT_PLANNER_TIMEOUT_SECONDS",
    "MIN_OLLAMA_DEADLINE_S",
    "OllamaPlannerError",
    "PLANNER_NUM_CTX",
    "QUERY_SPEC_NUM_PREDICT",
    "call_ollama_chat_json",
    "call_ollama_planner",
    "call_ollama_planner_with_usage",
    "call_ollama_query_spec",
    "get_ollama_planner_config",
]
