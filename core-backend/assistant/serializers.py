"""Strict request validation for ResearchLens Q&A v2 APIs (QA-4)."""

from __future__ import annotations

from typing import Any

from .session_context import (
    ContextValidationError,
    ValidatedConversationContext,
    validate_conversation_context,
)

MAX_QUESTION_CHARS: int = 1000
ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset({"question", "conversation_context"})


class RequestValidationError(ValueError):
    """Raised on malformed v2 request bodies, spoofed caller_scope, or unknown keys (HTTP 400)."""

    def __init__(self, message: str, *, code: str = "invalid_request") -> None:
        super().__init__(message)
        self.code = code


def validate_assistant_v2_request(raw: Any) -> tuple[str, ValidatedConversationContext]:
    """Validate POST body for `/api/v1/assistant/v2/plan/` and `/ask/`.

    Explicitly rejects client-supplied `caller_scope`, unknown keys, blank or
    oversized questions (>1000 chars), and malformed `conversation_context`.
    """
    if not isinstance(raw, dict):
        raise RequestValidationError("Request body must be a JSON object.")

    if "caller_scope" in raw:
        raise RequestValidationError(
            "Client-supplied 'caller_scope' is not allowed; visibility scope is server-controlled.",
            code="forbidden_caller_scope",
        )

    unknown_keys = sorted(set(raw.keys()) - ALLOWED_REQUEST_KEYS)
    if unknown_keys:
        raise RequestValidationError(
            f"Unknown request properties are not allowed: {', '.join(unknown_keys)}."
        )

    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        raise RequestValidationError("'question' is required and must be a non-blank string.")
    cleaned_question = question.strip()
    if len(cleaned_question) > MAX_QUESTION_CHARS:
        raise RequestValidationError(
            f"'question' exceeds maximum length of {MAX_QUESTION_CHARS} characters."
        )

    try:
        ctx = validate_conversation_context(raw.get("conversation_context"))
    except ContextValidationError as exc:
        raise RequestValidationError(str(exc), code=exc.code) from exc

    return cleaned_question, ctx


__all__ = [
    "ALLOWED_REQUEST_KEYS",
    "MAX_QUESTION_CHARS",
    "RequestValidationError",
    "validate_assistant_v2_request",
]
