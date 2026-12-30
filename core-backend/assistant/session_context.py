"""Allowlisted in-memory conversation context validation, UUID re-verification, and fingerprinting (QA-4).

Zero database, cookie, session, or Redis persistence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any
import uuid

from departments.models import Department
from faculty.models import FacultyProfile
from publications.retrieval import get_active_public_faculty_queryset
from publications.services import get_public_publications_queryset

from assistant.ir import QueryPlan
from assistant.runtime_types import TrustedResolutionBinding
from assistant.trace_utils import sanitize_text_snippet
from assistant.types import OperationType, ResultType

MAX_RECENT_MESSAGES: int = 6
MAX_MESSAGE_CHARS: int = 500
MAX_REFERENCED_IDS: int = 10
MAX_SUMMARY_CHARS: int = 300

ALLOWED_CONTEXT_KEYS: frozenset[str] = frozenset({
    "recent_messages",
    "referenced_publication_ids",
    "referenced_faculty_ids",
    "referenced_department_ids",
    "last_interpreted_summary",
})
ALLOWED_MESSAGE_KEYS: frozenset[str] = frozenset({"role", "content"})
ALLOWED_MESSAGE_ROLES: frozenset[str] = frozenset({"user", "assistant"})

_UUID_SHAPE_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


class ContextValidationError(ValueError):
    """Raised when client-supplied conversation_context fails strict schema/type/UUID validation."""

    def __init__(self, message: str, *, code: str = "invalid_context") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ValidatedConversationContext:
    """Bounded, syntactically validated conversation context prior to public DB re-verification."""

    recent_messages: tuple[dict[str, str], ...] = ()
    referenced_publication_ids: tuple[str, ...] = ()
    referenced_faculty_ids: tuple[str, ...] = ()
    referenced_department_ids: tuple[str, ...] = ()
    last_interpreted_summary: str | None = None
    # Server-reverified canonical entity references ONLY (never accepted from clients).
    canonical_entities: tuple[dict[str, str], ...] = ()

    def all_uuids(self) -> frozenset[str]:
        return frozenset(
            self.referenced_publication_ids
            + self.referenced_faculty_ids
            + self.referenced_department_ids
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "recent_messages": [dict(m) for m in self.recent_messages],
            "referenced_publication_ids": list(self.referenced_publication_ids),
            "referenced_faculty_ids": list(self.referenced_faculty_ids),
            "referenced_department_ids": list(self.referenced_department_ids),
            "last_interpreted_summary": self.last_interpreted_summary,
        }


def _parse_canonical_uuid(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ContextValidationError(f"'{field_name}' entries must be UUID strings.")
    stripped = value.strip()
    if not stripped:
        raise ContextValidationError(f"'{field_name}' entries must not be blank.")
    try:
        return str(uuid.UUID(stripped))
    except ValueError as exc:
        raise ContextValidationError(f"'{field_name}' contains a malformed UUID.") from exc


def _validate_uuid_list(raw_list: Any, *, field_name: str) -> tuple[str, ...]:
    if raw_list is None:
        return ()
    if not isinstance(raw_list, list):
        raise ContextValidationError(f"'{field_name}' must be a list of UUID strings.")
    if len(raw_list) > MAX_REFERENCED_IDS:
        raise ContextValidationError(
            f"'{field_name}' exceeds maximum of {MAX_REFERENCED_IDS} UUIDs."
        )
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        cid = _parse_canonical_uuid(item, field_name=field_name)
        if cid not in seen:
            seen.add(cid)
            deduped.append(cid)
    return tuple(deduped)


def validate_conversation_context(raw: Any) -> ValidatedConversationContext:
    """Strictly validate allowlisted client-supplied conversation_context (HTTP 400 on errors)."""
    if raw is None:
        return ValidatedConversationContext()
    if not isinstance(raw, dict):
        raise ContextValidationError("'conversation_context' must be a JSON object.")

    unknown_keys = sorted(set(raw.keys()) - ALLOWED_CONTEXT_KEYS)
    if unknown_keys:
        raise ContextValidationError(
            f"Unknown conversation_context keys are not allowed: {', '.join(unknown_keys)}."
        )

    messages: list[dict[str, str]] = []
    raw_msgs = raw.get("recent_messages")
    if raw_msgs is not None:
        if not isinstance(raw_msgs, list):
            raise ContextValidationError("'recent_messages' must be a list.")
        if len(raw_msgs) > MAX_RECENT_MESSAGES:
            raise ContextValidationError(
                f"'recent_messages' exceeds maximum of {MAX_RECENT_MESSAGES} messages."
            )
        for idx, msg in enumerate(raw_msgs):
            if not isinstance(msg, dict):
                raise ContextValidationError(f"'recent_messages[{idx}]' must be an object.")
            extra_msg_keys = sorted(set(msg.keys()) - ALLOWED_MESSAGE_KEYS)
            if extra_msg_keys:
                raise ContextValidationError(
                    f"'recent_messages[{idx}]' contains unknown keys: {', '.join(extra_msg_keys)}."
                )
            role = msg.get("role")
            content = msg.get("content")
            if role not in ALLOWED_MESSAGE_ROLES:
                raise ContextValidationError(
                    f"'recent_messages[{idx}].role' must be 'user' or 'assistant'."
                )
            if not isinstance(content, str):
                raise ContextValidationError(
                    f"'recent_messages[{idx}].content' must be a string."
                )
            if len(content) > MAX_MESSAGE_CHARS:
                raise ContextValidationError(
                    f"'recent_messages[{idx}].content' exceeds {MAX_MESSAGE_CHARS} characters."
                )
            messages.append({"role": role, "content": content.strip()})

    pub_ids = _validate_uuid_list(
        raw.get("referenced_publication_ids"), field_name="referenced_publication_ids"
    )
    fac_ids = _validate_uuid_list(
        raw.get("referenced_faculty_ids"), field_name="referenced_faculty_ids"
    )
    dept_ids = _validate_uuid_list(
        raw.get("referenced_department_ids"), field_name="referenced_department_ids"
    )

    summary = raw.get("last_interpreted_summary")
    if summary is not None:
        if not isinstance(summary, str):
            raise ContextValidationError("'last_interpreted_summary' must be a string or null.")
        if len(summary) > MAX_SUMMARY_CHARS:
            raise ContextValidationError(
                f"'last_interpreted_summary' exceeds {MAX_SUMMARY_CHARS} characters."
            )
        summary = summary.strip() or None

    return ValidatedConversationContext(
        recent_messages=tuple(messages),
        referenced_publication_ids=pub_ids,
        referenced_faculty_ids=fac_ids,
        referenced_department_ids=dept_ids,
        last_interpreted_summary=summary,
    )


def reverify_context_uuids(ctx: ValidatedConversationContext) -> ValidatedConversationContext:
    """Re-verify every carried-over UUID against current public querysets and rebuild canonical labels.

    Syntactically valid UUIDs that are nonexistent, inactive, or non-public are
    silently dropped so private record existence is never leaked. Canonical labels
    always come strictly from live public DB rows, never from client input.
    """
    pub_ids: tuple[str, ...] = ()
    fac_ids: tuple[str, ...] = ()
    dept_ids: tuple[str, ...] = ()
    canonical: list[dict[str, str]] = []

    if ctx.referenced_publication_ids:
        pub_map = {
            str(pid): sanitize_text_snippet(str(title or "").strip(), max_chars=160)
            for pid, title in get_public_publications_queryset()
            .filter(id__in=list(ctx.referenced_publication_ids))
            .values_list("id", "title")
        }
        pub_ids = tuple(x for x in ctx.referenced_publication_ids if x in pub_map)
        for pid in pub_ids:
            if pub_map[pid]:
                canonical.append({"id": pid, "entity": "Publication", "label": pub_map[pid]})

    if ctx.referenced_faculty_ids:
        fac_map = {
            str(fid): sanitize_text_snippet(str(name or "").strip(), max_chars=120)
            for fid, name in get_active_public_faculty_queryset()
            .filter(id__in=list(ctx.referenced_faculty_ids))
            .values_list("id", "full_name")
        }
        fac_ids = tuple(x for x in ctx.referenced_faculty_ids if x in fac_map)
        for fid in fac_ids:
            if fac_map[fid]:
                canonical.append({"id": fid, "entity": "FacultyProfile", "label": fac_map[fid]})

    if ctx.referenced_department_ids:
        dept_map = {
            str(did): sanitize_text_snippet(f"{code} — {name}".strip(), max_chars=120)
            for did, code, name in Department.objects.filter(
                is_active=True, id__in=list(ctx.referenced_department_ids)
            ).values_list("id", "code", "name")
        }
        dept_ids = tuple(x for x in ctx.referenced_department_ids if x in dept_map)
        for did in dept_ids:
            if dept_map[did]:
                canonical.append({"id": did, "entity": "Department", "label": dept_map[did]})

    return ValidatedConversationContext(
        recent_messages=ctx.recent_messages,
        referenced_publication_ids=pub_ids,
        referenced_faculty_ids=fac_ids,
        referenced_department_ids=dept_ids,
        last_interpreted_summary=ctx.last_interpreted_summary,
        canonical_entities=tuple(canonical),
    )


def _is_uuid_string(value: str) -> bool:
    return bool(_UUID_SHAPE_RE.match(value.strip()))


def _collect_uuid_strings(value: Any, found: list[str]) -> None:
    if isinstance(value, str):
        if _is_uuid_string(value):
            found.append(str(uuid.UUID(value.strip())))
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_uuid_strings(item, found)
    elif isinstance(value, dict):
        for v in value.values():
            _collect_uuid_strings(v, found)


def validate_plan_uuids(
    plan: QueryPlan,
    trusted_uuids: frozenset[str],
) -> list[str]:
    """Validate every UUID literal in filter/having predicates against trusted allowlist.

    - Inspects ALL `args["value"]` scalars and lists (recursively) across `filter`
      and `having` predicates (including `eq`, `neq`, `in`, `not_in`, `between`).
    - Permits standalone UUID literals inside `resolve_entity.query` because
      `resolve_entity` enforces public-visibility lookup and returns `NOT_FOUND`
      uniformly for missing/non-public IDs.
    """
    errors: list[str] = []
    normalized_trusted = {str(uuid.UUID(u)) for u in trusted_uuids if _is_uuid_string(u)}

    for node in plan.nodes:
        if node.op_type == OperationType.RESOLVE_ENTITY:
            continue
        if node.op_type not in {OperationType.FILTER, OperationType.HAVING}:
            # Defense-in-depth: catch any accidental UUID literal placed inside value args elsewhere.
            val = node.args.get("value")
            if val is not None:
                found_other: list[str] = []
                _collect_uuid_strings(val, found_other)
                for uid in found_other:
                    if uid not in normalized_trusted:
                        errors.append(
                            f"Node '{node.node_id}': untrusted UUID literal rejected (must come from verified context or resolution binding)."
                        )
            continue

        val = node.args.get("value")
        if val is None:
            continue
        found_uuids: list[str] = []
        _collect_uuid_strings(val, found_uuids)
        for uid in found_uuids:
            if uid not in normalized_trusted:
                errors.append(
                    f"Node '{node.node_id}': untrusted UUID literal in '{node.op_type.value}' predicate rejected "
                    "(resolve entity first or use a verified session UUID)."
                )
    return errors


def _format_assistant_context_entry(interpreted_as: str | None, verified_summary: str | None) -> str:
    interp = sanitize_text_snippet(interpreted_as or "", max_chars=MAX_MESSAGE_CHARS)
    ver = sanitize_text_snippet(verified_summary or "", max_chars=MAX_SUMMARY_CHARS)
    if interp and ver:
        return f"Interpreted: {interp} | Result: {ver}"[:MAX_MESSAGE_CHARS]
    return (ver or interp)[:MAX_MESSAGE_CHARS]


def enrich_next_conversation_context(
    next_ctx: dict[str, Any] | None,
    *,
    verified_summary: str | None,
) -> dict[str, Any] | None:
    """Attach a bounded verified factual answer summary into `next_conversation_context` (D-2).

    Preserves the exact 5 allowlisted keys so the frontend contract stays unchanged.
    """
    if not isinstance(next_ctx, dict) or not verified_summary or not verified_summary.strip():
        return next_ctx
    clean_ver = sanitize_text_snippet(verified_summary.strip(), max_chars=MAX_SUMMARY_CHARS)
    if not clean_ver:
        return next_ctx

    updated = dict(next_ctx)
    raw_msgs = list(updated.get("recent_messages") or [])
    prior_interp = ""
    if raw_msgs and isinstance(raw_msgs[-1], dict) and raw_msgs[-1].get("role") == "assistant":
        prior_interp = str(raw_msgs[-1].get("content") or "")
        if prior_interp.startswith("Interpreted: ") and " | Result: " in prior_interp:
            prior_interp = prior_interp.split(" | Result: ", 1)[0].removeprefix("Interpreted: ").strip()
        raw_msgs[-1] = {
            "role": "assistant",
            "content": _format_assistant_context_entry(prior_interp, clean_ver),
        }
    else:
        prior_interp = str(updated.get("last_interpreted_summary") or "")
        raw_msgs.append({
            "role": "assistant",
            "content": _format_assistant_context_entry(prior_interp, clean_ver),
        })
        raw_msgs = raw_msgs[-MAX_RECENT_MESSAGES:]

    updated["recent_messages"] = raw_msgs
    if prior_interp:
        short_interp = sanitize_text_snippet(prior_interp, max_chars=140)
        combined = f"{short_interp} | {clean_ver}"
        updated["last_interpreted_summary"] = sanitize_text_snippet(
            combined, max_chars=MAX_SUMMARY_CHARS
        )
    else:
        updated["last_interpreted_summary"] = clean_ver
    return updated


def build_next_conversation_context(
    *,
    final_result: Any | None,
    interpreted_as: str | None,
    prior_context: ValidatedConversationContext | None = None,
    question: str | None = None,
    verified_summary: str | None = None,
) -> dict[str, Any]:
    """Construct next_conversation_context strictly from verified factual provenance source_ids.

    NEVER copies UUIDs from SuggestionSet, suggestions, or AMBIGUOUS/SUGGESTED candidates.
    """
    pub_ids: list[str] = []
    fac_ids: list[str] = []
    dept_ids: list[str] = []

    if (
        final_result is not None
        and final_result.result_type != ResultType.SUGGESTION_SET
        and final_result.result_type != ResultType.RESOLUTION_RESULT
    ):
        src = final_result.provenance.source_ids
        pub_ids = list(src.publications[:MAX_REFERENCED_IDS])
        fac_ids = list(src.faculty_profiles[:MAX_REFERENCED_IDS])
        dept_ids = list(src.departments[:MAX_REFERENCED_IDS])
    elif (
        final_result is not None
        and final_result.result_type == ResultType.RESOLUTION_RESULT
        and final_result.resolution is not None
        and final_result.resolution.resolved_id is not None
    ):
        src = final_result.provenance.source_ids
        pub_ids = list(src.publications[:MAX_REFERENCED_IDS])
        fac_ids = list(src.faculty_profiles[:MAX_REFERENCED_IDS])
        dept_ids = list(src.departments[:MAX_REFERENCED_IDS])

    recent: list[dict[str, str]] = list(prior_context.recent_messages) if prior_context else []
    if question and question.strip():
        recent.append({"role": "user", "content": question.strip()[:MAX_MESSAGE_CHARS]})
    if verified_summary and verified_summary.strip():
        recent.append({
            "role": "assistant",
            "content": _format_assistant_context_entry(interpreted_as, verified_summary),
        })
    elif interpreted_as and interpreted_as.strip():
        recent.append({"role": "assistant", "content": interpreted_as.strip()[:MAX_MESSAGE_CHARS]})
    recent = recent[-MAX_RECENT_MESSAGES:]

    summary_raw = verified_summary or interpreted_as or ""
    if verified_summary and interpreted_as:
        short_interp = sanitize_text_snippet(interpreted_as, max_chars=140)
        summary_raw = f"{short_interp} | {sanitize_text_snippet(verified_summary, max_chars=MAX_SUMMARY_CHARS)}"
    summary = summary_raw.strip()[:MAX_SUMMARY_CHARS] or None
    return {
        "recent_messages": recent,
        "referenced_publication_ids": pub_ids,
        "referenced_faculty_ids": fac_ids,
        "referenced_department_ids": dept_ids,
        "last_interpreted_summary": summary,
    }


def plan_fingerprint(
    plan: QueryPlan,
    bindings: tuple[TrustedResolutionBinding, ...] | list[TrustedResolutionBinding] = (),
) -> str:
    """Compute SHA-256 fingerprint of canonical plan JSON (excluding plan_id) + active bindings."""
    payload = plan.to_dict()
    payload.pop("plan_id", None)
    binding_pairs = sorted((b.entity_name, b.resolved_id) for b in bindings)
    canonical = json.dumps(
        {"plan": payload, "bindings": binding_pairs},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_untrusted_context_payload(ctx: ValidatedConversationContext) -> dict[str, Any]:
    """Serialize reverified context and server-derived canonical entity labels for the LLM user message."""
    ambiguous_pronoun_hints: list[str] = []
    fac_entities = [e for e in ctx.canonical_entities if e.get("entity") == "FacultyProfile"]
    pub_entities = [e for e in ctx.canonical_entities if e.get("entity") == "Publication"]
    dept_entities = [e for e in ctx.canonical_entities if e.get("entity") == "Department"]

    if len(ctx.referenced_faculty_ids) > 1:
        ambiguous_pronoun_hints.append(
            "Multiple faculty IDs exist in context; if the user uses a singular reference "
            "('he', 'she', 'that faculty'), do NOT guess one arbitrarily."
        )
    elif len(fac_entities) == 1:
        ambiguous_pronoun_hints.append(
            f"Single faculty in context: {fac_entities[0]['label']!r}; singular pronouns ('he'/'she'/'his'/'her') refer to this entity unless a new name is given."
        )
    if len(ctx.referenced_publication_ids) > 1:
        ambiguous_pronoun_hints.append(
            "Multiple publication IDs exist in context; if the user uses a singular reference "
            "('it', 'that paper'), do NOT guess one arbitrarily."
        )
    elif len(pub_entities) == 1:
        ambiguous_pronoun_hints.append(
            f"Single publication in context: {pub_entities[0]['label']!r}; singular references ('it'/'that paper') refer to this entity unless a new title is given."
        )
    if len(ctx.referenced_department_ids) > 1:
        ambiguous_pronoun_hints.append(
            "Multiple department IDs exist in context; if the user uses a singular reference "
            "('that department'), do NOT guess one arbitrarily."
        )
    elif len(dept_entities) == 1:
        ambiguous_pronoun_hints.append(
            f"Single department in context: {dept_entities[0]['label']!r}."
        )

    payload: dict[str, Any] = {
        "recent_messages": list(ctx.recent_messages),
        "referenced_publication_ids": list(ctx.referenced_publication_ids),
        "referenced_faculty_ids": list(ctx.referenced_faculty_ids),
        "referenced_department_ids": list(ctx.referenced_department_ids),
        "last_interpreted_summary": ctx.last_interpreted_summary,
        "reference_notes": ambiguous_pronoun_hints,
    }
    if ctx.canonical_entities:
        payload["referenced_entities"] = [dict(e) for e in ctx.canonical_entities]
    return payload


def parse_standalone_uuid(text: str | None) -> str | None:
    """Return canonical UUID string if stripped input is strictly a single standalone UUID."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not _UUID_SHAPE_RE.match(stripped):
        return None
    try:
        return str(uuid.UUID(stripped))
    except ValueError:
        return None


__all__ = [
    "ALLOWED_CONTEXT_KEYS",
    "ContextValidationError",
    "MAX_MESSAGE_CHARS",
    "MAX_RECENT_MESSAGES",
    "MAX_REFERENCED_IDS",
    "MAX_SUMMARY_CHARS",
    "ValidatedConversationContext",
    "build_next_conversation_context",
    "build_untrusted_context_payload",
    "enrich_next_conversation_context",
    "parse_standalone_uuid",
    "plan_fingerprint",
    "reverify_context_uuids",
    "validate_conversation_context",
    "validate_plan_uuids",
]
