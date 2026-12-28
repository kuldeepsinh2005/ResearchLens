"""Security & anti-SQL / anti-ORM / deny-list validators for Query IR."""

from __future__ import annotations

import re
from typing import Any

from assistant.registries import DENIED_ENTITIES, is_denied_field

_SQL_KEYWORD_RE = re.compile(
    r"\b(?:SELECT|FROM|JOIN|WHERE|INSERT|UPDATE|DELETE|DROP|ALTER|UNION|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
_SQL_COMMENT_OR_SEMI_RE = re.compile(r"(?:;|--|/\*|\*/)")
_CALL_PATTERN_RE = re.compile(r"[()]")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]*$")

STRUCTURAL_ARG_KEYS: frozenset[str] = frozenset({
    "entity",
    "field",
    "predicate_op",
    "relationship",
    "direction",
    "count_unit",
    "metric_unit",
    "aggregate_fn",
    "derived_op",
    "set_op",
    "secondary_sort",
    "ranking_basis",
    "association_scope",
    "author_role",
    "topic_match_basis",
    "match_quality",
    "search_mode",
    "join_mode",
    "comparison_mode",
    "explain_target",
    "relative_unit",
    "relative_direction",
    "left_ref",
    "right_ref",
})


_ALLOWED_SET_OPS = frozenset({"union", "intersection", "difference"})


def check_structural_identifier_safety(value: str, *, key_name: str) -> list[str]:
    """Reject SQL fragments, Django ORM `__` lookups, executable calls, and unsafe syntax."""
    errors: list[str] = []
    if not isinstance(value, str) or not value.strip():
        return [f"Structural field '{key_name}' must be a non-empty string."]
    if key_name.endswith(".set_op") and value.strip() in _ALLOWED_SET_OPS:
        return []
    if _SQL_COMMENT_OR_SEMI_RE.search(value) or _SQL_KEYWORD_RE.search(value):
        errors.append(f"SQL syntax rejected in structural field '{key_name}': {value!r}")
    if "__" in value:
        errors.append(f"Django ORM lookup syntax ('__') rejected in '{key_name}': {value!r}")
    if _CALL_PATTERN_RE.search(value):
        errors.append(f"Executable expression syntax rejected in '{key_name}': {value!r}")
    if not _SAFE_IDENT_RE.match(value.strip()):
        errors.append(f"Unsafe identifier characters in '{key_name}': {value!r}")
    return errors


def _validate_field_security(entity_hint: str | None, field_ref: str, *, node_id: str) -> list[str]:
    errors: list[str] = []
    errors.extend(check_structural_identifier_safety(field_ref, key_name=f"{node_id}.field"))
    if "." in field_ref:
        ent, fname = field_ref.split(".", 1)
        if ent in DENIED_ENTITIES:
            errors.append(f"Node '{node_id}': denied internal entity '{ent}'.")
        if is_denied_field(ent, fname):
            errors.append(f"Node '{node_id}': denied sensitive/internal field '{ent}.{fname}'.")
    elif entity_hint:
        if is_denied_field(entity_hint, field_ref):
            errors.append(f"Node '{node_id}': denied sensitive/internal field '{entity_hint}.{field_ref}'.")
    return errors


def validate_security(raw_plan: dict[str, Any]) -> list[str]:
    """Enforce deny-list, anti-SQL, anti-ORM, and structural safety across a raw planner dict."""
    errors: list[str] = []
    nodes = raw_plan.get("nodes")
    if not isinstance(nodes, list):
        return ["Plan 'nodes' must be a list."]

    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "<unknown>")
        args = node.get("args")
        if not isinstance(args, dict):
            continue
        ent_hint = args.get("entity") if isinstance(args.get("entity"), str) else None

        if ent_hint and ent_hint in DENIED_ENTITIES:
            errors.append(f"Node '{nid}': denied internal entity '{ent_hint}'.")

        for k in STRUCTURAL_ARG_KEYS:
            v = args.get(k)
            if v is None:
                continue
            if not isinstance(v, str):
                errors.append(f"Node '{nid}': structural field '{k}' must be a string or null.")
                continue
            if k == "field":
                errors.extend(_validate_field_security(ent_hint, v, node_id=nid))
            else:
                errors.extend(check_structural_identifier_safety(v, key_name=f"{nid}.{k}"))

        for list_key in ("group_by", "fields"):
            lv = args.get(list_key)
            if lv is None:
                continue
            if not isinstance(lv, list):
                errors.append(f"Node '{nid}': '{list_key}' must be a list or null.")
                continue
            for item in lv:
                if not isinstance(item, str):
                    errors.append(f"Node '{nid}': '{list_key}' entries must be strings.")
                    continue
                errors.extend(_validate_field_security(ent_hint, item, node_id=nid))

    return errors
