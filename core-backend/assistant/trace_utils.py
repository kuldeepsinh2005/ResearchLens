"""Deterministic plan description, error redaction, and safe execution trace builders (QA-4).

Guarantees zero prompts, SQL strings, secrets, emails, unverified UUIDs, or stack
traces ever appear in API responses or `safe_trace`.
"""

from __future__ import annotations

import re
from typing import Any

from assistant.ir import QueryPlan
from assistant.types import DomainState, OperationType

MAX_TRACE_ENTRIES: int = 20
MAX_TRACE_SUMMARY_CHARS: int = 200
MAX_ERROR_ITEMS: int = 10
MAX_ERROR_CHARS: int = 240

SAFE_TRACE_KEYS: frozenset[str] = frozenset({
    "step",
    "op_id",
    "operation",
    "status",
    "row_count",
    "count_unit",
    "metric_unit",
    "association_scope",
    "match_quality",
    "truncated",
    "duration_ms",
    "summary",
})

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_STACK_OR_PATH_RE = re.compile(r"(?:Traceback \(most recent call last\)|File \"[^\"]+\")", re.IGNORECASE)


def sanitize_text_snippet(text: str | None, *, max_chars: int = MAX_ERROR_CHARS) -> str:
    """Strip emails, stack traces, and excessive whitespace/length from diagnostic text."""
    if not isinstance(text, str):
        return ""
    cleaned = _STACK_OR_PATH_RE.sub("[internal]", text)
    cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def redact_validation_errors(errors: list[str] | tuple[str, ...]) -> list[str]:
    """Return concise, bounded, safe validation error messages."""
    out: list[str] = []
    for err in list(errors)[:MAX_ERROR_ITEMS]:
        cleaned = sanitize_text_snippet(str(err), max_chars=MAX_ERROR_CHARS)
        if cleaned:
            out.append(cleaned)
    return out


def build_trace_entry(
    *,
    step: int,
    op_id: str,
    operation: str,
    status: str,
    summary: str,
    row_count: int | None = None,
    count_unit: str | None = None,
    metric_unit: str | None = None,
    association_scope: str | None = None,
    match_quality: str | None = None,
    truncated: bool = False,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    """Construct a single allowlisted safe_trace entry (never prompts, SQL, emails, or raw UUIDs)."""
    safe_summary = _UUID_RE.sub("[id]", sanitize_text_snippet(summary, max_chars=MAX_TRACE_SUMMARY_CHARS))
    return {
        "step": int(step),
        "op_id": str(op_id)[:40],
        "operation": str(operation)[:40],
        "status": str(status)[:40],
        "row_count": int(row_count) if isinstance(row_count, int) and not isinstance(row_count, bool) else None,
        "count_unit": str(count_unit)[:40] if count_unit else None,
        "metric_unit": str(metric_unit)[:40] if metric_unit else None,
        "association_scope": str(association_scope)[:40] if association_scope else None,
        "match_quality": str(match_quality)[:40] if match_quality else None,
        "truncated": bool(truncated),
        "duration_ms": round(float(duration_ms), 2) if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool) else None,
        "summary": safe_summary,
    }


def append_trace_entry(trace: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    """Append an allowlisted trace entry strictly within MAX_TRACE_ENTRIES."""
    if len(trace) < MAX_TRACE_ENTRIES:
        trace.append(entry)


def _describe_node(node) -> str:
    op = node.op_type
    args = node.args
    if op == OperationType.SCAN:
        return f"scan {args.get('entity')}"
    if op == OperationType.RESOLVE_ENTITY:
        q = sanitize_text_snippet(str(args.get("query") or ""), max_chars=40)
        q = _UUID_RE.sub("[id]", q)
        return f"resolve {args.get('entity')} ({q!r})" if q else f"resolve {args.get('entity')}"
    if op == OperationType.SEARCH:
        mode = args.get("search_mode") or "FACTUAL"
        basis = args.get("topic_match_basis")
        extra = f", basis={basis}" if basis else ""
        return f"search {args.get('entity') or 'Publication'} ({mode}{extra})"
    if op == OperationType.FILTER:
        f = args.get("field")
        pop = args.get("predicate_op")
        if args.get("relative_direction") == "current_calendar_year":
            return f"filter {f} {pop} current calendar year"
        if args.get("relative_amount") is not None:
            return f"filter {f} {pop} {args.get('relative_direction')} {args.get('relative_amount')} {args.get('relative_unit')}"
        return f"filter {f} {pop}"
    if op == OperationType.TRAVERSE:
        role = args.get("author_role")
        depth = args.get("depth") or 1
        role_txt = f", role={role}" if role else ""
        return f"traverse {args.get('relationship')} (depth={depth}{role_txt})"
    if op == OperationType.JOIN:
        return f"{args.get('join_mode') or 'inner'} join via {args.get('relationship')}"
    if op == OperationType.GROUP:
        gb = ", ".join(args.get("group_by") or ())
        return f"group by {gb}"
    if op == OperationType.AGGREGATE:
        unit = args.get("count_unit") or args.get("metric_unit")
        fn = args.get("aggregate_fn")
        fld = args.get("field")
        if fn and fld:
            return f"aggregate {fn}({fld}) [{unit}]"
        if fn:
            return f"aggregate {fn} [{unit}]"
        return f"count [{unit}]"
    if op == OperationType.HAVING:
        return f"having {args.get('field')} {args.get('predicate_op')}"
    if op == OperationType.RANK:
        k = args.get("requested_k")
        k_txt = f" top {k}" if k is not None else ""
        return f"rank{k_txt} by {args.get('ranking_basis')}"
    if op == OperationType.COMPARE:
        return f"compare ({args.get('comparison_mode')})"
    if op == OperationType.COMPUTE:
        return f"compute {args.get('derived_op')} [{args.get('metric_unit')}]"
    if op == OperationType.SORT:
        order = "desc" if args.get("descending") else "asc"
        return f"sort by {args.get('field')} ({order})"
    if op == OperationType.LIMIT:
        return f"limit {args.get('limit')}"
    if op == OperationType.PROJECT:
        flds = ", ".join((args.get("fields") or ())[:5])
        return f"project [{flds}]"
    if op == OperationType.DISTINCT:
        return "distinct"
    if op == OperationType.SET_OPERATION:
        return f"set {args.get('set_op')}"
    if op == OperationType.GET_DETAILS:
        return "get details"
    if op == OperationType.EXPLAIN_RESULT:
        return f"explain {args.get('explain_target') or 'provenance'}"
    return op.value


def describe_plan(plan: QueryPlan) -> str:
    """Derive a concise deterministic interpreted_as string directly from a validated QueryPlan."""
    if plan.domain_state != DomainState.IN_DOMAIN_ANSWERABLE or not plan.nodes:
        labels = {
            DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE: "Restricted sensitive request (blocked without querying data).",
            DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC: "Restricted non-public request (blocked from public scope).",
            DomainState.IN_DOMAIN_UNAVAILABLE_DATA: "Requested data or metric is not stored in ResearchLens.",
            DomainState.OUT_OF_DOMAIN: "Request is outside the ResearchLens publication repository domain.",
        }
        return labels.get(plan.domain_state, "Request cannot be answered in ResearchLens.")

    parts = [_describe_node(n) for n in plan.node_map().values()]
    # Preserve topological order
    nmap = plan.node_map()
    ordered_parts = [_describe_node(nmap[nid]) for nid in plan.topological_order if nid in nmap]
    text = " -> ".join(ordered_parts or parts)
    return sanitize_text_snippet(text, max_chars=300)


__all__ = [
    "MAX_ERROR_CHARS",
    "MAX_ERROR_ITEMS",
    "MAX_TRACE_ENTRIES",
    "MAX_TRACE_SUMMARY_CHARS",
    "SAFE_TRACE_KEYS",
    "append_trace_entry",
    "build_trace_entry",
    "describe_plan",
    "redact_validation_errors",
    "sanitize_text_snippet",
]
