"""Deterministic planner-to-answer intent hand-off and verified context summary (Stage D-1/D-2).

Zero LLM calls. Single canonical representation constructed deterministically from:
  - Optional `QuerySpec` dict emitted by the planner.
  - Compiled immutable `QueryPlan` validated by QA-2.
  - Trusted resolution bindings (for canonical labels without raw UUID leakage).
  - Execution observation / `EvidenceBundle` completeness metadata.

Never exposes secrets, emails, raw UUIDs, or unredacted internal diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Any

from assistant.ir import QueryPlan
from assistant.runtime_types import TrustedResolutionBinding
from assistant.trace_utils import sanitize_text_snippet
from assistant.types import DomainState, OperationType

EXPECTED_ANSWER_SHAPES: tuple[str, ...] = (
    "list",
    "count",
    "yes_no",
    "table",
    "comparison",
    "explanation",
)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_INLINE_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

MAX_VERIFIED_SUMMARY_CHARS = 300


def _strip_uuids(text: str) -> str:
    return _INLINE_UUID_RE.sub("[id]", text)


def _sanitize_filter_value(
    value: Any,
    uuid_to_label: dict[str, str],
) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if _UUID_RE.match(cleaned):
            return uuid_to_label.get(cleaned) or "[bound-entity]"
        return sanitize_text_snippet(_strip_uuids(cleaned), max_chars=80)
    if isinstance(value, (list, tuple)):
        return [_sanitize_filter_value(v, uuid_to_label) for v in list(value)[:10]]
    return sanitize_text_snippet(_strip_uuids(str(value)), max_chars=80)


def _infer_intent_from_plan(compiled_plan: QueryPlan) -> str | None:
    if not compiled_plan.nodes:
        return None
    ops = [n.op_type for n in compiled_plan.nodes]
    if OperationType.COMPARE in ops:
        return "compare"
    if OperationType.EXPLAIN_RESULT in ops:
        return "explain"
    if OperationType.RANK in ops:
        return "rank"
    if OperationType.GROUP in ops:
        return "group_count"
    if OperationType.AGGREGATE in ops:
        return "count"
    if OperationType.GET_DETAILS in ops:
        return "lookup"
    if OperationType.TRAVERSE in ops:
        trav = next(n for n in compiled_plan.nodes if n.op_type == OperationType.TRAVERSE)
        if trav.args.get("relationship") in {"coauthored_with", "coauthored_with_listed"}:
            return "relationship"
    return "list"


def _infer_target_entity_from_plan(compiled_plan: QueryPlan) -> str | None:
    for node in compiled_plan.nodes:
        if node.op_type in {OperationType.SCAN, OperationType.SEARCH, OperationType.RESOLVE_ENTITY}:
            ent = node.args.get("entity")
            if isinstance(ent, str) and ent:
                return ent
    return None


@dataclass(frozen=True)
class PlanExecutionSummary:
    """Compact, redacted, single-source-of-truth intent summary for generator and verifier."""

    domain_state: str = DomainState.IN_DOMAIN_ANSWERABLE.value
    intent: str | None = None
    target_entity: str | None = None
    subject_entities: tuple[str, ...] = ()
    relationship: str | None = None
    relationship_direction: str | None = None
    filters: tuple[dict[str, Any], ...] = ()
    topic_query: str | None = None
    topic_match_basis: str | None = None
    applied_filter_years: tuple[int, ...] = ()
    author_role: str | None = None
    count_unit: str | None = None
    metric_unit: str | None = None
    group_by: tuple[str, ...] = ()
    descending: bool | None = None
    include_ties: bool | None = None
    requested_k: int | None = None
    min_count: int | None = None
    max_count: int | None = None
    include_related_faculty: bool = False
    expected_answer_shape: str | None = None
    compare_mode: str | None = None
    compare_left: str | None = None
    compare_right: str | None = None
    # Populated after execution / evidence bundling:
    result_type: str | None = None
    total_count: int | None = None
    truncated: bool = False
    scan_incomplete: bool = False
    total_count_is_lower_bound: bool = False
    omitted_row_count: int = 0
    partial_lexical: bool = False

    def to_llm_dict(self) -> dict[str, Any]:
        """Return a compact dict containing only applicable non-empty attributes (zero UUIDs)."""
        out: dict[str, Any] = {}
        if self.intent:
            out["intent"] = self.intent
        if self.target_entity:
            out["target_entity"] = self.target_entity
        if self.subject_entities:
            out["subjects"] = list(self.subject_entities)
        if self.relationship:
            rel_txt = self.relationship
            if self.relationship_direction:
                rel_txt = f"{rel_txt} ({self.relationship_direction})"
            out["relationship"] = rel_txt
        if self.topic_query:
            out["topic_query"] = self.topic_query
        if self.topic_match_basis:
            out["topic_match_basis"] = self.topic_match_basis
        if self.filters:
            out["filters"] = [dict(f) for f in self.filters]
        if self.applied_filter_years:
            out["applied_filter_years"] = list(self.applied_filter_years)
        if self.author_role:
            out["author_role"] = self.author_role
        if self.count_unit:
            out["count_unit"] = self.count_unit
        if self.metric_unit:
            out["metric_unit"] = self.metric_unit
        if self.group_by:
            out["group_by"] = list(self.group_by)
        if self.descending is not None:
            out["descending"] = self.descending
        if self.include_ties is not None:
            out["include_ties"] = self.include_ties
        if self.requested_k is not None:
            out["requested_k"] = self.requested_k
        if self.min_count is not None:
            out["min_count"] = self.min_count
        if self.max_count is not None:
            out["max_count"] = self.max_count
        if self.include_related_faculty:
            out["include_related_faculty"] = True
        if self.expected_answer_shape:
            out["expected_answer_shape"] = self.expected_answer_shape
        if self.compare_mode:
            comp: dict[str, Any] = {"mode": self.compare_mode}
            if self.compare_left:
                comp["left"] = self.compare_left
            if self.compare_right:
                comp["right"] = self.compare_right
            out["compare"] = comp
        if self.result_type:
            out["result_type"] = self.result_type
        if self.total_count is not None:
            out["total_count"] = self.total_count
        completeness_notes: list[str] = []
        if self.scan_incomplete:
            completeness_notes.append("scan_incomplete")
        if self.total_count_is_lower_bound:
            completeness_notes.append("total_count_is_lower_bound")
        if self.truncated:
            completeness_notes.append("truncated")
        if self.omitted_row_count > 0:
            completeness_notes.append(f"omitted_rows={self.omitted_row_count}")
        if self.partial_lexical:
            completeness_notes.append("partial_lexical")
        if completeness_notes:
            out["completeness"] = completeness_notes
        return out


def build_plan_summary_from_plan(
    compiled_plan: QueryPlan,
    *,
    raw_spec: dict[str, Any] | None = None,
    trusted_bindings: tuple[TrustedResolutionBinding, ...] = (),
) -> PlanExecutionSummary:
    """Build canonical `PlanExecutionSummary` directly from compiled `QueryPlan` (+ optional `QuerySpec`)."""
    spec = raw_spec if isinstance(raw_spec, dict) else {}
    uuid_to_label: dict[str, str] = {
        b.resolved_id: sanitize_text_snippet(_strip_uuids(b.canonical_label), max_chars=120)
        for b in trusted_bindings
        if b.resolved_id and b.canonical_label
    }

    # Prefer canonical subject labels from trusted_bindings (never raw UUIDs).
    subjects: list[str] = []
    if trusted_bindings:
        for b in trusted_bindings:
            lbl = sanitize_text_snippet(_strip_uuids(b.canonical_label), max_chars=120)
            if lbl:
                entry = f"{b.entity_name}: {lbl}"
                if entry not in subjects:
                    subjects.append(entry)
    elif isinstance(spec.get("subject_entities"), list):
        for s in spec["subject_entities"][:4]:
            if not isinstance(s, dict):
                continue
            ent = s.get("entity")
            q = s.get("query")
            if isinstance(ent, str) and isinstance(q, str) and q.strip() and not _UUID_RE.match(q.strip()):
                entry = f"{ent}: {sanitize_text_snippet(_strip_uuids(q.strip()), max_chars=80)}"
                if entry not in subjects:
                    subjects.append(entry)

    # Extract compiled filters, relationship, aggregation, group, rank, limit, compare
    # directly from the VALIDATED QueryPlan so summary cannot contradict what executes.
    filters: list[dict[str, Any]] = []
    topic_query: str | None = None
    topic_match_basis: str | None = None
    relationship: str | None = None
    relationship_direction: str | None = None
    author_role: str | None = None
    count_unit: str | None = None
    metric_unit: str | None = None
    group_by: list[str] = []
    descending: bool | None = None
    include_ties: bool | None = None
    requested_k: int | None = None
    min_count: int | None = None
    max_count: int | None = None
    compare_mode: str | None = None

    for node in compiled_plan.nodes:
        args = node.args
        op = node.op_type
        if op == OperationType.SEARCH and topic_query is None:
            q = args.get("query")
            if isinstance(q, str) and q.strip():
                topic_query = sanitize_text_snippet(_strip_uuids(q.strip()), max_chars=120)
            basis = args.get("topic_match_basis")
            if isinstance(basis, str) and basis.strip():
                topic_match_basis = basis.strip()
        elif op == OperationType.FILTER:
            field_name = args.get("field")
            pred_op = args.get("predicate_op")
            if not isinstance(field_name, str) or not isinstance(pred_op, str):
                continue
            if field_name == "id" and pred_op == "eq":
                # Subject binding filter — already represented in `subjects` without leaking UUID.
                raw_v = args.get("value")
                if isinstance(raw_v, str) and _UUID_RE.match(raw_v.strip()):
                    continue
            if args.get("relative_direction") == "current_calendar_year":
                filters.append({
                    "field": field_name,
                    "op": pred_op,
                    "relative": "current_calendar_year",
                })
            elif args.get("relative_amount") is not None:
                filters.append({
                    "field": field_name,
                    "op": pred_op,
                    "relative": f"{args.get('relative_direction')} {args.get('relative_amount')} {args.get('relative_unit')}",
                })
            else:
                entry: dict[str, Any] = {"field": field_name, "op": pred_op}
                if pred_op not in {"is_null", "is_not_null", "is_blank", "is_not_blank"}:
                    entry["value"] = _sanitize_filter_value(args.get("value"), uuid_to_label)
                filters.append(entry)
        elif op == OperationType.TRAVERSE:
            if isinstance(args.get("relationship"), str):
                relationship = args["relationship"]
            if isinstance(args.get("direction"), str):
                relationship_direction = args["direction"]
            if isinstance(args.get("author_role"), str):
                author_role = args["author_role"]
            if isinstance(args.get("min_count"), int) and not isinstance(args.get("min_count"), bool):
                min_count = args["min_count"]
            if isinstance(args.get("max_count"), int) and not isinstance(args.get("max_count"), bool):
                max_count = args["max_count"]
        elif op == OperationType.JOIN and relationship is None:
            if isinstance(args.get("relationship"), str):
                relationship = args["relationship"]
            if isinstance(args.get("direction"), str):
                relationship_direction = args["direction"]
        elif op == OperationType.GROUP:
            for g in args.get("group_by") or ():
                if isinstance(g, str) and g.strip() and g.strip() not in group_by:
                    group_by.append(g.strip())
        elif op == OperationType.AGGREGATE:
            if isinstance(args.get("count_unit"), str):
                count_unit = args["count_unit"]
            if isinstance(args.get("metric_unit"), str):
                metric_unit = args["metric_unit"]
        elif op == OperationType.RANK:
            if isinstance(args.get("requested_k"), int) and not isinstance(args.get("requested_k"), bool):
                requested_k = args["requested_k"]
            if isinstance(args.get("descending"), bool):
                descending = args["descending"]
            if isinstance(args.get("include_ties"), bool):
                include_ties = args["include_ties"]
        elif op == OperationType.LIMIT and requested_k is None:
            if isinstance(args.get("limit"), int) and not isinstance(args.get("limit"), bool):
                requested_k = args["limit"]
        elif op == OperationType.COMPARE:
            if isinstance(args.get("comparison_mode"), str):
                compare_mode = args["comparison_mode"]

    compare_left: str | None = None
    compare_right: str | None = None
    if compare_mode:
        cmp_obj = spec.get("compare")
        if isinstance(cmp_obj, dict):
            left_obj = cmp_obj.get("left")
            right_obj = cmp_obj.get("right")
            if isinstance(left_obj, dict) and left_obj.get("field") is not None:
                lv = _sanitize_filter_value(left_obj.get("value"), uuid_to_label)
                compare_left = f"{left_obj['field']}={lv}"
            if isinstance(right_obj, dict) and right_obj.get("field") is not None:
                rv = _sanitize_filter_value(right_obj.get("value"), uuid_to_label)
                compare_right = f"{right_obj['field']}={rv}"
        if not compare_left and len(subjects) == 2:
            compare_left, compare_right = subjects[0], subjects[1]

    raw_shape = spec.get("expected_answer_shape")
    expected_shape = raw_shape if isinstance(raw_shape, str) and raw_shape in EXPECTED_ANSWER_SHAPES else None

    raw_intent = spec.get("intent")
    intent = raw_intent if isinstance(raw_intent, str) and raw_intent.strip() else _infer_intent_from_plan(compiled_plan)
    raw_target = spec.get("target_entity")
    target_entity = raw_target if isinstance(raw_target, str) and raw_target.strip() else _infer_target_entity_from_plan(compiled_plan)

    return PlanExecutionSummary(
        domain_state=compiled_plan.domain_state.value,
        intent=intent,
        target_entity=target_entity,
        subject_entities=tuple(subjects[:4]),
        relationship=relationship,
        relationship_direction=relationship_direction,
        filters=tuple(filters[:6]),
        topic_query=topic_query,
        topic_match_basis=topic_match_basis,
        author_role=author_role,
        count_unit=count_unit,
        metric_unit=metric_unit,
        group_by=tuple(group_by[:3]),
        descending=descending,
        include_ties=include_ties,
        requested_k=requested_k,
        min_count=min_count,
        max_count=max_count,
        include_related_faculty=bool(spec.get("include_related_faculty")),
        expected_answer_shape=expected_shape,
        compare_mode=compare_mode,
        compare_left=compare_left,
        compare_right=compare_right,
    )


def enrich_plan_summary_with_execution(
    summary: PlanExecutionSummary | None,
    *,
    ask_body: dict[str, Any],
    bundle: Any,
) -> PlanExecutionSummary | None:
    """Attach authoritative execution provenance and completeness flags to `PlanExecutionSummary`."""
    if summary is None:
        return None
    flags = getattr(bundle, "flags", None) or {}
    applied_years = tuple(getattr(bundle, "applied_filter_years", ()) or ())
    rt = ask_body.get("result_type") or getattr(bundle, "result_type", None)
    total_cnt = getattr(bundle, "total_count", None)
    return replace(
        summary,
        applied_filter_years=applied_years,
        result_type=str(rt) if rt else None,
        total_count=total_cnt if isinstance(total_cnt, int) and not isinstance(total_cnt, bool) else None,
        truncated=bool(getattr(bundle, "evidence_truncated", False)),
        scan_incomplete=bool(flags.get("scan_incomplete")),
        total_count_is_lower_bound=bool(flags.get("total_count_is_lower_bound")),
        omitted_row_count=int(getattr(bundle, "omitted_row_count", 0) or 0),
        partial_lexical=bool(flags.get("partial_lexical")),
    )


def _short_item_label(item: dict[str, Any]) -> str | None:
    for key in (
        "FacultyProfile.full_name",
        "full_name",
        "Publication.title",
        "title",
        "Department.name",
        "name",
        "label",
    ):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return sanitize_text_snippet(_strip_uuids(val.strip()), max_chars=70)
    yr = item.get("Publication.publication_year") or item.get("publication_year")
    if isinstance(yr, int) and not isinstance(yr, bool):
        return f"year {yr}"
    return None


def build_verified_context_summary(
    *,
    ask_body: dict[str, Any],
    bundle: Any,
    plan_summary: PlanExecutionSummary | None = None,
) -> str:
    """Build a compact, strictly evidence-grounded factual summary for next-turn context (D-2).

    Never copies raw unverified LLM answer text, secrets, emails, or UUIDs, and preserves
    lower-bound / incomplete / truncated disclosures.
    """
    status = str(ask_body.get("status") or "")
    if status == "restricted":
        return "Restricted request (no data accessed)."
    if status == "unsupported":
        return "Unsupported or out-of-domain request."
    if status == "clarification_required":
        return "Clarification requested (ambiguous or uncertain entity)."
    if status == "empty":
        if ask_body.get("error_code") == "not_found":
            return "No publicly visible record matched the identifier or name."
        if plan_summary and plan_summary.topic_query:
            return f"No publicly visible records matched topic '{plan_summary.topic_query}'."
        return "No publicly visible records matched the query."
    if status in {"failed", "service_unavailable"}:
        return "Previous request did not complete."
    if not getattr(bundle, "has_factual_data", False):
        return "No factual records returned."

    rt = getattr(bundle, "result_type", None) or ask_body.get("result_type")
    flags = getattr(bundle, "flags", None) or {}
    is_lb = bool(flags.get("total_count_is_lower_bound"))
    is_trunc = bool(getattr(bundle, "evidence_truncated", False)) or bool(flags.get("scan_incomplete"))
    qual = " (incomplete/truncated)" if is_trunc else ""

    if rt in {"AggregateResult", "ScalarResult"}:
        if getattr(bundle, "has_null_numeric_value", False):
            base = "Scalar result: N/A (not computable)."
        else:
            val = getattr(bundle, "scalar_display", None)
            prefix = "at least " if is_lb else ""
            unit = getattr(bundle, "count_unit", None) or getattr(bundle, "metric_unit", None)
            unit_lbl = unit.lower().replace("_", " ") if isinstance(unit, str) else "value"
            base = f"Result: {prefix}{val} ({unit_lbl}){qual}."
    elif rt == "ComparisonResult" and isinstance(getattr(bundle, "comparison", None), dict):
        comp = bundle.comparison
        base = f"Comparison ({comp.get('mode')}): left={comp.get('left')}, right={comp.get('right')}{qual}."
    else:
        total = getattr(bundle, "total_count", None)
        items = list(getattr(bundle, "items", ()) or ())
        count_txt = (
            f"at least {total}"
            if isinstance(total, int) and is_lb
            else str(total)
            if isinstance(total, int)
            else str(len(items))
        )
        labels: list[str] = []
        for it in items[:3]:
            if isinstance(it, dict):
                lbl = _short_item_label(it)
                if lbl and lbl not in labels:
                    labels.append(lbl)
        sample = f": {'; '.join(labels)}" if labels else ""
        base = f"Found {count_txt} factual record(s){sample}{qual}."

    return sanitize_text_snippet(_strip_uuids(base), max_chars=MAX_VERIFIED_SUMMARY_CHARS)


__all__ = [
    "EXPECTED_ANSWER_SHAPES",
    "MAX_VERIFIED_SUMMARY_CHARS",
    "PlanExecutionSummary",
    "build_plan_summary_from_plan",
    "build_verified_context_summary",
    "enrich_plan_summary_with_execution",
]
