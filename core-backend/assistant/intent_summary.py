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
ENTITY_LOGIC_MODES: tuple[str, ...] = ("all", "any", "exclude")
SUBJECT_ROLES: tuple[str, ...] = ("required", "excluded", "context")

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
    entity_logic: str | None = None
    required_entities: tuple[str, ...] = ()
    excluded_entities: tuple[str, ...] = ()
    compare_mode: str | None = None
    compare_left: str | None = None
    compare_right: str | None = None
    # Populated after execution / evidence bundling:
    result_type: str | None = None
    result_entity_name: str | None = None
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
        if self.entity_logic:
            out["entity_logic"] = self.entity_logic
        if self.required_entities:
            out["required_entities"] = list(self.required_entities)
        if self.excluded_entities:
            out["excluded_entities"] = list(self.excluded_entities)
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

    # Extract required / excluded canonical labels (never raw UUIDs).
    req_labels: list[str] = []
    exc_labels: list[str] = []
    raw_subjs = spec.get("subject_entities") if isinstance(spec.get("subject_entities"), list) else []
    if trusted_bindings and raw_subjs:
        # Preserve role alignment cleanly when bindings match subject entries.
        for idx, s in enumerate(raw_subjs[:4]):
            if not isinstance(s, dict):
                continue
            role = s.get("role") if s.get("role") in SUBJECT_ROLES else "required"
            b = trusted_bindings[idx] if idx < len(trusted_bindings) and trusted_bindings[idx].entity_name == s.get("entity") else None
            lbl_raw = b.canonical_label if b is not None else str(s.get("query") or "")
            if not lbl_raw or _UUID_RE.match(lbl_raw.strip()):
                continue
            lbl = sanitize_text_snippet(_strip_uuids(lbl_raw.strip()), max_chars=100)
            if role == "excluded":
                if lbl not in exc_labels:
                    exc_labels.append(lbl)
            elif role == "required":
                if lbl not in req_labels:
                    req_labels.append(lbl)
    elif raw_subjs:
        for s in raw_subjs[:4]:
            if not isinstance(s, dict):
                continue
            role = s.get("role") if s.get("role") in SUBJECT_ROLES else "required"
            q = str(s.get("query") or "").strip()
            if not q or _UUID_RE.match(q):
                continue
            lbl = sanitize_text_snippet(_strip_uuids(q), max_chars=100)
            if role == "excluded":
                if lbl not in exc_labels:
                    exc_labels.append(lbl)
            elif role == "required":
                if lbl not in req_labels:
                    req_labels.append(lbl)

    raw_logic = spec.get("entity_logic")
    entity_logic = raw_logic if isinstance(raw_logic, str) and raw_logic in ENTITY_LOGIC_MODES else None
    if entity_logic is None and exc_labels:
        entity_logic = "exclude"
    elif entity_logic is None and len([s for s in raw_subjs if isinstance(s, dict) and s.get("entity") == "FacultyProfile"]) >= 2 and (spec.get("target_entity") == "Publication"):
        entity_logic = "all"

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
        entity_logic=entity_logic,
        required_entities=tuple(req_labels[:4]),
        excluded_entities=tuple(exc_labels[:4]),
        compare_mode=compare_mode,
        compare_left=compare_left,
        compare_right=compare_right,
    )


def check_plan_semantic_integrity(
    *,
    raw_spec: dict[str, Any] | None,
    compiled_plan: QueryPlan,
    trusted_bindings: tuple[TrustedResolutionBinding, ...] = (),
) -> list[str]:
    """Verify compiled `QueryPlan` faithfully satisfies `QuerySpec` semantics (D-5.1 Section 5).

    Detects silent result-type swaps, missing multi-entity conditions, AND/OR/EXCLUDE
    inversions, omitted relationships, count-vs-list mismatches, and identical compare operands.
    """
    if not isinstance(raw_spec, dict) or not compiled_plan.nodes:
        return []
    if compiled_plan.domain_state != DomainState.IN_DOMAIN_ANSWERABLE:
        return []
    ops = [n.op_type for n in compiled_plan.nodes]
    # Standalone resolve_entity pass is checked after resolution completes.
    if len(compiled_plan.nodes) == 1 and ops[0] == OperationType.RESOLVE_ENTITY:
        return []
    # Adaptive suggestion pass is exempt from factual target checks.
    out_node = compiled_plan.node_map().get(compiled_plan.output_node_id or "")
    if out_node is not None and out_node.output_type.value == "SuggestionSet":
        return []

    errors: list[str] = []
    intent = raw_spec.get("intent")
    target_ent = raw_spec.get("target_entity")
    rel_name = raw_spec.get("relationship")
    entity_logic = raw_spec.get("entity_logic")
    raw_subjs = [s for s in (raw_spec.get("subject_entities") or []) if isinstance(s, dict)]

    # 1. Count intent must compile to AggregateResult.
    if intent == "count" and OperationType.AGGREGATE not in ops:
        errors.append("Semantic mismatch: intent='count' must produce an aggregate count, not a list or traversal.")

    # 2. Rank / group_count must include RANK / GROUP.
    if intent == "rank" and OperationType.RANK not in ops:
        errors.append("Semantic mismatch: intent='rank' is missing a RANK operation.")
    if intent == "group_count" and OperationType.GROUP not in ops:
        errors.append("Semantic mismatch: intent='group_count' is missing a GROUP operation.")

    # 3. Output entity type must match target_entity for factual Publication/FacultyProfile requests.
    if intent in {"list", "lookup"} and target_ent == "Publication" and out_node is not None:
        if out_node.op_type == OperationType.TRAVERSE:
            t_rel = out_node.args.get("relationship")
            t_dir = out_node.args.get("direction")
            if t_rel in {"coauthored_with", "coauthored_with_listed"}:
                errors.append("Semantic mismatch: target_entity='Publication' cannot return co-author faculty/author rows.")
            elif t_rel == "approved_faculty" and t_dir == "forward":
                errors.append("Semantic mismatch: target_entity='Publication' cannot return forward FacultyProfile rows.")
        elif out_node.op_type == OperationType.SCAN and out_node.args.get("entity") != "Publication":
            errors.append(f"Semantic mismatch: target_entity='Publication' returned '{out_node.args.get('entity')}'.")

    # 4. Multi-faculty logical semantics (all / any / exclude) must match JOIN modes and include every bound ID.
    fac_subjs = [
        s for s in raw_subjs
        if s.get("entity") == "FacultyProfile" and (s.get("role") or "required") in {"required", "excluded"}
    ]
    if target_ent == "Publication" and intent in {"list", "count"} and (len(fac_subjs) >= 2 or any((s.get("role") == "excluded") for s in fac_subjs)):
        join_nodes = [n for n in compiled_plan.nodes if n.op_type == OperationType.JOIN]
        semi_joins = [n for n in join_nodes if (n.args.get("join_mode") or "inner") == "semi"]
        anti_joins = [n for n in join_nodes if (n.args.get("join_mode") or "inner") == "anti"]
        req_count = sum(1 for s in fac_subjs if (s.get("role") or "required") == "required")
        exc_count = sum(1 for s in fac_subjs if s.get("role") == "excluded")
        effective_logic = entity_logic or ("exclude" if exc_count > 0 else "all")

        if effective_logic == "all" and len(semi_joins) < req_count:
            errors.append(
                f"Semantic mismatch: entity_logic='all' for {req_count} required faculty requires {req_count} semi-joins, got {len(semi_joins)}."
            )
        elif effective_logic == "any":
            has_in_filter = any(
                n.op_type == OperationType.FILTER
                and n.args.get("field") == "id"
                and n.args.get("predicate_op") == "in"
                for n in compiled_plan.nodes
            )
            if not (semi_joins and has_in_filter):
                errors.append("Semantic mismatch: entity_logic='any' requires a union (id IN [...]) semi-join.")
        elif effective_logic == "exclude" and not anti_joins:
            errors.append("Semantic mismatch: entity_logic='exclude' is missing an anti-join exclusion.")

    # 5. Explicitly requested relationship must appear in compiled plan (unless compare/multi-year handles it).
    if isinstance(rel_name, str) and rel_name and rel_name in {"coauthored_with", "coauthored_with_listed"}:
        used_rels = {
            n.args.get("relationship")
            for n in compiled_plan.nodes
            if n.op_type in {OperationType.TRAVERSE, OperationType.JOIN}
        }
        if rel_name not in used_rels:
            errors.append(f"Semantic mismatch: requested relationship '{rel_name}' was omitted from the compiled plan.")

    # 6. Compare operands must not constrain the exact same field to the exact same value.
    if intent == "compare":
        cmp_obj = raw_spec.get("compare")
        if isinstance(cmp_obj, dict):
            left_o, right_o = cmp_obj.get("left"), cmp_obj.get("right")
            if (
                isinstance(left_o, dict)
                and isinstance(right_o, dict)
                and left_o.get("field")
                and left_o.get("field") == right_o.get("field")
                and left_o.get("value") is not None
                and str(left_o.get("value")).strip().lower() == str(right_o.get("value")).strip().lower()
            ):
                errors.append("Semantic mismatch: compare.left and compare.right constrain the same field to the same value.")

    return errors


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
    ent_name = getattr(bundle, "entity_name", None)
    total_cnt = getattr(bundle, "total_count", None)
    return replace(
        summary,
        applied_filter_years=applied_years,
        result_type=str(rt) if rt else None,
        result_entity_name=str(ent_name) if ent_name else None,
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
    "ENTITY_LOGIC_MODES",
    "EXPECTED_ANSWER_SHAPES",
    "MAX_VERIFIED_SUMMARY_CHARS",
    "PlanExecutionSummary",
    "SUBJECT_ROLES",
    "build_plan_summary_from_plan",
    "build_verified_context_summary",
    "check_plan_semantic_integrity",
    "enrich_plan_summary_with_execution",
]
