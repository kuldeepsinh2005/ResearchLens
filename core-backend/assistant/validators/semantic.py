"""Semantic validator for Query IR composition, fail-closed context, aggregate/compute compatibility, and all 19 ops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assistant.config import MAX_OUTPUT_PUBLICATIONS, MAX_TRAVERSAL_DEPTH
from assistant.expressions import (
    FieldDataType,
    PredicateOperator,
    RelativeDateUnit,
    RelativeDateWindow,
    validate_predicate_operand,
)
from assistant.ir import OPERATION_SPECS
from assistant.registries import DENIED_ENTITIES, get_entity, get_field, get_relationship, is_denied_field
from assistant.types import (
    AggregateFunction,
    AssociationScope,
    AuthorRole,
    CallerScope,
    CountUnit,
    DerivedOperator,
    MatchQuality,
    MetricUnit,
    OperationType,
    ResultType,
    SearchMode,
    SetOperator,
    TopicMatchBasis,
)

_COUNT_UNITS = frozenset(u.value for u in CountUnit)
_METRIC_UNITS = frozenset(u.value for u in MetricUnit)
_ASSOC_SCOPES = frozenset(s.value for s in AssociationScope)
_AUTHOR_ROLES = frozenset(r.value for r in AuthorRole)
_TOPIC_BASES = frozenset(b.value for b in TopicMatchBasis)
_MATCH_QUALITIES = frozenset(m.value for m in MatchQuality)
_SEARCH_MODES = frozenset(m.value for m in SearchMode)
_AGG_FNS = frozenset(f.value for f in AggregateFunction)
_DERIVED_OPS = frozenset(d.value for d in DerivedOperator)
_SET_OPS = frozenset(s.value for s in SetOperator)
_PRED_OPS = frozenset(p.value for p in PredicateOperator)

_JOIN_MODES = frozenset({"inner", "left", "semi", "anti"})
_COMPARISON_MODES = frozenset({"difference", "ratio", "percentage_change", "side_by_side"})
_EXPLAIN_TARGETS = frozenset({"provenance", "filters", "visibility", "completeness", "interpretation"})
_FRACTIONAL_METRIC_UNITS = frozenset({"PERCENTAGE", "RATIO", "DURATION_YEARS", "SCALAR_VALUE"})
_MODERATION_FIELDS = frozenset({"PublicationAuthor.approval_status", "PublicationAuthor.is_removed"})
_NUMERIC_TYPES = frozenset({FieldDataType.INTEGER, FieldDataType.FLOAT})
_ORDERED_TYPES = frozenset({FieldDataType.INTEGER, FieldDataType.FLOAT, FieldDataType.DATE})
_COUNT_AGG_FNS = frozenset({"count", "count_distinct"})
_REL_DATE_INCOMPATIBLE_OPS = frozenset({
    "between",
    "is_null",
    "is_not_null",
    "is_blank",
    "is_not_blank",
    "contains",
    "starts_with",
    "in",
    "not_in",
})
_NUMERIC_AGG_FNS = frozenset({"sum", "average"})
_ORDERED_AGG_FNS = frozenset({"minimum", "maximum"})
_BINARY_DERIVED_OPS = frozenset({"addition", "subtraction", "multiplication", "division", "ratio", "percentage_change"})
_SAME_UNIT_DERIVED_OPS = frozenset({"addition", "subtraction", "percentage_change"})
_SCHEMA_PRESERVING_OPS = frozenset({OperationType.FILTER, OperationType.SORT, OperationType.LIMIT})
_PASS_THROUGH_PROVENANCE_OPS = frozenset({
    OperationType.RANK,
    OperationType.SORT,
    OperationType.LIMIT,
    OperationType.HAVING,
})
# QA2-FINAL-01: Explicit field -> allowed metric_unit map (no loophole allowing DURATION_YEARS on arbitrary fields).
_FIELD_ALLOWED_METRIC_UNITS: dict[str, frozenset[str]] = {
    "Publication.publication_year": frozenset({"SCALAR_VALUE"}),
    "Publication.publication_date": frozenset({"SCALAR_VALUE"}),
    "PublicationAuthor.author_position": frozenset({"SCALAR_VALUE"}),
}
_DISALLOWED_UNDECLARED_METRIC_UNITS = frozenset({"PERCENTAGE", "RATIO", "DURATION_YEARS"})
# QA2-FINAL-02: Explicit association-scope requirement policy per CountUnit.
_SCOPE_REQUIRED_COUNT_UNITS = frozenset({
    "FACULTY_ASSOCIATIONS",
    "COLLABORATION_PAIRS",
    "SHARED_PUBLICATIONS",
})
_SCOPE_OPTIONAL_COUNT_UNITS = frozenset({
    "UNIQUE_PUBLICATIONS",
    "LISTED_AUTHOR_SLOTS",
    "DISTINCT_AUTHORS",
    "FACULTY_MEMBERS",
    "EXTERNAL_AUTHORS",
})
_DIMENSIONLESS_METRIC_UNITS = frozenset({"SCALAR_VALUE", "RATIO", "PERCENTAGE"})


def _validate_single_scope(
    meta: _UnitMetadata,
    *,
    node_id: str,
    op_label: str,
    side_name: str,
) -> list[str]:
    """QA2-FINAL-07: Validate mandatory association scope for a single count operand."""
    cu = meta.count_unit
    if cu is None:
        return []
    if cu not in (_SCOPE_REQUIRED_COUNT_UNITS | _SCOPE_OPTIONAL_COUNT_UNITS):
        return [f"Node '{node_id}' ({op_label}): unknown scope policy for count_unit '{cu}' on {side_name} input."]
    if cu in _SCOPE_REQUIRED_COUNT_UNITS and not meta.association_scope:
        return [
            f"Node '{node_id}' ({op_label}): count_unit '{cu}' on {side_name} input requires explicit 'association_scope'."
        ]
    return []


def _validate_scope_pair(
    left: _UnitMetadata,
    right: _UnitMetadata,
    *,
    node_id: str,
    op_label: str,
) -> list[str]:
    """QA2-FINAL-02: Enforce association-scope compatibility per CountUnit policy."""
    errs: list[str] = []
    errs.extend(_validate_single_scope(left, node_id=node_id, op_label=op_label, side_name="left"))
    errs.extend(_validate_single_scope(right, node_id=node_id, op_label=op_label, side_name="right"))
    if (
        (left.association_scope is not None or right.association_scope is not None)
        and left.association_scope != right.association_scope
    ):
        errs.append(
            f"Node '{node_id}' ({op_label}): incompatible or missing association_scope "
            f"'{left.association_scope}' vs '{right.association_scope}'."
        )
    return errs


@dataclass(frozen=True)
class _UnitMetadata:
    """Resolved per-component unit/scope provenance across pass-through ops."""

    count_unit: str | None = None
    metric_unit: str | None = None
    association_scope: str | None = None
    conflicts: tuple[str, ...] = ()

    @property
    def has_unit(self) -> bool:
        return self.count_unit is not None or self.metric_unit is not None


def _infer_projected_schema(
    nid: str,
    nodes_by_id: dict[str, dict[str, Any]],
    memo: dict[str, tuple[str, ...] | str | None],
) -> tuple[str, ...] | str | None:
    """Correction B: Propagate projected schema through schema-preserving ops; None if unknown."""
    if nid in memo:
        return memo[nid]
    node = nodes_by_id[nid]
    op = OperationType(node["op"])
    args = node.get("args") or {}
    inputs = node.get("inputs") or []

    if op == OperationType.PROJECT:
        flds = args.get("fields")
        res: tuple[str, ...] | str | None = tuple(flds) if isinstance(flds, list) and flds else None
    elif op == OperationType.DISTINCT:
        flds = args.get("fields")
        up_schema = _infer_projected_schema(inputs[0], nodes_by_id, memo) if inputs and inputs[0] in nodes_by_id else None
        if up_schema is None:
            res = None
        elif isinstance(flds, list) and flds:
            # QA2-13: Fail closed if explicit DISTINCT field was projected away upstream.
            if isinstance(up_schema, tuple) and any(f not in up_schema for f in flds):
                res = None
            else:
                res = tuple(flds)
        else:
            res = up_schema
    elif op in {OperationType.SCAN, OperationType.SEARCH}:
        ent = args.get("entity")
        res = f"ENTITY:{ent}" if isinstance(ent, str) and ent else None
    elif op in _SCHEMA_PRESERVING_OPS:
        res = _infer_projected_schema(inputs[0], nodes_by_id, memo) if inputs and inputs[0] in nodes_by_id else None
    elif op == OperationType.JOIN and len(inputs) == 2:
        ls = _infer_projected_schema(inputs[0], nodes_by_id, memo)
        rs = _infer_projected_schema(inputs[1], nodes_by_id, memo)
        if ls is not None and rs is not None and isinstance(ls, str) and isinstance(rs, str):
            ents = set()
            for s in (ls, rs):
                if s.startswith("ENTITY:"):
                    ents.add(s[7:])
                elif s.startswith("ENTITIES:"):
                    ents.update(s[9:].split(","))
            res = f"ENTITIES:{','.join(sorted(ents))}" if ents else None
        else:
            res = None
    elif op == OperationType.GROUP:
        gbs = args.get("group_by")
        res = (
            tuple(gbs)
            if isinstance(gbs, list) and gbs and all(isinstance(g, str) and g for g in gbs)
            else None
        )
    elif op == OperationType.SET_OPERATION and len(inputs) == 2:
        ls = _infer_projected_schema(inputs[0], nodes_by_id, memo)
        rs = _infer_projected_schema(inputs[1], nodes_by_id, memo)
        res = ls if (ls is not None and ls == rs) else None
    else:
        res = None  # Transforming ops (traverse, aggregate, rank, compare, compute) -> unknown

    memo[nid] = res
    return res


def _infer_entity_context(
    nid: str,
    nodes_by_id: dict[str, dict[str, Any]],
    memo: dict[str, frozenset[str]],
) -> frozenset[str]:
    """Infer entity context set (preserves composite entities after JOIN; empty if unresolved)."""
    if nid in memo:
        return memo[nid]

    node = nodes_by_id[nid]
    op = OperationType(node["op"])
    args = node.get("args") or {}
    inputs = node.get("inputs") or []

    if op in {OperationType.SCAN, OperationType.RESOLVE_ENTITY, OperationType.SEARCH}:
        ent = args.get("entity")
        ctx = frozenset({ent}) if isinstance(ent, str) and get_entity(ent) else frozenset()
        memo[nid] = ctx
        return ctx

    if op == OperationType.TRAVERSE:
        rel_name = args.get("relationship")
        rel = get_relationship(rel_name) if isinstance(rel_name, str) else None
        if not rel:
            memo[nid] = frozenset()
            return memo[nid]
        direction = args.get("direction") or rel.direction
        ctx = frozenset({rel.source_entity}) if direction == "reverse" else frozenset({rel.target_entity})
        memo[nid] = ctx
        return ctx

    combined: set[str] = set()
    for dep in inputs:
        if dep in nodes_by_id:
            combined.update(_infer_entity_context(dep, nodes_by_id, memo))
    ctx = frozenset(combined)
    memo[nid] = ctx
    return ctx


def _upstream_produced_metrics(
    dep_node: dict[str, Any],
    nodes_by_id: dict[str, dict[str, Any]],
    memo: dict[str, frozenset[str]],
) -> dict[str, FieldDataType]:
    """Correction 3: Derive exact `{alias: FieldDataType}` ONLY when source & function are valid (no invented defaults)."""
    dep_op = OperationType(dep_node["op"])
    dep_args = dep_node.get("args") or {}
    dep_ctx = _infer_entity_context(dep_node["id"], nodes_by_id, memo)
    produced: dict[str, FieldDataType] = {}

    if dep_op == OperationType.GROUP:
        produced["count"] = FieldDataType.INTEGER
        return produced

    if dep_op == OperationType.AGGREGATE:
        afn = dep_args.get("aggregate_fn")
        mu = dep_args.get("metric_unit")
        cu = dep_args.get("count_unit")
        fref = dep_args.get("field")
        src_type: FieldDataType | None = None
        if isinstance(fref, str):
            fspec, ftype, err = _resolve_field_in_context(fref, dep_ctx)
            if err or not fspec or not ftype:
                return {}  # Unresolved/ambiguous source field -> produce NO invented alias!
            src_type = ftype

        if afn in _COUNT_AGG_FNS:
            if afn == "count_distinct" and src_type is None:
                return {}
            produced[afn] = FieldDataType.INTEGER
            produced["count"] = FieldDataType.INTEGER
            produced["value"] = FieldDataType.INTEGER
        elif afn == "average":
            if src_type not in _NUMERIC_TYPES:
                return {}
            produced["average"] = FieldDataType.FLOAT
            produced["value"] = FieldDataType.FLOAT
        elif afn == "sum":
            if src_type not in _NUMERIC_TYPES:
                return {}
            produced["sum"] = src_type
            produced["value"] = src_type
        elif afn in _ORDERED_AGG_FNS:
            if src_type not in _ORDERED_TYPES:
                return {}
            produced[afn] = src_type
            produced["value"] = src_type
        elif afn is not None:
            return {}
        elif mu in _FRACTIONAL_METRIC_UNITS:
            produced["value"] = FieldDataType.FLOAT
            produced[mu.lower()] = FieldDataType.FLOAT
        elif cu in _COUNT_UNITS:
            produced["count"] = FieldDataType.INTEGER
            produced["value"] = FieldDataType.INTEGER
        return produced

    if dep_op == OperationType.RANK:
        # QA2-12: Derive rank 'value' output type strictly from actual ranking_basis (no hardcoded FLOAT).
        produced["rank"] = FieldDataType.INTEGER
        rb = dep_args.get("ranking_basis")
        dep_inputs = dep_node.get("inputs") or []
        if isinstance(rb, str) and rb.strip():
            up_metrics = (
                _upstream_produced_metrics(nodes_by_id[dep_inputs[0]], nodes_by_id, memo)
                if dep_inputs and dep_inputs[0] in nodes_by_id
                else {}
            )
            if rb in up_metrics:
                produced["value"] = up_metrics[rb]
            else:
                fspec, ftype, err = _resolve_field_in_context(rb, dep_ctx)
                if not err and fspec and ftype:
                    produced["value"] = ftype
        return produced

    if dep_op in {OperationType.HAVING, OperationType.SORT, OperationType.LIMIT}:
        dep_inputs = dep_node.get("inputs") or []
        if dep_inputs and dep_inputs[0] in nodes_by_id:
            return _upstream_produced_metrics(nodes_by_id[dep_inputs[0]], nodes_by_id, memo)
        return {}

    if dep_op == OperationType.COMPUTE:
        produced["value"] = FieldDataType.FLOAT
        return produced

    return produced


def _resolve_field_in_context(
    field_ref: str,
    entity_ctx: frozenset[str],
) -> tuple[Any | None, FieldDataType | None, str | None]:
    """Correction 1: Reject qualified AND unqualified fields when entity context is empty or mismatched."""
    if "." in field_ref:
        ent, fname = field_ref.split(".", 1)
        if ent in DENIED_ENTITIES:
            return None, None, f"denied entity '{ent}'"
        if not get_entity(ent):
            return None, None, f"unknown entity in field '{field_ref}'"
        if is_denied_field(ent, fname):
            return None, None, f"restricted field '{ent}.{fname}' is denied"
        if not entity_ctx or ent not in entity_ctx:
            return None, None, (
                f"field '{ent}.{fname}' is outside input entity context {sorted(entity_ctx)} (fail-closed)"
            )
        fspec = get_field(ent, fname)
        if not fspec:
            return None, None, f"unregistered field '{field_ref}'"
        return fspec, fspec.data_type, None

    if not entity_ctx:
        return None, None, f"cannot resolve unqualified field '{field_ref}' without entity context"

    denied_hits = [ent for ent in sorted(entity_ctx) if is_denied_field(ent, field_ref)]
    if denied_hits:
        return None, None, f"restricted field '{denied_hits[0]}.{field_ref}' is denied"

    matches = []
    for ent in sorted(entity_ctx):
        fspec = get_field(ent, field_ref)
        if fspec:
            matches.append(fspec)

    if len(matches) == 0:
        return None, None, f"unregistered field or unproduced alias '{field_ref}' for context {sorted(entity_ctx)}"
    if len(matches) > 1:
        ents = [m.entity for m in matches]
        return None, None, f"ambiguous unqualified field '{field_ref}' matches multiple entities {ents}; qualify it"
    return matches[0], matches[0].data_type, None


def validate_field_access(
    field_ref: str,
    entity_ctx: frozenset[str],
    *,
    capability: str | None,
    node_id: str,
    op_name: str,
    caller_scope: CallerScope | None = None,
    allowed_metric_aliases: dict[str, FieldDataType] | None = None,
) -> tuple[Any | None, FieldDataType | None, list[str]]:
    """Centralized field-level access, visibility, composite-disambiguation, and capability check."""
    effective_scope = caller_scope or CallerScope(mode="PUBLIC")

    if allowed_metric_aliases and field_ref in allowed_metric_aliases:
        return None, allowed_metric_aliases[field_ref], []

    fspec, ftype, err = _resolve_field_in_context(field_ref, entity_ctx)
    if err or not fspec:
        return None, None, [f"Node '{node_id}' ({op_name}): {err}."]

    full_key = f"{fspec.entity}.{fspec.logical_name}"
    if effective_scope.mode == "PUBLIC" and (
        fspec.visibility_requirement != "PUBLIC" or full_key in _MODERATION_FIELDS
    ):
        return None, None, [
            f"Node '{node_id}' ({op_name}): field '{full_key}' requires '{fspec.visibility_requirement}' visibility and is denied for PUBLIC scope."
        ]

    if capability and not getattr(fspec, capability, False):
        return None, None, [
            f"Node '{node_id}' ({op_name}): field '{full_key}' does not permit capability '{capability}'."
        ]

    return fspec, ftype, []


def _resolve_unit_metadata(
    nid: str,
    nodes_by_id: dict[str, dict[str, Any]],
    memo: dict[str, _UnitMetadata] | None = None,
) -> _UnitMetadata:
    """QA2-16: Independently resolve (count_unit, metric_unit, association_scope) & detect conflicts.

    Never drops inherited upstream components when a downstream pass-through node
    supplies only partial metadata, and never silently overwrites conflicting values.
    """
    if memo is None:
        memo = {}
    if nid in memo:
        return memo[nid]

    node = nodes_by_id.get(nid)
    if not node:
        return _UnitMetadata()

    op = OperationType(node["op"])
    args = node.get("args") or {}
    inputs = node.get("inputs") or []

    local_cu = args.get("count_unit") if isinstance(args.get("count_unit"), str) else None
    local_mu = args.get("metric_unit") if isinstance(args.get("metric_unit"), str) else None
    local_asc = args.get("association_scope") if isinstance(args.get("association_scope"), str) else None

    conflicts: list[str] = []
    if local_cu and local_mu:
        conflicts.append(f"Node '{nid}' specifies both count_unit '{local_cu}' and metric_unit '{local_mu}'.")

    if op in _PASS_THROUGH_PROVENANCE_OPS and inputs and inputs[0] in nodes_by_id:
        up = _resolve_unit_metadata(inputs[0], nodes_by_id, memo)
        conflicts.extend(up.conflicts)
        base_cu, base_mu, base_asc = up.count_unit, up.metric_unit, up.association_scope
    else:
        base_cu, base_mu, base_asc = None, None, None

    if base_cu and local_cu and base_cu != local_cu:
        conflicts.append(f"Conflicting count_unit on '{nid}': upstream '{base_cu}' vs local '{local_cu}'.")
    if base_mu and local_mu and base_mu != local_mu:
        conflicts.append(f"Conflicting metric_unit on '{nid}': upstream '{base_mu}' vs local '{local_mu}'.")
    if base_asc and local_asc and base_asc != local_asc:
        conflicts.append(f"Conflicting association_scope on '{nid}': upstream '{base_asc}' vs local '{local_asc}'.")
    if (base_cu and local_mu) or (base_mu and local_cu):
        conflicts.append(f"Conflicting unit kinds on '{nid}': cannot mix count_unit and metric_unit.")

    resolved = _UnitMetadata(
        count_unit=local_cu if local_cu is not None else base_cu,
        metric_unit=local_mu if local_mu is not None else base_mu,
        association_scope=local_asc if local_asc is not None else base_asc,
        conflicts=tuple(conflicts),
    )
    memo[nid] = resolved
    return resolved


def _infer_unit_metadata(
    nid: str,
    nodes_by_id: dict[str, dict[str, Any]],
) -> tuple[str | None, str | None, str | None]:
    """Compatibility wrapper returning (count_unit, metric_unit, association_scope)."""
    meta = _resolve_unit_metadata(nid, nodes_by_id)
    return meta.count_unit, meta.metric_unit, meta.association_scope


def _resolve_compute_ref(
    ref: str,
    allowed_inputs: list[str],
    nodes_by_id: dict[str, dict[str, Any]],
    entity_memo: dict[str, frozenset[str]],
) -> tuple[FieldDataType | None, str | None]:
    """Correction 4: Resolve `node_id` or `node_id.alias` strictly against upstream inputs."""
    if "." in ref:
        dep_id, alias = ref.split(".", 1)
    else:
        dep_id, alias = ref, "value"

    if dep_id not in allowed_inputs or dep_id not in nodes_by_id:
        return None, f"compute reference '{ref}' does not target an upstream input node {allowed_inputs}"

    produced = _upstream_produced_metrics(nodes_by_id[dep_id], nodes_by_id, entity_memo)
    if alias not in produced:
        return None, f"compute reference '{ref}' alias '{alias}' is not produced by upstream node '{dep_id}'"
    return produced[alias], None


def _infer_traversal_depth(
    nid: str,
    nodes_by_id: dict[str, dict[str, Any]],
    memo: dict[str, int],
) -> int:
    """Infer cumulative traversal depth across upstream DAG dependencies.

    TRAVERSE contributes its configured depth (default 1).
    JOIN(inner/left) traverses a registered relationship edge between its inputs,
    contributing +1 on top of the maximum upstream branch depth.
    JOIN(semi/anti) is a star existence/non-existence predicate preserving the left
    entity set, so its depth is max(left_depth, right_depth + 1) — allowing multiple
    co-author AND/EXCLUDE filters on the same Publication set without inflating hop depth,
    while still bounding right-hand subpaths strictly within MAX_TRAVERSAL_DEPTH.
    Non-TRAVERSE, non-JOIN ops propagate the maximum upstream depth unchanged.
    """
    if nid in memo:
        return memo[nid]
    node = nodes_by_id[nid]
    op = OperationType(node["op"])
    args = node.get("args") or {}
    inputs = node.get("inputs") or []
    upstream_max = max(
        (_infer_traversal_depth(dep, nodes_by_id, memo) for dep in inputs if dep in nodes_by_id),
        default=0,
    )
    if op == OperationType.TRAVERSE:
        raw_depth = args.get("depth")
        step = raw_depth if isinstance(raw_depth, int) and not isinstance(raw_depth, bool) else 1
        total = upstream_max + step
    elif op == OperationType.JOIN:
        join_mode = args.get("join_mode") or "inner"
        if join_mode in {"semi", "anti"} and len(inputs) == 2:
            left_d = _infer_traversal_depth(inputs[0], nodes_by_id, memo) if inputs[0] in nodes_by_id else 0
            right_d = _infer_traversal_depth(inputs[1], nodes_by_id, memo) if inputs[1] in nodes_by_id else 0
            total = max(left_d, right_d + 1)
        else:
            total = upstream_max + 1
    else:
        total = upstream_max
    memo[nid] = total
    return total


def validate_semantic(
    raw_plan: dict[str, Any],
    topo_order: tuple[str, ...],
    *,
    caller_scope: CallerScope | None = None,
) -> list[str]:
    """Validate composition, fail-closed contexts/endpoints, aggregate/compute compatibility, and all 19 ops."""
    effective_scope = caller_scope or CallerScope(mode="PUBLIC")
    errors: list[str] = []
    nodes_by_id = {n["id"]: n for n in raw_plan["nodes"]}
    entity_memo: dict[str, frozenset[str]] = {}
    schema_memo: dict[str, tuple[str, ...] | str | None] = {}
    unit_memo: dict[str, _UnitMetadata] = {}
    depth_memo: dict[str, int] = {}

    for nid in topo_order:
        node = nodes_by_id[nid]
        op = OperationType(node["op"])
        spec = OPERATION_SPECS[op]
        out_type = ResultType(node["output_type"])
        inputs = node["inputs"]
        args = node["args"]

        # Arity
        if not (spec.min_inputs <= len(inputs) <= spec.max_inputs):
            errors.append(
                f"Node '{nid}' ({op.value}): expected {spec.min_inputs}..{spec.max_inputs} inputs, got {len(inputs)}."
            )

        # Output type compatibility
        if out_type not in spec.allowed_output_types:
            allowed = sorted(t.value for t in spec.allowed_output_types)
            errors.append(
                f"Node '{nid}' ({op.value}): output_type '{out_type.value}' not in allowed {allowed}."
            )

        # Input type & strict SuggestionSet / ResolutionResult isolation
        for dep in inputs:
            dep_type = ResultType(nodes_by_id[dep]["output_type"])
            if spec.requires_factual_inputs and dep_type == ResultType.SUGGESTION_SET:
                errors.append(
                    f"Node '{nid}' ({op.value}): SuggestionSet from '{dep}' cannot enter factual operation."
                )
            elif spec.requires_factual_inputs and dep_type == ResultType.RESOLUTION_RESULT:
                errors.append(
                    f"Node '{nid}' ({op.value}): ResolutionResult from '{dep}' cannot enter factual operation directly."
                )
            elif spec.accepted_inputs and dep_type not in spec.accepted_inputs:
                errors.append(
                    f"Node '{nid}' ({op.value}): incompatible input type '{dep_type.value}' from '{dep}'."
                )

        entity_ctx = _infer_entity_context(nid, nodes_by_id, entity_memo)

        # ------------------------------------------------------------------
        # Source operations (3)
        # ------------------------------------------------------------------
        if op in {OperationType.SCAN, OperationType.RESOLVE_ENTITY}:
            ent_name = args.get("entity")
            if not ent_name or not get_entity(ent_name):
                errors.append(f"Node '{nid}' ({op.value}): must reference an allowlisted entity.")
            if op == OperationType.RESOLVE_ENTITY and args.get("query") is not None and not str(args["query"]).strip():
                errors.append(f"Node '{nid}' (resolve_entity): 'query' must be non-empty when provided.")

        elif op == OperationType.SEARCH:
            ent_name = args.get("entity")
            q_val = args.get("query")
            has_valid_entity = bool(ent_name and get_entity(ent_name))
            has_valid_query = isinstance(q_val, str) and bool(q_val.strip())
            sm_raw = args.get("search_mode")
            if sm_raw is not None and sm_raw not in _SEARCH_MODES:
                errors.append(f"Node '{nid}' (search): invalid search_mode {sm_raw!r}.")
            else:
                sm = SearchMode(sm_raw) if sm_raw else SearchMode.FACTUAL
                # Correction 6: Factual search requires a determinable entity context!
                if sm == SearchMode.FACTUAL and not has_valid_entity:
                    errors.append(
                        f"Node '{nid}' (search): FACTUAL search requires an allowlisted searchable 'entity'."
                    )
                if not has_valid_entity and not has_valid_query:
                    errors.append(f"Node '{nid}' (search): requires a valid 'entity' or non-empty 'query'.")
                expected_out = (
                    ResultType.SUGGESTION_SET
                    if sm == SearchMode.SEMANTIC_SUGGESTION
                    else ResultType.ENTITY_SET
                )
                if out_type != expected_out:
                    errors.append(
                        f"Node '{nid}' (search): search_mode='{sm.value}' requires output_type='{expected_out.value}', got '{out_type.value}'."
                    )
            if ent_name:
                ent_spec = get_entity(ent_name)
                if not ent_spec:
                    errors.append(f"Node '{nid}' (search): unknown entity '{ent_name}'.")
                elif not ent_spec.is_searchable:
                    errors.append(f"Node '{nid}' (search): entity '{ent_name}' is not searchable.")
            if args.get("topic_match_basis") is not None and args["topic_match_basis"] not in _TOPIC_BASES:
                errors.append(f"Node '{nid}' (search): invalid topic_match_basis {args['topic_match_basis']!r}.")
            if args.get("match_quality") is not None and args["match_quality"] not in _MATCH_QUALITIES:
                errors.append(f"Node '{nid}' (search): invalid match_quality {args['match_quality']!r}.")

        # ------------------------------------------------------------------
        # Relational operations (7)
        # ------------------------------------------------------------------
        elif op == OperationType.FILTER:
            field_ref = args.get("field")
            pred_op_raw = args.get("predicate_op")
            rel_amt = args.get("relative_amount")
            rel_unit = args.get("relative_unit")
            rel_dir = args.get("relative_direction")
            has_rel = any(x is not None for x in (rel_amt, rel_unit, rel_dir))
            if not field_ref or not pred_op_raw:
                errors.append(f"Node '{nid}' (filter): requires 'field' and 'predicate_op'.")
            elif pred_op_raw not in _PRED_OPS:
                errors.append(f"Node '{nid}' (filter): unsupported predicate_op '{pred_op_raw}'.")
            else:
                fspec, ftype, ferrs = validate_field_access(
                    field_ref, entity_ctx, capability="filterable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                )
                errors.extend(ferrs)
                if has_rel:
                    rel_errs: list[str] = []
                    unit_enum: RelativeDateUnit | None = None
                    if rel_amt is None or rel_unit is None or rel_dir is None:
                        rel_errs.append(
                            f"Node '{nid}' (filter): relative date window requires all three of "
                            "'relative_amount', 'relative_unit', and 'relative_direction'."
                        )
                    else:
                        try:
                            unit_enum = RelativeDateUnit(rel_unit)
                            RelativeDateWindow(amount=rel_amt, unit=unit_enum, direction=rel_dir)
                        except ValueError as exc:
                            rel_errs.append(f"Node '{nid}' (filter): invalid relative date window: {exc}")
                    if args.get("value") is not None:
                        rel_errs.append(
                            f"Node '{nid}' (filter): cannot combine literal 'value' with relative date window arguments."
                        )
                    if pred_op_raw == "between":
                        rel_errs.append(
                            f"Node '{nid}' (filter): predicate_op 'between' is not supported with a single relative "
                            "date window (two explicit boundaries cannot be represented in Layer 1 IR)."
                        )
                    elif pred_op_raw in _REL_DATE_INCOMPATIBLE_OPS:
                        rel_errs.append(
                            f"Node '{nid}' (filter): predicate_op '{pred_op_raw}' is incompatible with relative date window."
                        )
                    if fspec and ftype:
                        is_date = ftype == FieldDataType.DATE
                        is_year_int = ftype == FieldDataType.INTEGER and fspec.granularity == "year"
                        if not (is_date or is_year_int):
                            rel_errs.append(
                                f"Node '{nid}' (filter): relative date window requires a DATE field or "
                                f"INTEGER field with granularity='year', got {fspec.entity}.{fspec.logical_name}."
                            )
                        elif is_year_int and unit_enum is not None and unit_enum != RelativeDateUnit.YEARS:
                            rel_errs.append(
                                f"Node '{nid}' (filter): relative_unit '{rel_unit}' is incompatible with "
                                f"year-granularity field '{fspec.entity}.{fspec.logical_name}'; only 'years' is supported."
                            )
                    else:
                        rel_errs.append(
                            f"Node '{nid}' (filter): cannot validate relative date window target field."
                        )
                    if rel_errs:
                        errors.extend(rel_errs)
                if fspec and ftype and not has_rel:
                    errors.extend(
                        validate_predicate_operand(
                            PredicateOperator(pred_op_raw),
                            args.get("value"),
                            ftype,
                            nullable=fspec.nullable,
                            allowed_enum_values=fspec.enum_values,
                        )
                    )

        elif op == OperationType.TRAVERSE:
            rel_name = args.get("relationship")
            rel = get_relationship(rel_name) if rel_name else None
            if not rel:
                errors.append(f"Node '{nid}' (traverse): unregistered relationship {rel_name!r}.")
            else:
                direction = args.get("direction") or rel.direction
                if direction not in rel.allowed_directions:
                    errors.append(f"Node '{nid}' (traverse): direction '{direction}' not allowed for '{rel.name}'.")
                elif inputs:
                    src_ctx = _infer_entity_context(inputs[0], nodes_by_id, entity_memo)
                    expected_src = rel.target_entity if direction == "reverse" else rel.source_entity
                    if not src_ctx:
                        errors.append(
                            f"Node '{nid}' (traverse): cannot determine input entity for relationship '{rel.name}' (fail-closed)."
                        )
                    elif expected_src not in src_ctx:
                        errors.append(
                            f"Node '{nid}' (traverse): relationship '{rel.name}' ({direction}) expects input entity '{expected_src}', got {sorted(src_ctx)}."
                        )
                depth = args.get("depth")
                if depth is not None and (depth < 1 or depth > min(rel.max_depth, MAX_TRAVERSAL_DEPTH)):
                    errors.append(
                        f"Node '{nid}' (traverse): depth {depth} out of range 1..{min(rel.max_depth, MAX_TRAVERSAL_DEPTH)}."
                    )
                cum_depth = _infer_traversal_depth(nid, nodes_by_id, depth_memo)
                if cum_depth > MAX_TRAVERSAL_DEPTH:
                    errors.append(
                        f"Node '{nid}' (traverse): cumulative traversal depth {cum_depth} exceeds MAX_TRAVERSAL_DEPTH={MAX_TRAVERSAL_DEPTH}."
                    )
                arole = args.get("author_role")
                if arole is not None and arole not in _AUTHOR_ROLES:
                    errors.append(f"Node '{nid}' (traverse): invalid author_role {arole!r}.")
                min_c = args.get("min_count")
                max_c = args.get("max_count")
                if min_c is not None or max_c is not None:
                    if rel.name not in {"coauthored_with", "coauthored_with_listed"}:
                        errors.append(
                            f"Node '{nid}' (traverse): min_count/max_count are only allowed on "
                            "'coauthored_with' or 'coauthored_with_listed'."
                        )
                    if min_c is not None and min_c < 0:
                        errors.append(f"Node '{nid}' (traverse): min_count must be >= 0 (got {min_c}).")
                    if max_c is not None and max_c < 0:
                        errors.append(f"Node '{nid}' (traverse): max_count must be >= 0 (got {max_c}).")
                    if min_c is not None and max_c is not None and min_c > max_c:
                        errors.append(
                            f"Node '{nid}' (traverse): min_count ({min_c}) cannot exceed max_count ({max_c})."
                        )

        elif op == OperationType.JOIN:
            rel_name = args.get("relationship")
            join_mode = args.get("join_mode")
            if join_mode is not None and join_mode not in _JOIN_MODES:
                errors.append(f"Node '{nid}' (join): invalid join_mode {join_mode!r}.")
            if not rel_name:
                errors.append(f"Node '{nid}' (join): requires registered 'relationship' (arbitrary joins disallowed).")
            else:
                rel = get_relationship(rel_name)
                if not rel:
                    errors.append(f"Node '{nid}' (join): unregistered relationship {rel_name!r}.")
                else:
                    direction = args.get("direction") or rel.direction
                    if direction not in rel.allowed_directions:
                        errors.append(f"Node '{nid}' (join): direction '{direction}' not allowed for '{rel.name}'.")
                    elif len(inputs) == 2:
                        left_ctx = _infer_entity_context(inputs[0], nodes_by_id, entity_memo)
                        right_ctx = _infer_entity_context(inputs[1], nodes_by_id, entity_memo)
                        exp_left = rel.target_entity if direction == "reverse" else rel.source_entity
                        exp_right = rel.source_entity if direction == "reverse" else rel.target_entity
                        if not left_ctx or not right_ctx:
                            errors.append(
                                f"Node '{nid}' (join): cannot determine both input entity contexts for '{rel.name}' (fail-closed)."
                            )
                        elif exp_left not in left_ctx or exp_right not in right_ctx:
                            errors.append(
                                f"Node '{nid}' (join): relationship '{rel.name}' ({direction}) expects ({exp_left}, {exp_right}), got ({sorted(left_ctx)}, {sorted(right_ctx)})."
                            )
                    cum_depth = _infer_traversal_depth(nid, nodes_by_id, depth_memo)
                    if cum_depth > MAX_TRAVERSAL_DEPTH:
                        errors.append(
                            f"Node '{nid}' (join): cumulative traversal depth {cum_depth} exceeds MAX_TRAVERSAL_DEPTH={MAX_TRAVERSAL_DEPTH}."
                        )

        elif op == OperationType.PROJECT:
            flds = args.get("fields")
            if not flds:
                errors.append(f"Node '{nid}' (project): requires non-empty 'fields' list.")
            else:
                for ref in flds:
                    _, _, ferrs = validate_field_access(
                        ref, entity_ctx, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.DISTINCT:
            if args.get("fields"):
                up_schema = _infer_projected_schema(inputs[0], nodes_by_id, schema_memo) if inputs else None
                if up_schema is None:
                    errors.append(f"Node '{nid}' (distinct): cannot validate explicit fields against unknown upstream schema (fail-closed).")
                for ref in args["fields"]:
                    if isinstance(up_schema, tuple) and ref not in up_schema:
                        errors.append(
                            f"Node '{nid}' (distinct): field '{ref}' is not present in upstream projected schema {list(up_schema)}."
                        )
                    _, _, ferrs = validate_field_access(
                        ref, entity_ctx, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.GROUP:
            gbs = args.get("group_by")
            if not gbs:
                errors.append(f"Node '{nid}' (group): requires non-empty 'group_by' list.")
            else:
                for ref in gbs:
                    _, _, ferrs = validate_field_access(
                        ref, entity_ctx, capability="aggregatable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.SET_OPERATION:
            if args.get("set_op") not in _SET_OPS:
                errors.append(f"Node '{nid}' (set_operation): invalid set_op {args.get('set_op')!r}.")
            if len(inputs) == 2:
                ln, rn = nodes_by_id[inputs[0]], nodes_by_id[inputs[1]]
                left_ctx = _infer_entity_context(inputs[0], nodes_by_id, entity_memo)
                right_ctx = _infer_entity_context(inputs[1], nodes_by_id, entity_memo)
                if not left_ctx or not right_ctx:
                    errors.append(f"Node '{nid}' (set_operation): cannot determine entity context for both inputs (fail-closed).")
                elif left_ctx != right_ctx:
                    errors.append(
                        f"Node '{nid}' (set_operation): incompatible entity contexts {sorted(left_ctx)} vs {sorted(right_ctx)}."
                    )
                # Correction B: Propagate projected/entity schema through filter/sort/limit/distinct.
                left_schema = _infer_projected_schema(inputs[0], nodes_by_id, schema_memo)
                right_schema = _infer_projected_schema(inputs[1], nodes_by_id, schema_memo)
                if left_schema is None or right_schema is None:
                    errors.append(
                        f"Node '{nid}' (set_operation): cannot establish compatible schemas for both inputs (fail-closed)."
                    )
                elif left_schema != right_schema:
                    errors.append(
                        f"Node '{nid}' (set_operation): incompatible schemas {left_schema!r} vs {right_schema!r}."
                    )

        # ------------------------------------------------------------------
        # Analytical operations (7)
        # ------------------------------------------------------------------
        elif op == OperationType.AGGREGATE:
            cu = args.get("count_unit")
            mu = args.get("metric_unit")
            afn = args.get("aggregate_fn")
            if (cu is None) == (mu is None):
                errors.append(
                    f"Node '{nid}' (aggregate): requires EXACTLY ONE of 'count_unit' or 'metric_unit' (not both or neither)."
                )
            if cu is not None and cu not in _COUNT_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid count_unit '{cu}'.")
            if mu is not None and mu not in _METRIC_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid metric_unit '{mu}'.")
            if afn is not None and afn not in _AGG_FNS:
                errors.append(f"Node '{nid}' (aggregate): invalid aggregate_fn '{afn}'.")
            # Correction 2: Explicit aggregate_fn <-> unit compatibility policy!
            if afn in _COUNT_AGG_FNS and mu is not None:
                errors.append(
                    f"Node '{nid}' (aggregate): count operation '{afn}' must use 'count_unit', not 'metric_unit'."
                )
            if afn in (_NUMERIC_AGG_FNS | _ORDERED_AGG_FNS) and cu is not None:
                errors.append(
                    f"Node '{nid}' (aggregate): metric operation '{afn}' must use 'metric_unit', not 'count_unit'."
                )
            if args.get("association_scope") is not None and args["association_scope"] not in _ASSOC_SCOPES:
                errors.append(f"Node '{nid}' (aggregate): invalid association_scope '{args['association_scope']}'.")
            fref = args.get("field")
            fspec = None
            ftype = None
            if fref is not None:
                fspec, ftype, ferrs = validate_field_access(
                    fref, entity_ctx, capability="aggregatable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                )
                errors.extend(ferrs)
            field_key = f"{fspec.entity}.{fspec.logical_name}" if fspec is not None else None
            allowed_units = _FIELD_ALLOWED_METRIC_UNITS.get(field_key) if field_key else None
            if afn == "count_distinct" and fref is None:
                errors.append(f"Node '{nid}' (aggregate): 'count_distinct' requires an explicit 'field'.")
            elif afn in _NUMERIC_AGG_FNS:
                if fref is None:
                    errors.append(f"Node '{nid}' (aggregate): '{afn}' requires a numeric 'field'.")
                elif ftype is not None and ftype not in _NUMERIC_TYPES:
                    errors.append(
                        f"Node '{nid}' (aggregate): '{afn}' requires numeric field (integer/float), got '{ftype.value}'."
                    )
                elif mu is not None and field_key is not None:
                    if allowed_units is not None and mu not in allowed_units:
                        errors.append(
                            f"Node '{nid}' (aggregate): '{afn}' over '{field_key}' cannot use metric_unit='{mu}'; "
                            f"allowed units: {sorted(allowed_units)}."
                        )
                    elif allowed_units is None and mu in _DISALLOWED_UNDECLARED_METRIC_UNITS:
                        errors.append(
                            f"Node '{nid}' (aggregate): '{afn}' over '{field_key}' cannot use metric_unit='{mu}' "
                            "without an explicit semantic-unit declaration (fail-closed)."
                        )
            elif afn in _ORDERED_AGG_FNS:
                if fref is None:
                    errors.append(f"Node '{nid}' (aggregate): '{afn}' requires an ordered 'field'.")
                elif ftype is not None and ftype not in _ORDERED_TYPES:
                    errors.append(
                        f"Node '{nid}' (aggregate): '{afn}' requires ordered field (integer/float/date), got '{ftype.value}'."
                    )
                elif mu is not None and field_key is not None:
                    if allowed_units is not None and mu not in allowed_units:
                        errors.append(
                            f"Node '{nid}' (aggregate): '{afn}' over '{field_key}' cannot use metric_unit='{mu}'; "
                            f"allowed units: {sorted(allowed_units)}."
                        )
                    elif allowed_units is None and mu in _DISALLOWED_UNDECLARED_METRIC_UNITS:
                        errors.append(
                            f"Node '{nid}' (aggregate): '{afn}' over '{field_key}' cannot use metric_unit='{mu}' "
                            "without an explicit semantic-unit declaration (fail-closed)."
                        )

        elif op == OperationType.HAVING:
            field_ref = args.get("field")
            pred_op_raw = args.get("predicate_op")
            if not field_ref or not pred_op_raw:
                errors.append(f"Node '{nid}' (having): requires 'field' (or produced metric alias) and 'predicate_op'.")
            elif pred_op_raw not in _PRED_OPS:
                errors.append(f"Node '{nid}' (having): unsupported predicate_op '{pred_op_raw}'.")
            else:
                upstream_metrics = _upstream_produced_metrics(nodes_by_id[inputs[0]], nodes_by_id, entity_memo) if inputs else {}
                fspec, resolved_type, ferrs = validate_field_access(
                    field_ref,
                    entity_ctx,
                    capability="aggregatable",
                    node_id=nid,
                    op_name=op.value,
                    caller_scope=effective_scope,
                    allowed_metric_aliases=upstream_metrics,
                )
                errors.extend(ferrs)
                if resolved_type is not None:
                    errors.extend(
                        validate_predicate_operand(
                            PredicateOperator(pred_op_raw),
                            args.get("value"),
                            resolved_type,
                            nullable=fspec.nullable if fspec else False,
                            allowed_enum_values=fspec.enum_values if fspec else frozenset(),
                        )
                    )

        elif op == OperationType.RANK:
            rb = args.get("ranking_basis")
            upstream_metrics = (
                _upstream_produced_metrics(nodes_by_id[inputs[0]], nodes_by_id, entity_memo)
                if inputs
                else {}
            )
            if not rb:
                errors.append(f"Node '{nid}' (rank): requires explicit 'ranking_basis'.")
            else:
                _, _, ferrs = validate_field_access(
                    rb,
                    entity_ctx,
                    capability="sortable",
                    node_id=nid,
                    op_name=op.value,
                    caller_scope=effective_scope,
                    allowed_metric_aliases=upstream_metrics,
                )
                errors.extend(ferrs)
            if args.get("secondary_sort") is not None:
                _, _, ferrs = validate_field_access(
                    args["secondary_sort"],
                    entity_ctx,
                    capability="sortable",
                    node_id=nid,
                    op_name=op.value,
                    caller_scope=effective_scope,
                    allowed_metric_aliases=upstream_metrics,
                )
                errors.extend(ferrs)
            rk = args.get("requested_k")
            if rk is not None and rk < 1:
                errors.append(f"Node '{nid}' (rank): 'requested_k' must be >= 1.")

        elif op == OperationType.COMPARE:
            cm = args.get("comparison_mode")
            if not cm or cm not in _COMPARISON_MODES:
                errors.append(f"Node '{nid}' (compare): requires valid comparison_mode in {sorted(_COMPARISON_MODES)}.")
            if len(inputs) == 2:
                # QA2-16: Full independent per-component provenance resolution + conflict detection.
                left_meta = _resolve_unit_metadata(inputs[0], nodes_by_id, unit_memo)
                right_meta = _resolve_unit_metadata(inputs[1], nodes_by_id, unit_memo)
                for c in left_meta.conflicts:
                    errors.append(f"Node '{nid}' (compare): left input provenance conflict: {c}")
                for c in right_meta.conflicts:
                    errors.append(f"Node '{nid}' (compare): right input provenance conflict: {c}")
                if not left_meta.conflicts and not right_meta.conflicts:
                    if not left_meta.has_unit or not right_meta.has_unit:
                        errors.append(
                            f"Node '{nid}' (compare): both inputs must have known unit metadata (missing provenance fails closed)."
                        )
                    elif (left_meta.count_unit and right_meta.metric_unit) or (left_meta.metric_unit and right_meta.count_unit):
                        errors.append(
                            f"Node '{nid}' (compare): cannot compare a count_unit measure against a metric_unit measure."
                        )
                    elif left_meta.count_unit and right_meta.count_unit and left_meta.count_unit != right_meta.count_unit:
                        errors.append(
                            f"Node '{nid}' (compare): incompatible count_unit values '{left_meta.count_unit}' vs '{right_meta.count_unit}'."
                        )
                    elif left_meta.metric_unit and right_meta.metric_unit and left_meta.metric_unit != right_meta.metric_unit:
                        errors.append(
                            f"Node '{nid}' (compare): incompatible metric_unit values '{left_meta.metric_unit}' vs '{right_meta.metric_unit}'."
                        )
                    errors.extend(_validate_scope_pair(left_meta, right_meta, node_id=nid, op_label="compare"))

        elif op == OperationType.COMPUTE:
            dop = args.get("derived_op")
            out_mu = args.get("metric_unit")
            if dop not in _DERIVED_OPS:
                errors.append(f"Node '{nid}' (compute): invalid derived_op {dop!r}.")
            if out_mu is None:
                # QA2-FINAL-10: Explicit output metric_unit is mandatory for all 6 derived ops.
                errors.append(
                    f"Node '{nid}' (compute): '{dop}' requires explicit 'metric_unit'."
                )
            elif out_mu not in _METRIC_UNITS:
                errors.append(f"Node '{nid}' (compute): invalid metric_unit '{out_mu}'.")
            if args.get("count_unit") is not None:
                errors.append(
                    f"Node '{nid}' (compute): use 'metric_unit' (not 'count_unit') for derived compute results."
                )
            # Correction 4: Strict upstream ref & operand-type validation
            left_ref = args.get("left_ref")
            right_ref = args.get("right_ref")
            const_val = args.get("constant")
            if not left_ref:
                errors.append(f"Node '{nid}' (compute): requires 'left_ref' operand.")
            else:
                lt, lerr = _resolve_compute_ref(left_ref, inputs, nodes_by_id, entity_memo)
                if lerr:
                    errors.append(f"Node '{nid}' (compute): {lerr}.")
                elif lt not in _NUMERIC_TYPES:
                    errors.append(f"Node '{nid}' (compute): 'left_ref' must be numeric, got '{lt.value}'.")
            if const_val is not None and (isinstance(const_val, bool) or not isinstance(const_val, (int, float))):
                errors.append(f"Node '{nid}' (compute): 'constant' must be a strict number (not bool).")
            if right_ref is not None:
                rt, rerr = _resolve_compute_ref(right_ref, inputs, nodes_by_id, entity_memo)
                if rerr:
                    errors.append(f"Node '{nid}' (compute): {rerr}.")
                elif rt not in _NUMERIC_TYPES:
                    errors.append(f"Node '{nid}' (compute): 'right_ref' must be numeric, got '{rt.value}'.")
            # Correction A: Binary derived ops require EXACTLY ONE of right_ref or constant.
            if dop in _BINARY_DERIVED_OPS and (right_ref is None) == (const_val is None):
                errors.append(
                    f"Node '{nid}' (compute): binary op '{dop}' requires EXACTLY ONE of 'right_ref' or 'constant'."
                )
            # QA2-FINAL-08 & QA2-FINAL-10: Explicit conservative output-unit compatibility for all 6 derived ops.
            has_valid_out_mu = out_mu is not None and out_mu in _METRIC_UNITS
            if has_valid_out_mu:
                if dop == "percentage_change" and out_mu != "PERCENTAGE":
                    errors.append(
                        f"Node '{nid}' (compute): 'percentage_change' requires metric_unit='PERCENTAGE', got '{out_mu}'."
                    )
                elif dop == "ratio" and out_mu != "RATIO":
                    errors.append(
                        f"Node '{nid}' (compute): 'ratio' requires metric_unit='RATIO', got '{out_mu}'."
                    )

            # QA2-FINAL-07, QA2-FINAL-08, QA2-FINAL-12 & QA2-FINAL-13: Scope & output-unit validation for constant-based compute ops.
            if left_ref and const_val is not None and right_ref is None:
                if dop in {"ratio", "percentage_change"}:
                    errors.append(
                        f"Node '{nid}' (compute): constant-based '{dop}' is not supported because a numeric constant "
                        "carries no unit provenance; supply two compatible node references."
                    )
                l_id = left_ref.split(".", 1)[0]
                if l_id in nodes_by_id:
                    lm = _resolve_unit_metadata(l_id, nodes_by_id, unit_memo)
                    for c in lm.conflicts:
                        errors.append(f"Node '{nid}' (compute): operand provenance conflict: {c}")
                    if not lm.conflicts:
                        if not lm.has_unit:
                            errors.append(
                                f"Node '{nid}' (compute): cannot combine operand with unknown unit metadata."
                            )
                        else:
                            if dop in {"addition", "subtraction", "multiplication", "division"}:
                                errors.extend(_validate_single_scope(lm, node_id=nid, op_label="compute", side_name="left"))
                                if has_valid_out_mu:
                                    l_unit = lm.count_unit or lm.metric_unit
                                    if out_mu != l_unit:
                                        errors.append(
                                            f"Node '{nid}' (compute): '{dop}' with constant requires output metric_unit='{l_unit}', got '{out_mu}'."
                                        )

            # QA2-11, QA2-FINAL-07, QA2-FINAL-08, QA2-FINAL-11 & QA2-FINAL-12:
            # Semantic unit, scope & output-unit compatibility across two node refs.
            if left_ref and right_ref:
                l_id = left_ref.split(".", 1)[0]
                r_id = right_ref.split(".", 1)[0]
                if l_id in nodes_by_id and r_id in nodes_by_id:
                    lm = _resolve_unit_metadata(l_id, nodes_by_id, unit_memo)
                    rm = _resolve_unit_metadata(r_id, nodes_by_id, unit_memo)
                    for c in lm.conflicts + rm.conflicts:
                        errors.append(f"Node '{nid}' (compute): operand provenance conflict: {c}")
                    if not lm.conflicts and not rm.conflicts:
                        if not lm.has_unit or not rm.has_unit:
                            errors.append(
                                f"Node '{nid}' (compute): cannot combine operands with unknown unit metadata."
                            )
                        elif dop in _SAME_UNIT_DERIVED_OPS:
                            if (lm.count_unit and rm.metric_unit) or (lm.metric_unit and rm.count_unit):
                                errors.append(
                                    f"Node '{nid}' (compute): '{dop}' cannot combine count_unit and metric_unit."
                                )
                            elif lm.count_unit != rm.count_unit or lm.metric_unit != rm.metric_unit:
                                errors.append(
                                    f"Node '{nid}' (compute): '{dop}' requires matching units, got "
                                    f"({lm.count_unit or lm.metric_unit}) vs ({rm.count_unit or rm.metric_unit})."
                                )
                            else:
                                errors.extend(_validate_scope_pair(lm, rm, node_id=nid, op_label="compute"))
                                op_unit = lm.count_unit or lm.metric_unit
                                if dop in {"addition", "subtraction"} and has_valid_out_mu and out_mu != op_unit:
                                    errors.append(
                                        f"Node '{nid}' (compute): '{dop}' requires output metric_unit='{op_unit}', got '{out_mu}'."
                                    )
                        elif dop == "multiplication":
                            l_dim = lm.metric_unit in _DIMENSIONLESS_METRIC_UNITS
                            r_dim = rm.metric_unit in _DIMENSIONLESS_METRIC_UNITS
                            if lm.count_unit and rm.count_unit:
                                errors.append(
                                    f"Node '{nid}' (compute): 'multiplication' cannot multiply two count_unit measures "
                                    f"('{lm.count_unit}' * '{rm.count_unit}'); use a scalar constant or dimensionless factor."
                                )
                            elif not (l_dim or r_dim):
                                errors.append(
                                    f"Node '{nid}' (compute): 'multiplication' requires at least one dimensionless metric_unit operand."
                                )
                            else:
                                # QA2-FINAL-07: Validate mandatory scope on the count operand (without requiring scope on dimensionless scalar).
                                count_meta = lm if lm.count_unit else (rm if rm.count_unit else None)
                                dim_meta = rm if lm.count_unit else (lm if rm.count_unit else None)
                                if count_meta is not None:
                                    errors.extend(_validate_single_scope(count_meta, node_id=nid, op_label="compute", side_name="count"))
                                    if (
                                        dim_meta is not None
                                        and dim_meta.association_scope is not None
                                        and dim_meta.association_scope != count_meta.association_scope
                                    ):
                                        errors.append(
                                            f"Node '{nid}' (compute): conflicting association_scope '{count_meta.association_scope}' vs '{dim_meta.association_scope}'."
                                        )
                                    if has_valid_out_mu and out_mu != count_meta.count_unit:
                                        errors.append(
                                            f"Node '{nid}' (compute): 'multiplication' of count_unit '{count_meta.count_unit}' "
                                            f"by dimensionless scalar requires metric_unit='{count_meta.count_unit}', got '{out_mu}'."
                                        )
                                else:
                                    if (
                                        lm.association_scope is not None
                                        and rm.association_scope is not None
                                        and lm.association_scope != rm.association_scope
                                    ):
                                        errors.append(
                                            f"Node '{nid}' (compute): conflicting association_scope '{lm.association_scope}' vs '{rm.association_scope}'."
                                        )
                                    if l_dim and r_dim:
                                        if has_valid_out_mu and out_mu not in _DIMENSIONLESS_METRIC_UNITS:
                                            errors.append(
                                                f"Node '{nid}' (compute): dimensionless 'multiplication' requires metric_unit in {sorted(_DIMENSIONLESS_METRIC_UNITS)}, got '{out_mu}'."
                                            )
                                    else:
                                        # Non-dimensionless MetricUnit X * dimensionless MetricUnit -> preserve X.
                                        nondim_meta = lm if not l_dim else rm
                                        if has_valid_out_mu and out_mu != nondim_meta.metric_unit:
                                            errors.append(
                                                f"Node '{nid}' (compute): 'multiplication' of metric_unit '{nondim_meta.metric_unit}' "
                                                f"by dimensionless operand requires metric_unit='{nondim_meta.metric_unit}', got '{out_mu}'."
                                            )
                        elif dop == "division":
                            same_count = bool(lm.count_unit and rm.count_unit and lm.count_unit == rm.count_unit)
                            same_metric = bool(lm.metric_unit and rm.metric_unit and lm.metric_unit == rm.metric_unit)
                            count_by_dim = bool(lm.count_unit and rm.metric_unit in _DIMENSIONLESS_METRIC_UNITS)
                            if same_count or same_metric:
                                errors.extend(_validate_scope_pair(lm, rm, node_id=nid, op_label="compute"))
                                if has_valid_out_mu and out_mu not in {"RATIO", "PERCENTAGE"}:
                                    errors.append(
                                        f"Node '{nid}' (compute): same-unit 'division' produces RATIO or PERCENTAGE, got '{out_mu}'."
                                    )
                            elif count_by_dim:
                                errors.extend(_validate_single_scope(lm, node_id=nid, op_label="compute", side_name="left"))
                                if rm.association_scope is not None and rm.association_scope != lm.association_scope:
                                    errors.append(
                                        f"Node '{nid}' (compute): conflicting association_scope '{lm.association_scope}' vs '{rm.association_scope}'."
                                    )
                                if has_valid_out_mu and out_mu != lm.count_unit:
                                    errors.append(
                                        f"Node '{nid}' (compute): 'division' of '{lm.count_unit}' by dimensionless operand requires metric_unit='{lm.count_unit}', got '{out_mu}'."
                                    )
                            else:
                                errors.append(
                                    f"Node '{nid}' (compute): unsupported 'division' operand combination "
                                    f"({lm.count_unit or lm.metric_unit}) / ({rm.count_unit or rm.metric_unit}) (fail-closed)."
                                )
                        elif dop == "ratio":
                            same_count = bool(lm.count_unit and rm.count_unit and lm.count_unit == rm.count_unit)
                            same_metric = bool(lm.metric_unit and rm.metric_unit and lm.metric_unit == rm.metric_unit)
                            if same_count or same_metric:
                                errors.extend(_validate_scope_pair(lm, rm, node_id=nid, op_label="compute"))
                            elif (lm.count_unit and rm.metric_unit) or (lm.metric_unit and rm.count_unit):
                                errors.append(
                                    f"Node '{nid}' (compute): 'ratio' cannot combine count_unit and metric_unit "
                                    f"({lm.count_unit or lm.metric_unit} vs {rm.count_unit or rm.metric_unit})."
                                )
                            else:
                                errors.append(
                                    f"Node '{nid}' (compute): 'ratio' requires matching units, got "
                                    f"({lm.count_unit or lm.metric_unit}) vs ({rm.count_unit or rm.metric_unit})."
                                )

        elif op == OperationType.SORT:
            fref = args.get("field")
            upstream_metrics = _upstream_produced_metrics(nodes_by_id[inputs[0]], nodes_by_id, entity_memo) if inputs else {}
            if not fref:
                errors.append(f"Node '{nid}' (sort): requires 'field' or produced metric alias.")
            else:
                if fref not in upstream_metrics and inputs:
                    up_schema = _infer_projected_schema(inputs[0], nodes_by_id, schema_memo)
                    if up_schema is None:
                        errors.append(
                            f"Node '{nid}' (sort): cannot validate non-alias field '{fref}' against unknown upstream schema (fail-closed)."
                        )
                    elif isinstance(up_schema, tuple) and fref not in up_schema:
                        errors.append(
                            f"Node '{nid}' (sort): field '{fref}' is not present in upstream projected schema {list(up_schema)}."
                        )
                _, _, ferrs = validate_field_access(
                    fref,
                    entity_ctx,
                    capability="sortable",
                    node_id=nid,
                    op_name=op.value,
                    caller_scope=effective_scope,
                    allowed_metric_aliases=upstream_metrics,
                )
                errors.extend(ferrs)

        elif op == OperationType.LIMIT:
            lim = args.get("limit")
            if lim is None or lim < 1:
                errors.append(f"Node '{nid}' (limit): requires integer 'limit' >= 1.")

        # ------------------------------------------------------------------
        # Evidence operations (2)
        # ------------------------------------------------------------------
        elif op == OperationType.GET_DETAILS:
            if args.get("fields"):
                for ref in args["fields"]:
                    _, _, ferrs = validate_field_access(
                        ref, entity_ctx, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)
            lim = args.get("limit")
            if lim is not None and (lim < 1 or lim > MAX_OUTPUT_PUBLICATIONS):
                errors.append(f"Node '{nid}' (get_details): 'limit' must be in 1..{MAX_OUTPUT_PUBLICATIONS}.")

        elif op == OperationType.EXPLAIN_RESULT:
            et = args.get("explain_target")
            if et is not None and et not in _EXPLAIN_TARGETS:
                errors.append(f"Node '{nid}' (explain_result): invalid explain_target {et!r}.")

    return errors
