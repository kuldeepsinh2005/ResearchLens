"""Semantic validator for Query IR composition, registries, field visibility, typed aliases, and all 19 ops."""

from __future__ import annotations

from typing import Any

from assistant.config import MAX_OUTPUT_PUBLICATIONS, MAX_TRAVERSAL_DEPTH
from assistant.expressions import FieldDataType, PredicateOperator, validate_predicate_operand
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


def _infer_entity_for_node(nid: str, nodes_by_id: dict[str, dict[str, Any]], memo: dict[str, str | None]) -> str | None:
    if nid in memo:
        return memo[nid]
    node = nodes_by_id[nid]
    args = node.get("args") or {}
    if isinstance(args.get("entity"), str) and get_entity(args["entity"]):
        memo[nid] = args["entity"]
        return memo[nid]
    rel_name = args.get("relationship")
    if isinstance(rel_name, str):
        rel = get_relationship(rel_name)
        if rel:
            direction = args.get("direction") or rel.direction
            memo[nid] = rel.source_entity if direction == "reverse" else rel.target_entity
            return memo[nid]
    for dep in node.get("inputs") or []:
        if dep in nodes_by_id:
            ent = _infer_entity_for_node(dep, nodes_by_id, memo)
            if ent:
                memo[nid] = ent
                return ent
    memo[nid] = None
    return None


def _upstream_produced_metrics(dep_node: dict[str, Any]) -> dict[str, FieldDataType]:
    """Correction 2: Compute exact `{alias: FieldDataType}` actually produced by an upstream node."""
    dep_op = OperationType(dep_node["op"])
    dep_args = dep_node.get("args") or {}
    produced: dict[str, FieldDataType] = {}

    if dep_op == OperationType.GROUP:
        # Grouped results produce group count (integer)
        produced["count"] = FieldDataType.INTEGER
        return produced

    if dep_op == OperationType.AGGREGATE:
        afn = dep_args.get("aggregate_fn")
        mu = dep_args.get("metric_unit")
        if afn == "average":
            produced["average"] = FieldDataType.FLOAT
            produced["value"] = FieldDataType.FLOAT
        elif afn in {"count", "count_distinct"}:
            produced[afn] = FieldDataType.INTEGER
            produced["count"] = FieldDataType.INTEGER
            produced["value"] = FieldDataType.INTEGER
        elif afn in {"sum", "minimum", "maximum"}:
            produced[afn] = FieldDataType.FLOAT
            produced["value"] = FieldDataType.FLOAT
        elif mu in _FRACTIONAL_METRIC_UNITS:
            produced["value"] = FieldDataType.FLOAT
            produced[mu.lower()] = FieldDataType.FLOAT
        else:
            produced["count"] = FieldDataType.INTEGER
            produced["value"] = FieldDataType.INTEGER
        return produced

    if dep_op == OperationType.RANK:
        produced["rank"] = FieldDataType.INTEGER
        produced["value"] = FieldDataType.FLOAT
        return produced

    if dep_op == OperationType.COMPUTE:
        produced["value"] = FieldDataType.FLOAT
        return produced

    return produced


def validate_field_access(
    field_ref: str,
    entity_hint: str | None,
    *,
    capability: str | None,
    node_id: str,
    op_name: str,
    caller_scope: CallerScope | None = None,
    allowed_metric_aliases: dict[str, FieldDataType] | None = None,
) -> tuple[Any | None, FieldDataType | None, list[str]]:
    """Centralized field-level access, visibility, and capability validation across ALL ops."""
    effective_scope = caller_scope or CallerScope(mode="PUBLIC")

    if allowed_metric_aliases and field_ref in allowed_metric_aliases:
        return None, allowed_metric_aliases[field_ref], []

    if "." in field_ref:
        ent, fname = field_ref.split(".", 1)
        if ent in DENIED_ENTITIES:
            return None, None, [f"Node '{node_id}' ({op_name}): denied entity '{ent}'."]
        if not get_entity(ent):
            return None, None, [f"Node '{node_id}' ({op_name}): unknown entity in field '{field_ref}'."]
        if is_denied_field(ent, fname):
            return None, None, [f"Node '{node_id}' ({op_name}): restricted field '{ent}.{fname}' is denied."]
        fspec = get_field(ent, fname)
    else:
        if entity_hint and is_denied_field(entity_hint, field_ref):
            return None, None, [f"Node '{node_id}' ({op_name}): restricted field '{entity_hint}.{field_ref}' is denied."]
        fspec = get_field(entity_hint, field_ref) if entity_hint else None

    if not fspec:
        return None, None, [f"Node '{node_id}' ({op_name}): unregistered field or unproduced alias '{field_ref}'."]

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

    return fspec, fspec.data_type, []


def validate_semantic(
    raw_plan: dict[str, Any],
    topo_order: tuple[str, ...],
    *,
    caller_scope: CallerScope | None = None,
) -> list[str]:
    """Validate operation composition, allowlisted registries, endpoints, visibility, and all 19 ops."""
    effective_scope = caller_scope or CallerScope(mode="PUBLIC")
    errors: list[str] = []
    nodes_by_id = {n["id"]: n for n in raw_plan["nodes"]}
    entity_memo: dict[str, str | None] = {}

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

        ent_hint = _infer_entity_for_node(nid, nodes_by_id, entity_memo)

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
            if ent_name:
                ent_spec = get_entity(ent_name)
                if not ent_spec:
                    errors.append(f"Node '{nid}' (search): unknown entity '{ent_name}'.")
                elif not ent_spec.is_searchable:
                    errors.append(f"Node '{nid}' (search): entity '{ent_name}' is not searchable.")
            sm_raw = args.get("search_mode")
            if sm_raw is not None and sm_raw not in _SEARCH_MODES:
                errors.append(f"Node '{nid}' (search): invalid search_mode {sm_raw!r}.")
            else:
                sm = SearchMode(sm_raw) if sm_raw else SearchMode.FACTUAL
                expected_out = (
                    ResultType.SUGGESTION_SET
                    if sm == SearchMode.SEMANTIC_SUGGESTION
                    else ResultType.ENTITY_SET
                )
                if out_type != expected_out:
                    errors.append(
                        f"Node '{nid}' (search): search_mode='{sm.value}' requires output_type='{expected_out.value}', got '{out_type.value}'."
                    )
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
            if not field_ref or not pred_op_raw:
                errors.append(f"Node '{nid}' (filter): requires 'field' and 'predicate_op'.")
            elif pred_op_raw not in _PRED_OPS:
                errors.append(f"Node '{nid}' (filter): unsupported predicate_op '{pred_op_raw}'.")
            else:
                fspec, ftype, ferrs = validate_field_access(
                    field_ref, ent_hint, capability="filterable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                )
                errors.extend(ferrs)
                if fspec and ftype:
                    errors.extend(
                        validate_predicate_operand(
                            PredicateOperator(pred_op_raw),
                            args.get("value"),
                            ftype,
                            nullable=fspec.nullable,
                            allowed_enum_values=fspec.enum_values,
                        )
                    )
            if args.get("relative_amount") is not None and args["relative_amount"] <= 0:
                errors.append(f"Node '{nid}' (filter): 'relative_amount' must be > 0.")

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
                    src_ent = _infer_entity_for_node(inputs[0], nodes_by_id, entity_memo)
                    expected_src = rel.target_entity if direction == "reverse" else rel.source_entity
                    if src_ent and src_ent != expected_src:
                        errors.append(
                            f"Node '{nid}' (traverse): relationship '{rel.name}' ({direction}) expects input entity '{expected_src}', got '{src_ent}'."
                        )
                depth = args.get("depth")
                if depth is not None and (depth < 1 or depth > min(rel.max_depth, MAX_TRAVERSAL_DEPTH)):
                    errors.append(
                        f"Node '{nid}' (traverse): depth {depth} out of range 1..{min(rel.max_depth, MAX_TRAVERSAL_DEPTH)}."
                    )
                arole = args.get("author_role")
                if arole is not None and arole not in _AUTHOR_ROLES:
                    errors.append(f"Node '{nid}' (traverse): invalid author_role {arole!r}.")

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
                        left_ent = _infer_entity_for_node(inputs[0], nodes_by_id, entity_memo)
                        right_ent = _infer_entity_for_node(inputs[1], nodes_by_id, entity_memo)
                        exp_left = rel.target_entity if direction == "reverse" else rel.source_entity
                        exp_right = rel.source_entity if direction == "reverse" else rel.target_entity
                        if left_ent and right_ent and (left_ent, right_ent) != (exp_left, exp_right):
                            errors.append(
                                f"Node '{nid}' (join): relationship '{rel.name}' ({direction}) expects ({exp_left}, {exp_right}), got ({left_ent}, {right_ent})."
                            )

        elif op == OperationType.PROJECT:
            flds = args.get("fields")
            if not flds:
                errors.append(f"Node '{nid}' (project): requires non-empty 'fields' list.")
            else:
                for ref in flds:
                    _, _, ferrs = validate_field_access(
                        ref, ent_hint, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.DISTINCT:
            if args.get("fields"):
                for ref in args["fields"]:
                    _, _, ferrs = validate_field_access(
                        ref, ent_hint, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.GROUP:
            gbs = args.get("group_by")
            if not gbs:
                errors.append(f"Node '{nid}' (group): requires non-empty 'group_by' list.")
            else:
                for ref in gbs:
                    _, _, ferrs = validate_field_access(
                        ref, ent_hint, capability="aggregatable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                    )
                    errors.extend(ferrs)

        elif op == OperationType.SET_OPERATION:
            if args.get("set_op") not in _SET_OPS:
                errors.append(f"Node '{nid}' (set_operation): invalid set_op {args.get('set_op')!r}.")

        # ------------------------------------------------------------------
        # Analytical operations (7)
        # ------------------------------------------------------------------
        elif op == OperationType.AGGREGATE:
            cu = args.get("count_unit")
            mu = args.get("metric_unit")
            # Correction 1: Enforce EXACTLY ONE of count_unit or metric_unit (no ambiguity).
            if (cu is None) == (mu is None):
                errors.append(
                    f"Node '{nid}' (aggregate): requires EXACTLY ONE of 'count_unit' or 'metric_unit' (not both or neither)."
                )
            if cu is not None and cu not in _COUNT_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid count_unit '{cu}'.")
            if mu is not None and mu not in _METRIC_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid metric_unit '{mu}'.")
            if args.get("aggregate_fn") is not None and args["aggregate_fn"] not in _AGG_FNS:
                errors.append(f"Node '{nid}' (aggregate): invalid aggregate_fn '{args['aggregate_fn']}'.")
            if args.get("association_scope") is not None and args["association_scope"] not in _ASSOC_SCOPES:
                errors.append(f"Node '{nid}' (aggregate): invalid association_scope '{args['association_scope']}'.")
            if args.get("field") is not None:
                _, _, ferrs = validate_field_access(
                    args["field"], ent_hint, capability="aggregatable", node_id=nid, op_name=op.value, caller_scope=effective_scope
                )
                errors.extend(ferrs)

        elif op == OperationType.HAVING:
            field_ref = args.get("field")
            pred_op_raw = args.get("predicate_op")
            if not field_ref or not pred_op_raw:
                errors.append(f"Node '{nid}' (having): requires 'field' (or produced metric alias) and 'predicate_op'.")
            elif pred_op_raw not in _PRED_OPS:
                errors.append(f"Node '{nid}' (having): unsupported predicate_op '{pred_op_raw}'.")
            else:
                upstream_metrics = _upstream_produced_metrics(nodes_by_id[inputs[0]]) if inputs else {}
                fspec, resolved_type, ferrs = validate_field_access(
                    field_ref,
                    ent_hint,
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
            upstream_metrics = _upstream_produced_metrics(nodes_by_id[inputs[0]]) if inputs else {"count": FieldDataType.INTEGER}
            if not rb:
                errors.append(f"Node '{nid}' (rank): requires explicit 'ranking_basis'.")
            else:
                _, _, ferrs = validate_field_access(
                    rb,
                    ent_hint,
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
                    ent_hint,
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
            if cm is not None and cm not in _COMPARISON_MODES:
                errors.append(f"Node '{nid}' (compare): invalid comparison_mode {cm!r}.")
            if len(inputs) == 2:
                la = nodes_by_id[inputs[0]]["args"]
                ra = nodes_by_id[inputs[1]]["args"]
                if la.get("count_unit") and ra.get("count_unit") and la["count_unit"] != ra["count_unit"]:
                    errors.append(
                        f"Node '{nid}' (compare): incompatible count_unit values '{la['count_unit']}' vs '{ra['count_unit']}'."
                    )
                if la.get("metric_unit") and ra.get("metric_unit") and la["metric_unit"] != ra["metric_unit"]:
                    errors.append(
                        f"Node '{nid}' (compare): incompatible metric_unit values '{la['metric_unit']}' vs '{ra['metric_unit']}'."
                    )
                if (
                    la.get("association_scope")
                    and ra.get("association_scope")
                    and la["association_scope"] != ra["association_scope"]
                ):
                    errors.append(
                        f"Node '{nid}' (compare): incompatible association_scope '{la['association_scope']}' vs '{ra['association_scope']}'."
                    )

        elif op == OperationType.COMPUTE:
            dop = args.get("derived_op")
            if dop not in _DERIVED_OPS:
                errors.append(f"Node '{nid}' (compute): invalid derived_op {dop!r}.")
            if args.get("metric_unit") is not None and args["metric_unit"] not in _METRIC_UNITS:
                errors.append(f"Node '{nid}' (compute): invalid metric_unit '{args['metric_unit']}'.")
            if args.get("count_unit") is not None:
                errors.append(
                    f"Node '{nid}' (compute): use 'metric_unit' (not 'count_unit') for derived compute results."
                )

        elif op == OperationType.SORT:
            fref = args.get("field")
            upstream_metrics = _upstream_produced_metrics(nodes_by_id[inputs[0]]) if inputs else {}
            if not fref:
                errors.append(f"Node '{nid}' (sort): requires 'field' or produced metric alias.")
            else:
                _, _, ferrs = validate_field_access(
                    fref,
                    ent_hint,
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
                        ref, ent_hint, capability="projectable", node_id=nid, op_name=op.value, caller_scope=effective_scope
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
