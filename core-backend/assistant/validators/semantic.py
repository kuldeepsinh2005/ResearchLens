"""Semantic validator for Query IR composition, registries, predicates, and budgets."""

from __future__ import annotations

from typing import Any

from assistant.config import MAX_TRAVERSAL_DEPTH
from assistant.expressions import PredicateOperator, validate_predicate_operand
from assistant.ir import OPERATION_SPECS
from assistant.registries import get_entity, get_field, get_relationship
from assistant.types import (
    AggregateFunction,
    AssociationScope,
    AuthorRole,
    CountUnit,
    DerivedOperator,
    MatchQuality,
    MetricUnit,
    OperationType,
    ResultType,
    SetOperator,
    TopicMatchBasis,
)

_COUNT_UNITS = frozenset(u.value for u in CountUnit)
_METRIC_UNITS = frozenset(u.value for u in MetricUnit)
_ASSOC_SCOPES = frozenset(s.value for s in AssociationScope)
_AUTHOR_ROLES = frozenset(r.value for r in AuthorRole)
_TOPIC_BASES = frozenset(b.value for b in TopicMatchBasis)
_MATCH_QUALITIES = frozenset(m.value for m in MatchQuality)
_AGG_FNS = frozenset(f.value for f in AggregateFunction)
_DERIVED_OPS = frozenset(d.value for d in DerivedOperator)
_SET_OPS = frozenset(s.value for s in SetOperator)
_PRED_OPS = frozenset(p.value for p in PredicateOperator)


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
            memo[nid] = rel.target_entity
            return memo[nid]
    for dep in node.get("inputs") or []:
        if dep in nodes_by_id:
            ent = _infer_entity_for_node(dep, nodes_by_id, memo)
            if ent:
                memo[nid] = ent
                return ent
    memo[nid] = None
    return None


def _resolve_field_spec(field_ref: str, entity_hint: str | None):
    if "." in field_ref:
        ent, fname = field_ref.split(".", 1)
        return get_field(ent, fname)
    if entity_hint:
        return get_field(entity_hint, field_ref)
    return None


def validate_semantic(raw_plan: dict[str, Any], topo_order: tuple[str, ...]) -> list[str]:
    """Validate operation composition, allowlisted registries, operands, and policies."""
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
        if out_type != spec.output_type:
            errors.append(
                f"Node '{nid}' ({op.value}): output_type must be '{spec.output_type.value}', got '{out_type.value}'."
            )

        # Input type & factual-only guard (SuggestionSet cannot enter factual ops!)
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

        # Operation-specific rules
        if op in {OperationType.SCAN, OperationType.RESOLVE_ENTITY}:
            ent_name = args.get("entity")
            if not ent_name or not get_entity(ent_name):
                errors.append(f"Node '{nid}' ({op.value}): must reference an allowlisted entity.")

        if op == OperationType.SEARCH:
            ent_name = args.get("entity")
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

        if op == OperationType.FILTER:
            field_ref = args.get("field")
            pred_op_raw = args.get("predicate_op")
            if not field_ref or not pred_op_raw:
                errors.append(f"Node '{nid}' (filter): requires 'field' and 'predicate_op'.")
            elif pred_op_raw not in _PRED_OPS:
                errors.append(f"Node '{nid}' (filter): unsupported predicate_op '{pred_op_raw}'.")
            else:
                fspec = _resolve_field_spec(field_ref, ent_hint)
                if not fspec:
                    errors.append(f"Node '{nid}' (filter): unregistered field '{field_ref}'.")
                elif not fspec.filterable:
                    errors.append(f"Node '{nid}' (filter): field '{fspec.entity}.{fspec.logical_name}' is not filterable.")
                else:
                    errors.extend(
                        validate_predicate_operand(
                            PredicateOperator(pred_op_raw),
                            args.get("value"),
                            fspec.data_type,
                            nullable=fspec.nullable,
                            allowed_enum_values=fspec.enum_values,
                        )
                    )

        if op == OperationType.TRAVERSE:
            rel_name = args.get("relationship")
            rel = get_relationship(rel_name) if rel_name else None
            if not rel:
                errors.append(f"Node '{nid}' (traverse): unregistered relationship {rel_name!r}.")
            else:
                direction = args.get("direction")
                if direction is not None and direction not in rel.allowed_directions:
                    errors.append(
                        f"Node '{nid}' (traverse): direction '{direction}' not allowed for '{rel.name}'."
                    )
                depth = args.get("depth")
                if depth is not None and (depth < 1 or depth > min(rel.max_depth, MAX_TRAVERSAL_DEPTH)):
                    errors.append(
                        f"Node '{nid}' (traverse): depth {depth} out of range 1..{min(rel.max_depth, MAX_TRAVERSAL_DEPTH)}."
                    )
                arole = args.get("author_role")
                if arole is not None and arole not in _AUTHOR_ROLES:
                    errors.append(f"Node '{nid}' (traverse): invalid author_role {arole!r}.")

        if op == OperationType.AGGREGATE:
            cu = args.get("count_unit")
            mu = args.get("metric_unit")
            if not cu and not mu:
                errors.append(f"Node '{nid}' (aggregate): requires explicit 'count_unit' or 'metric_unit'.")
            elif cu is not None and cu not in _COUNT_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid count_unit '{cu}'.")
            elif mu is not None and mu not in _METRIC_UNITS:
                errors.append(f"Node '{nid}' (aggregate): invalid metric_unit '{mu}'.")
            afn = args.get("aggregate_fn")
            if afn is not None and afn not in _AGG_FNS:
                errors.append(f"Node '{nid}' (aggregate): invalid aggregate_fn '{afn}'.")
            asc = args.get("association_scope")
            if asc is not None and asc not in _ASSOC_SCOPES:
                errors.append(f"Node '{nid}' (aggregate): invalid association_scope '{asc}'.")

        if op == OperationType.RANK:
            if not args.get("ranking_basis"):
                errors.append(f"Node '{nid}' (rank): requires explicit 'ranking_basis'.")
            rk = args.get("requested_k")
            if rk is not None and rk < 1:
                errors.append(f"Node '{nid}' (rank): 'requested_k' must be >= 1.")

        if op == OperationType.LIMIT:
            lim = args.get("limit")
            if lim is None or lim < 1:
                errors.append(f"Node '{nid}' (limit): requires integer 'limit' >= 1.")

        if op == OperationType.SET_OPERATION:
            sop = args.get("set_op")
            if sop not in _SET_OPS:
                errors.append(f"Node '{nid}' (set_operation): invalid set_op {sop!r}.")

        if op == OperationType.COMPUTE:
            dop = args.get("derived_op")
            if dop not in _DERIVED_OPS:
                errors.append(f"Node '{nid}' (compute): invalid derived_op {dop!r}.")

        if op == OperationType.PROJECT:
            flds = args.get("fields")
            if not flds:
                errors.append(f"Node '{nid}' (project): requires non-empty 'fields' list.")
            else:
                for ref in flds:
                    fspec = _resolve_field_spec(ref, ent_hint)
                    if not fspec:
                        errors.append(f"Node '{nid}' (project): unregistered field '{ref}'.")
                    elif not fspec.projectable:
                        errors.append(f"Node '{nid}' (project): field '{fspec.entity}.{fspec.logical_name}' is not projectable.")

        if op == OperationType.GROUP:
            gbs = args.get("group_by")
            if not gbs:
                errors.append(f"Node '{nid}' (group): requires non-empty 'group_by' list.")
            else:
                for ref in gbs:
                    fspec = _resolve_field_spec(ref, ent_hint)
                    if not fspec:
                        errors.append(f"Node '{nid}' (group): unregistered field '{ref}'.")
                    elif not fspec.aggregatable:
                        errors.append(f"Node '{nid}' (group): field '{fspec.entity}.{fspec.logical_name}' is not groupable.")

        if op == OperationType.FILTER and args.get("relative_amount") is not None:
            if args["relative_amount"] <= 0:
                errors.append(f"Node '{nid}': 'relative_amount' must be > 0.")

    return errors
