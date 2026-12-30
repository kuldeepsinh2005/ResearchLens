"""Pure-Python structural and DAG validator for Layer 1 planner JSON."""

from __future__ import annotations

import math
from typing import Any

from assistant.config import MAX_DAG_NODES, MAX_GROUP_BY_FIELDS, MAX_PROJECT_FIELDS
from assistant.planner_schema import (
    NODE_ALLOWED_KEYS,
    NODE_ARG_KEYS,
    NODE_REQUIRED_KEYS,
    PLAN_REQUIRED_KEYS,
    PLAN_TOP_LEVEL_KEYS,
)
from assistant.types import DomainState, OperationType, ResultType

_VALID_DOMAIN_STATES = frozenset(s.value for s in DomainState)
_NON_ANSWERABLE_STATES = frozenset(s.value for s in DomainState if s != DomainState.IN_DOMAIN_ANSWERABLE)
_VALID_OPS = frozenset(o.value for o in OperationType)
_VALID_RESULT_TYPES = frozenset(t.value for t in ResultType)

OP_ALLOWED_ARG_KEYS: dict[OperationType, frozenset[str]] = {
    OperationType.SCAN: frozenset({"entity"}),
    OperationType.RESOLVE_ENTITY: frozenset({"entity", "query"}),
    OperationType.SEARCH: frozenset({"entity", "query", "search_mode", "topic_match_basis", "match_quality"}),
    OperationType.FILTER: frozenset({"field", "predicate_op", "value", "relative_amount", "relative_unit", "relative_direction"}),
    OperationType.TRAVERSE: frozenset({"relationship", "direction", "depth", "author_role", "min_count", "max_count"}),
    OperationType.JOIN: frozenset({"relationship", "join_mode", "direction"}),
    OperationType.PROJECT: frozenset({"fields"}),
    OperationType.DISTINCT: frozenset({"fields"}),
    OperationType.GROUP: frozenset({"group_by", "include_zero_entities"}),
    OperationType.SET_OPERATION: frozenset({"set_op"}),
    OperationType.AGGREGATE: frozenset({"count_unit", "metric_unit", "aggregate_fn", "field", "association_scope", "include_zero_entities"}),
    OperationType.HAVING: frozenset({"field", "predicate_op", "value", "count_unit", "metric_unit", "association_scope"}),
    OperationType.RANK: frozenset({"ranking_basis", "secondary_sort", "requested_k", "include_ties", "descending", "count_unit", "metric_unit", "association_scope"}),
    OperationType.COMPARE: frozenset({"comparison_mode"}),
    OperationType.COMPUTE: frozenset({"derived_op", "left_ref", "right_ref", "constant", "metric_unit"}),
    OperationType.SORT: frozenset({"field", "descending", "count_unit", "metric_unit", "association_scope"}),
    OperationType.LIMIT: frozenset({"limit", "count_unit", "metric_unit", "association_scope"}),
    OperationType.GET_DETAILS: frozenset({"fields", "limit"}),
    OperationType.EXPLAIN_RESULT: frozenset({"explain_target"}),
}

_INT_ARGS = frozenset({"depth", "requested_k", "limit", "relative_amount", "min_count", "max_count"})
_BOOL_ARGS = frozenset({"include_zero_entities", "include_ties", "descending"})
_NUM_ARGS = frozenset({"constant"})
_STR_LIST_ARGS = frozenset({"group_by", "fields"})


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    """Return True for non-bool ints (always finite) and finite floats without raising OverflowError."""
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def validate_structural(raw_plan: Any) -> tuple[list[str], tuple[str, ...]]:
    """Validate Layer 1 JSON shape, strict types, uniqueness, references, and acyclicity.

    Returns `(errors, topological_order)`.
    """
    errors: list[str] = []
    if not isinstance(raw_plan, dict):
        return (["Plan must be a JSON object."], ())

    # Top-level keys
    unknown_top = set(raw_plan.keys()) - PLAN_TOP_LEVEL_KEYS
    if unknown_top:
        errors.append(f"Unknown top-level properties: {sorted(unknown_top)}")
    missing_top = PLAN_REQUIRED_KEYS - set(raw_plan.keys())
    if missing_top:
        errors.append(f"Missing required top-level properties: {sorted(missing_top)}")

    if "plan_id" in raw_plan and (not isinstance(raw_plan["plan_id"], str) or not raw_plan["plan_id"].strip()):
        errors.append("'plan_id' must be a non-empty string.")
    domain_state = raw_plan.get("domain_state")
    if "domain_state" in raw_plan and domain_state not in _VALID_DOMAIN_STATES:
        errors.append(f"Invalid 'domain_state': {domain_state!r}")

    nodes = raw_plan.get("nodes")
    out_id = raw_plan.get("output_node_id")

    if domain_state in _NON_ANSWERABLE_STATES:
        if not isinstance(nodes, list) or len(nodes) != 0:
            errors.append(f"Non-answerable domain_state '{domain_state}' requires empty 'nodes' array.")
        if out_id is not None:
            errors.append(f"Non-answerable domain_state '{domain_state}' requires 'output_node_id' to be null.")
        return (errors, ())

    if not isinstance(nodes, list) or len(nodes) == 0:
        errors.append("'nodes' must be a non-empty array.")
        return (errors, ())
    if len(nodes) > MAX_DAG_NODES:
        errors.append(f"Plan exceeds MAX_DAG_NODES={MAX_DAG_NODES} (got {len(nodes)}).")

    seen_ids: set[str] = set()
    node_inputs: dict[str, list[str]] = {}

    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append(f"nodes[{idx}] must be an object.")
            continue
        unknown_n = set(node.keys()) - NODE_ALLOWED_KEYS
        if unknown_n:
            errors.append(f"nodes[{idx}] has unknown properties: {sorted(unknown_n)}")
        missing_n = NODE_REQUIRED_KEYS - set(node.keys())
        if missing_n:
            errors.append(f"nodes[{idx}] missing required properties: {sorted(missing_n)}")

        nid = node.get("id")
        if not isinstance(nid, str) or not nid.strip():
            errors.append(f"nodes[{idx}].id must be a non-empty string.")
            continue
        if nid in seen_ids:
            errors.append(f"Duplicate node id: '{nid}'.")
            continue
        seen_ids.add(nid)

        op_str = node.get("op")
        if op_str not in _VALID_OPS:
            errors.append(f"Node '{nid}': invalid op {op_str!r}.")
        if node.get("output_type") not in _VALID_RESULT_TYPES:
            errors.append(f"Node '{nid}': invalid output_type {node.get('output_type')!r}.")

        inputs = node.get("inputs")
        if not isinstance(inputs, list) or not all(isinstance(x, str) and x.strip() for x in inputs):
            errors.append(f"Node '{nid}': 'inputs' must be an array of non-empty node ID strings.")
            node_inputs[nid] = []
        else:
            node_inputs[nid] = list(inputs)

        args = node.get("args")
        if not isinstance(args, dict):
            errors.append(f"Node '{nid}': 'args' must be an object.")
        else:
            unknown_a = set(args.keys()) - NODE_ARG_KEYS
            if unknown_a:
                errors.append(f"Node '{nid}': unknown args properties: {sorted(unknown_a)}")
            allowed_for_op = OP_ALLOWED_ARG_KEYS.get(OperationType(op_str)) if op_str in _VALID_OPS else None
            for ak, av in args.items():
                if av is None:
                    continue
                if allowed_for_op is not None and ak not in allowed_for_op:
                    errors.append(f"Node '{nid}': arg '{ak}' is not allowed for op '{op_str}'.")
                if ak in _INT_ARGS and not _is_strict_int(av):
                    errors.append(f"Node '{nid}': arg '{ak}' must be a strict integer (not bool).")
                elif ak in _BOOL_ARGS and not isinstance(av, bool):
                    errors.append(f"Node '{nid}': arg '{ak}' must be a boolean.")
                elif ak in _NUM_ARGS and not _is_finite_number(av):
                    errors.append(f"Node '{nid}': arg '{ak}' must be a finite number (not bool/NaN/Inf).")
                elif ak in _STR_LIST_ARGS:
                    if not isinstance(av, list) or not all(isinstance(s, str) for s in av):
                        errors.append(f"Node '{nid}': arg '{ak}' must be a list of strings.")
                    elif ak == "group_by" and len(av) > MAX_GROUP_BY_FIELDS:
                        errors.append(f"Node '{nid}': 'group_by' exceeds max {MAX_GROUP_BY_FIELDS} fields.")
                    elif ak == "fields" and len(av) > MAX_PROJECT_FIELDS:
                        errors.append(f"Node '{nid}': 'fields' exceeds max {MAX_PROJECT_FIELDS} fields.")
                elif ak == "value":
                    continue
                elif ak not in (_INT_ARGS | _BOOL_ARGS | _NUM_ARGS | _STR_LIST_ARGS) and not isinstance(av, str):
                    errors.append(f"Node '{nid}': arg '{ak}' must be a string or null.")

    # Check output_node_id & dangling references
    if not isinstance(out_id, str) or out_id not in seen_ids:
        errors.append(f"Invalid 'output_node_id': {out_id!r} not found in nodes.")

    for nid, deps in node_inputs.items():
        for dep in deps:
            if dep == nid:
                errors.append(f"Self-cycle detected on node '{nid}'.")
            elif dep not in seen_ids:
                errors.append(f"Node '{nid}' references unknown input node '{dep}'.")

    if errors:
        return (errors, ())

    # Topological sort (Kahn's algorithm) to detect cycles and determine dependency order
    in_degree: dict[str, int] = {nid: 0 for nid in node_inputs}
    dependents: dict[str, list[str]] = {nid: [] for nid in node_inputs}
    for nid, deps in node_inputs.items():
        for dep in deps:
            in_degree[nid] += 1
            dependents[dep].append(nid)

    queue = [nid for nid, deg in in_degree.items() if deg == 0]
    topo: list[str] = []
    while queue:
        cur = queue.pop(0)
        topo.append(cur)
        for nxt in dependents[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo) != len(node_inputs):
        errors.append("Cycle detected in Query IR DAG.")
        return (errors, ())

    return (errors, tuple(topo))
