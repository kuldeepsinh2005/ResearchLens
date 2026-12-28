"""Query IR Compiler: Layer 1 planner JSON -> validated immutable Layer 2 QueryPlan DAG."""

from __future__ import annotations

import json
from typing import Any

from .ir import QueryNode, QueryPlan
from .types import CallerScope, DomainState, OperationType, ResultType
from .validators import validate_security, validate_semantic, validate_structural


class QueryPlanValidationError(ValueError):
    """Raised when a Layer 1 planner JSON fails structural, security, or semantic validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("; ".join(errors))


def compile_plan(
    raw_plan: dict[str, Any] | str,
    *,
    caller_scope: CallerScope | None = None,
) -> QueryPlan:
    """Validate and compile a Layer 1 planner dict/JSON string into an immutable QueryPlan."""
    if isinstance(raw_plan, str):
        try:
            parsed = json.loads(raw_plan)
        except json.JSONDecodeError as exc:
            raise QueryPlanValidationError([f"Invalid JSON: {exc.msg}"]) from exc
    else:
        parsed = raw_plan

    struct_errors, topo_order = validate_structural(parsed)
    sec_errors = validate_security(parsed) if isinstance(parsed, dict) else []
    if struct_errors or sec_errors:
        raise QueryPlanValidationError(struct_errors + sec_errors)

    effective_scope = caller_scope or CallerScope(mode="PUBLIC")
    sem_errors = validate_semantic(parsed, topo_order, caller_scope=effective_scope)
    if sem_errors:
        raise QueryPlanValidationError(sem_errors)

    nodes_by_id = {n["id"]: n for n in parsed["nodes"]}
    compiled_nodes: list[QueryNode] = []
    for nid in topo_order:
        raw_node = nodes_by_id[nid]
        deps = tuple(raw_node["inputs"])
        dep_types = tuple(ResultType(nodes_by_id[d]["output_type"]) for d in deps)
        compiled_nodes.append(
            QueryNode(
                node_id=nid,
                op_type=OperationType(raw_node["op"]),
                inputs=deps,
                args={k: v for k, v in raw_node["args"].items() if v is not None},
                input_types=dep_types,
                output_type=ResultType(raw_node["output_type"]),
            )
        )

    return QueryPlan(
        plan_id=parsed["plan_id"],
        domain_state=DomainState(parsed["domain_state"]),
        caller_scope=caller_scope or CallerScope(mode="PUBLIC"),
        nodes=tuple(compiled_nodes),
        topological_order=topo_order,
        output_node_id=parsed["output_node_id"],
    )
