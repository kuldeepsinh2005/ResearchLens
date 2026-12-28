"""Layer 2 — Deeply immutable typed declarative Query IR DAG contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .types import (
    CallerScope,
    DomainState,
    OperationType,
    ResultType,
)


def deep_freeze(value: Any) -> Any:
    """Recursively freeze dicts/lists/sets so compiled QueryPlans cannot be mutated."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: deep_freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(deep_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(deep_freeze(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(deep_freeze(v) for v in value)
    return value


def deep_thaw(value: Any) -> Any:
    """Convert deeply frozen IR containers back into plain JSON-serializable structures."""
    if isinstance(value, Mapping):
        return {k: deep_thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [deep_thaw(v) for v in value]
    if isinstance(value, frozenset):
        return [deep_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class OperationSpec:
    """Declared input/output contract for a single Query IR operation."""

    op_type: OperationType
    accepted_inputs: frozenset[ResultType]
    output_type: ResultType
    min_inputs: int = 0
    max_inputs: int = 1
    requires_factual_inputs: bool = True
    allowed_output_types: frozenset[ResultType] = frozenset()

    def __post_init__(self) -> None:
        if not self.allowed_output_types:
            object.__setattr__(self, "allowed_output_types", frozenset({self.output_type}))


OPERATION_SPECS: dict[OperationType, OperationSpec] = {
    # Source (3)
    OperationType.SCAN: OperationSpec(OperationType.SCAN, frozenset(), ResultType.ENTITY_SET, 0, 0, False),
    OperationType.RESOLVE_ENTITY: OperationSpec(OperationType.RESOLVE_ENTITY, frozenset(), ResultType.RESOLUTION_RESULT, 0, 0, False),
    OperationType.SEARCH: OperationSpec(
        OperationType.SEARCH,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET}),
        ResultType.ENTITY_SET,
        0,
        1,
        False,
        allowed_output_types=frozenset({ResultType.ENTITY_SET, ResultType.SUGGESTION_SET}),
    ),
    # Relational (7)
    OperationType.FILTER: OperationSpec(
        OperationType.FILTER,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RECORD_SET,
        1,
        1,
    ),
    OperationType.TRAVERSE: OperationSpec(
        OperationType.TRAVERSE,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RELATIONSHIP_SET,
        1,
        1,
    ),
    OperationType.JOIN: OperationSpec(
        OperationType.JOIN,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RECORD_SET,
        2,
        2,
    ),
    OperationType.PROJECT: OperationSpec(
        OperationType.PROJECT,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RECORD_SET,
        1,
        1,
    ),
    OperationType.DISTINCT: OperationSpec(
        OperationType.DISTINCT,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RECORD_SET,
        1,
        1,
    ),
    OperationType.GROUP: OperationSpec(
        OperationType.GROUP,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.GROUPED_RESULT,
        1,
        1,
    ),
    OperationType.SET_OPERATION: OperationSpec(
        OperationType.SET_OPERATION,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET}),
        ResultType.RECORD_SET,
        2,
        2,
    ),
    # Analytical (7)
    OperationType.AGGREGATE: OperationSpec(
        OperationType.AGGREGATE,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET, ResultType.GROUPED_RESULT}),
        ResultType.AGGREGATE_RESULT,
        1,
        1,
    ),
    OperationType.HAVING: OperationSpec(
        OperationType.HAVING,
        frozenset({ResultType.GROUPED_RESULT, ResultType.AGGREGATE_RESULT}),
        ResultType.GROUPED_RESULT,
        1,
        1,
    ),
    OperationType.RANK: OperationSpec(
        OperationType.RANK,
        frozenset({ResultType.GROUPED_RESULT, ResultType.AGGREGATE_RESULT, ResultType.RECORD_SET, ResultType.ENTITY_SET}),
        ResultType.RANKED_RESULT,
        1,
        1,
    ),
    OperationType.COMPARE: OperationSpec(
        OperationType.COMPARE,
        frozenset({ResultType.AGGREGATE_RESULT, ResultType.SCALAR_RESULT, ResultType.GROUPED_RESULT, ResultType.RANKED_RESULT}),
        ResultType.COMPARISON_RESULT,
        2,
        2,
    ),
    OperationType.COMPUTE: OperationSpec(
        OperationType.COMPUTE,
        frozenset({ResultType.AGGREGATE_RESULT, ResultType.SCALAR_RESULT, ResultType.GROUPED_RESULT, ResultType.COMPARISON_RESULT}),
        ResultType.SCALAR_RESULT,
        1,
        2,
    ),
    OperationType.SORT: OperationSpec(
        OperationType.SORT,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET, ResultType.GROUPED_RESULT, ResultType.RANKED_RESULT}),
        ResultType.RECORD_SET,
        1,
        1,
    ),
    OperationType.LIMIT: OperationSpec(
        OperationType.LIMIT,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET, ResultType.RANKED_RESULT, ResultType.GROUPED_RESULT}),
        ResultType.RECORD_SET,
        1,
        1,
    ),
    # Evidence (2)
    OperationType.GET_DETAILS: OperationSpec(
        OperationType.GET_DETAILS,
        frozenset({ResultType.ENTITY_SET, ResultType.RECORD_SET, ResultType.RELATIONSHIP_SET, ResultType.RANKED_RESULT, ResultType.RESOLUTION_RESULT}),
        ResultType.RECORD_SET,
        1,
        1,
        False,
    ),
    OperationType.EXPLAIN_RESULT: OperationSpec(
        OperationType.EXPLAIN_RESULT,
        frozenset(ResultType),
        ResultType.RECORD_SET,
        1,
        1,
        False,
    ),
}


@dataclass(frozen=True)
class QueryNode:
    """Deeply immutable compiled Query IR DAG node."""

    node_id: str
    op_type: OperationType
    inputs: tuple[str, ...]
    args: Mapping[str, Any]
    input_types: tuple[ResultType, ...]
    output_type: ResultType
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "input_types", tuple(self.input_types))
        object.__setattr__(self, "args", deep_freeze(self.args))
        object.__setattr__(self, "metadata", deep_freeze(self.metadata))


@dataclass(frozen=True)
class QueryPlan:
    """Deeply immutable validated Layer 2 Query IR DAG."""

    plan_id: str
    domain_state: DomainState
    caller_scope: CallerScope
    nodes: tuple[QueryNode, ...]
    topological_order: tuple[str, ...]
    output_node_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "topological_order", tuple(self.topological_order))
        object.__setattr__(self, "metadata", deep_freeze(self.metadata))

    def node_map(self) -> dict[str, QueryNode]:
        return {n.node_id: n for n in self.nodes}

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "domain_state": self.domain_state.value,
            "caller_scope": {"mode": self.caller_scope.mode},
            "topological_order": list(self.topological_order),
            "output_node_id": self.output_node_id,
            "metadata": deep_thaw(self.metadata),
            "nodes": [
                {
                    "id": n.node_id,
                    "op": n.op_type.value,
                    "inputs": list(n.inputs),
                    "input_types": [t.value for t in n.input_types],
                    "output_type": n.output_type.value,
                    "args": deep_thaw(n.args),
                    "metadata": deep_thaw(n.metadata),
                }
                for n in self.nodes
            ],
        }
