"""Layer 1 — Flat, shallow, Ollama/llama.cpp-friendly Planner JSON Schema contract.

Constraints honored:
  - `additionalProperties: false` on every object.
  - Zero `oneOf`, `not`, `if/then/else`, recursive schemas, or numeric/length
    JSON Schema keywords (`minimum`, `maximum`, `minLength`).
  - Optional arguments are explicitly nullable (`["<type>", "null"]`).
  - Bounds and cross-field rules are enforced strictly in pure-Python validators.
"""

from __future__ import annotations

from typing import Any

from .types import (
    DomainState,
    OperationType,
    ResultType,
)

PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["plan_id", "domain_state", "output_node_id", "nodes"],
    "properties": {
        "plan_id": {"type": "string"},
        "domain_state": {
            "type": "string",
            "enum": [s.value for s in DomainState],
        },
        "output_node_id": {"type": ["string", "null"]},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "op", "inputs", "args", "output_type"],
                "properties": {
                    "id": {"type": "string"},
                    "op": {
                        "type": "string",
                        "enum": [o.value for o in OperationType],
                    },
                    "inputs": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "output_type": {
                        "type": "string",
                        "enum": [t.value for t in ResultType],
                    },
                    "args": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "entity": {"type": ["string", "null"]},
                            "field": {"type": ["string", "null"]},
                            "predicate_op": {"type": ["string", "null"]},
                            "value": {},
                            "query": {"type": ["string", "null"]},
                            "relationship": {"type": ["string", "null"]},
                            "direction": {"type": ["string", "null"]},
                            "depth": {"type": ["integer", "null"]},
                            "min_count": {"type": ["integer", "null"]},
                            "max_count": {"type": ["integer", "null"]},
                            "author_role": {"type": ["string", "null"]},
                            "topic_match_basis": {"type": ["string", "null"]},
                            "association_scope": {"type": ["string", "null"]},
                            "count_unit": {"type": ["string", "null"]},
                            "metric_unit": {"type": ["string", "null"]},
                            "aggregate_fn": {"type": ["string", "null"]},
                            "derived_op": {"type": ["string", "null"]},
                            "set_op": {"type": ["string", "null"]},
                            "group_by": {
                                "type": ["array", "null"],
                                "items": {"type": "string"},
                            },
                            "fields": {
                                "type": ["array", "null"],
                                "items": {"type": "string"},
                            },
                            "include_zero_entities": {"type": ["boolean", "null"]},
                            "requested_k": {"type": ["integer", "null"]},
                            "include_ties": {"type": ["boolean", "null"]},
                            "secondary_sort": {"type": ["string", "null"]},
                            "descending": {"type": ["boolean", "null"]},
                            "limit": {"type": ["integer", "null"]},
                            "match_quality": {"type": ["string", "null"]},
                            "search_mode": {"type": ["string", "null"]},
                            "join_mode": {"type": ["string", "null"]},
                            "comparison_mode": {"type": ["string", "null"]},
                            "explain_target": {"type": ["string", "null"]},
                            "relative_amount": {"type": ["integer", "null"]},
                            "relative_unit": {"type": ["string", "null"]},
                            "relative_direction": {"type": ["string", "null"]},
                            "left_ref": {"type": ["string", "null"]},
                            "right_ref": {"type": ["string", "null"]},
                            "constant": {"type": ["number", "null"]},
                            "ranking_basis": {"type": ["string", "null"]},
                        },
                    },
                },
            },
        },
    },
}

PLAN_TOP_LEVEL_KEYS: frozenset[str] = frozenset(PLANNER_JSON_SCHEMA["properties"].keys())
PLAN_REQUIRED_KEYS: frozenset[str] = frozenset(PLANNER_JSON_SCHEMA["required"])
NODE_ALLOWED_KEYS: frozenset[str] = frozenset(PLANNER_JSON_SCHEMA["properties"]["nodes"]["items"]["properties"].keys())
NODE_REQUIRED_KEYS: frozenset[str] = frozenset(PLANNER_JSON_SCHEMA["properties"]["nodes"]["items"]["required"])
NODE_ARG_KEYS: frozenset[str] = frozenset(
    PLANNER_JSON_SCHEMA["properties"]["nodes"]["items"]["properties"]["args"]["properties"].keys()
)
