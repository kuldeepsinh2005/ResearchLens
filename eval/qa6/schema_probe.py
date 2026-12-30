"""Experiment H — Full 19-operation per-op `anyOf` discriminated JSON Schema probe.

Derives allowed entities, relationships, arg keys, and enums directly from QA-2 registries
and `assistant.validators.structural.OP_ALLOWED_ARG_KEYS` without inventing any argument.
Includes an isolated `nodes`-before-`output_node_id` property-ordering variant.
Does NOT modify production `PLANNER_JSON_SCHEMA` or QA-2 validators.
"""

from __future__ import annotations

import json
import time
from typing import Any

from django.utils import timezone

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import PredicateOperator, RelativeDateUnit
from assistant.ollama_client import (
    OllamaPlannerError,
    call_ollama_chat_json,
    get_ollama_planner_config,
)
from assistant.planner import build_system_prompt
from assistant.planner_schema import PLANNER_JSON_SCHEMA
from assistant.registries import ALLOWED_ENTITIES, RELATIONSHIP_REGISTRY
from assistant.session_context import validate_plan_uuids
from assistant.types import (
    AggregateFunction,
    AssociationScope,
    AuthorRole,
    CallerScope,
    CountUnit,
    DerivedOperator,
    DomainState,
    MetricUnit,
    OperationType,
    ResultType,
    SearchMode,
    SetOperator,
    TopicMatchBasis,
)
from assistant.validators.structural import OP_ALLOWED_ARG_KEYS, validate_structural

from oracle import check_semantic_plan_equivalence

ALL_19_OPS: tuple[str, ...] = tuple(o.value for o in OperationType)


def _arg_property_schema(arg_name: str) -> dict[str, Any]:
    """Exact JSON Schema type/enum matching QA-2 `structural.py` + registry enums."""
    entity_enum = sorted(ALLOWED_ENTITIES.keys())
    rel_enum = sorted(RELATIONSHIP_REGISTRY.keys())
    enum_map: dict[str, list[str]] = {
        "entity": entity_enum,
        "relationship": rel_enum,
        "predicate_op": sorted(p.value for p in PredicateOperator),
        "relative_unit": sorted(u.value for u in RelativeDateUnit),
        "relative_direction": ["current_calendar_year", "past"],
        "direction": ["forward", "reverse", "both"],
        "author_role": sorted(r.value for r in AuthorRole),
        "topic_match_basis": sorted(b.value for b in TopicMatchBasis),
        "association_scope": sorted(s.value for s in AssociationScope),
        "count_unit": sorted(u.value for u in CountUnit),
        "metric_unit": sorted(u.value for u in MetricUnit),
        "aggregate_fn": sorted(a.value for a in AggregateFunction),
        "derived_op": sorted(d.value for d in DerivedOperator),
        "set_op": sorted(s.value for s in SetOperator),
        "search_mode": sorted(m.value for m in SearchMode),
    }
    if arg_name == "value":
        return {}
    if arg_name in enum_map:
        return {"type": ["string", "null"], "enum": [*enum_map[arg_name], None]}
    if arg_name in {"depth", "requested_k", "limit", "relative_amount"}:
        return {"type": ["integer", "null"]}
    if arg_name in {"include_zero_entities", "include_ties", "descending"}:
        return {"type": ["boolean", "null"]}
    if arg_name == "constant":
        return {"type": ["number", "null"]}
    if arg_name in {"group_by", "fields"}:
        return {"type": ["array", "null"], "items": {"type": "string"}}
    return {"type": ["string", "null"]}


def build_discriminated_anyof_schema(*, nodes_before_output: bool = False) -> dict[str, Any]:
    """Construct a complete 19-operation `anyOf` Query IR schema from QA-2 registries."""
    branches: list[dict[str, Any]] = []
    # Minimal op-specific required keys grounded in QA-2 contracts (optional fields stay nullable).
    op_required_args: dict[OperationType, list[str]] = {
        OperationType.SCAN: ["entity"],
        OperationType.RESOLVE_ENTITY: ["entity", "query"],
        OperationType.SEARCH: ["entity", "query", "search_mode"],
        OperationType.FILTER: ["field", "predicate_op"],
        OperationType.TRAVERSE: ["relationship"],
        OperationType.JOIN: ["relationship"],
        OperationType.PROJECT: ["fields"],
        OperationType.DISTINCT: [],
        OperationType.GROUP: ["group_by"],
        OperationType.SET_OPERATION: ["set_op"],
        OperationType.AGGREGATE: [],
        OperationType.HAVING: ["field", "predicate_op"],
        OperationType.RANK: ["requested_k"],
        OperationType.COMPARE: ["comparison_mode"],
        OperationType.COMPUTE: ["derived_op"],
        OperationType.SORT: ["field"],
        OperationType.LIMIT: ["limit"],
        OperationType.GET_DETAILS: [],
        OperationType.EXPLAIN_RESULT: ["explain_target"],
    }

    for op_enum in OperationType:
        allowed_keys = sorted(OP_ALLOWED_ARG_KEYS[op_enum])
        arg_props = {ak: _arg_property_schema(ak) for ak in allowed_keys}
        req_args = [rk for rk in op_required_args[op_enum] if rk in arg_props]
        for rk in req_args:
            # Required string args must be non-null when required.
            if isinstance(arg_props[rk].get("type"), list) and "null" in arg_props[rk]["type"]:
                non_null_types = [t for t in arg_props[rk]["type"] if t != "null"]
                prop_copy = dict(arg_props[rk])
                prop_copy["type"] = non_null_types[0] if len(non_null_types) == 1 else non_null_types
                if "enum" in prop_copy:
                    prop_copy["enum"] = [e for e in prop_copy["enum"] if e is not None]
                arg_props[rk] = prop_copy

        branches.append({
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op", "inputs", "args", "output_type"],
            "properties": {
                "id": {"type": "string"},
                "op": {"type": "string", "const": op_enum.value},
                "inputs": {"type": "array", "items": {"type": "string"}},
                "output_type": {"type": "string", "enum": [t.value for t in ResultType]},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": req_args,
                    "properties": arg_props,
                },
            },
        })

    if nodes_before_output:
        props = {
            "plan_id": {"type": "string"},
            "domain_state": {"type": "string", "enum": [s.value for s in DomainState]},
            "nodes": {"type": "array", "items": {"anyOf": branches}},
            "output_node_id": {"type": ["string", "null"]},
        }
        req = ["plan_id", "domain_state", "nodes", "output_node_id"]
    else:
        props = {
            "plan_id": {"type": "string"},
            "domain_state": {"type": "string", "enum": [s.value for s in DomainState]},
            "output_node_id": {"type": ["string", "null"]},
            "nodes": {"type": "array", "items": {"anyOf": branches}},
        }
        req = ["plan_id", "domain_state", "output_node_id", "nodes"]

    return {
        "type": "object",
        "additionalProperties": False,
        "required": req,
        "properties": props,
    }


def validate_layered(
    raw_plan: dict[str, Any],
    *,
    schema: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    """Validate a parsed plan through distinct layers (never substring heuristics)."""
    out: dict[str, Any] = {
        "json_parsed": True,
        "jsonschema_valid": "unavailable",
        "jsonschema_error": None,
        "qa2_structural_valid": False,
        "structural_errors": [],
        "qa2_compile_valid": False,
        "compile_errors": [],
        "qa2_uuid_valid": False,
        "uuid_errors": [],
        "semantic_plan_ok": None,
        "semantic_reasons": [],
    }
    try:
        import jsonschema  # type: ignore

        try:
            jsonschema.validate(instance=raw_plan, schema=schema)
            out["jsonschema_valid"] = True
        except jsonschema.ValidationError as exc:
            out["jsonschema_valid"] = False
            out["jsonschema_error"] = exc.message[:200]
    except ImportError:
        out["jsonschema_valid"] = "unavailable"

    struct_errs, _ = validate_structural(raw_plan)
    out["qa2_structural_valid"] = len(struct_errs) == 0
    out["structural_errors"] = struct_errs[:5]

    caller_scope = CallerScope(mode="PUBLIC")
    compiled = None
    try:
        compiled = compile_plan(raw_plan, caller_scope=caller_scope)
        out["qa2_compile_valid"] = True
    except QueryPlanValidationError as exc:
        out["compile_errors"] = list(exc.errors)[:5]

    if compiled is not None:
        uuid_errs = validate_plan_uuids(compiled, frozenset())
        out["qa2_uuid_valid"] = len(uuid_errs) == 0
        out["uuid_errors"] = uuid_errs[:5]
        if not uuid_errs:
            sem_ok, sem_reasons = check_semantic_plan_equivalence(case, compiled.to_dict())
            out["semantic_plan_ok"] = sem_ok
            out["semantic_reasons"] = sem_reasons
    return out


def _check_nodes_before_output(raw_dict: dict[str, Any]) -> bool | None:
    keys = list(raw_dict.keys())
    if "nodes" in keys and "output_node_id" in keys:
        return keys.index("nodes") < keys.index("output_node_id")
    return None


_MAX_SAVED_PLAN_CHARS = 2400


def _sanitize_bounded_plan(raw_plan: Any) -> dict[str, Any] | str | None:
    if raw_plan is None:
        return None
    if isinstance(raw_plan, dict):
        encoded = json.dumps(raw_plan, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) <= _MAX_SAVED_PLAN_CHARS:
            return raw_plan
        return encoded[:_MAX_SAVED_PLAN_CHARS] + "...[truncated]"
    return str(raw_plan)[:400]


def run_schema_probe(
    cases: list[dict[str, Any]],
    *,
    flat_baseline_by_id: dict[str, dict[str, Any]] | None = None,
    nodes_before_output: bool = True,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Compare full 19-op `anyOf` schema (nodes-before-output variant) vs flat-union baseline."""
    _, default_model, timeout_s = get_ollama_planner_config()
    model = (model_override or default_model).strip()
    sys_prompt = build_system_prompt()
    candidate_schema = build_discriminated_anyof_schema(nodes_before_output=nodes_before_output)
    local_today = timezone.localdate().isoformat()
    results: list[dict[str, Any]] = []
    grammar_accepted_any = False

    for case in cases:
        t0 = time.monotonic()
        user_payload = {
            "question": case["question"],
            "local_today": local_today,
            "time_zone": "Asia/Kolkata",
            "conversation_context": {
                "recent_messages": [],
                "referenced_publication_ids": [],
                "referenced_faculty_ids": [],
                "referenced_department_ids": [],
                "last_interpreted_summary": None,
            },
            "trusted_bindings": [],
        }
        entry: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "schema_accepted": False,
            "json_parsed": False,
            "jsonschema_valid": "unavailable",
            "qa2_structural_valid": False,
            "qa2_compile_valid": False,
            "qa2_uuid_valid": False,
            "semantic_plan_ok": None,
            "semantic_reasons": [],
            "nodes_before_output_in_raw": None,
            "domain_state": None,
            "prompt_eval_count": None,
            "eval_count": None,
            "done_reason": None,
            "latency_ms": None,
            "raw_plan": None,
            "structural_errors": [],
            "compile_errors": [],
            "error": None,
        }
        try:
            raw, usage = call_ollama_chat_json(
                system_prompt=sys_prompt,
                user_payload=user_payload,
                json_schema=candidate_schema,
                remaining_deadline_s=timeout_s,
                timeout_s=timeout_s,
                model=model,
                log_label="planner",
                include_num_predict=False,
            )
            grammar_accepted_any = True
            entry["schema_accepted"] = True
            entry["prompt_eval_count"] = usage.get("prompt_eval_count")
            entry["eval_count"] = usage.get("eval_count")
            entry["done_reason"] = usage.get("done_reason")
            entry["domain_state"] = raw.get("domain_state")
            entry["nodes_before_output_in_raw"] = _check_nodes_before_output(raw)
            entry["raw_plan"] = _sanitize_bounded_plan(raw)
            layered = validate_layered(raw, schema=candidate_schema, case=case)
            entry.update(layered)
        except OllamaPlannerError as exc:
            entry["error"] = f"{exc.code}: {exc}"
        entry["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)

        if flat_baseline_by_id and case["id"] in flat_baseline_by_id:
            fb = flat_baseline_by_id[case["id"]]
            entry["flat_baseline_compile_valid"] = fb.get("compile_valid")
            entry["flat_baseline_semantic_plan_ok"] = fb.get("semantic_plan_ok")
            entry["flat_baseline_latency_ms"] = fb.get("duration_ms")
            entry["flat_baseline_domain_state"] = fb.get("actual_domain_state")
        results.append(entry)

    return {
        "schema_type": "per_op_anyOf_19_ops",
        "nodes_before_output_variant": nodes_before_output,
        "operations_covered": list(ALL_19_OPS),
        "operations_count": len(ALL_19_OPS),
        "production_schema_operations_count": len(PLANNER_JSON_SCHEMA["properties"]["nodes"]["items"]["properties"]["op"]["enum"]),
        "model": model,
        "local_today_used": local_today,
        "subset_size": len(results),
        "grammar_accepted_by_ollama": grammar_accepted_any,
        "json_parsed_count": sum(1 for r in results if r["json_parsed"]),
        "qa2_structural_valid_count": sum(1 for r in results if r["qa2_structural_valid"]),
        "qa2_compile_valid_count": sum(1 for r in results if r["qa2_compile_valid"]),
        "qa2_uuid_valid_count": sum(1 for r in results if r["qa2_uuid_valid"]),
        "semantic_ok_count": sum(1 for r in results if r["semantic_plan_ok"] is True),
        "semantic_den": sum(1 for r in results if r["semantic_plan_ok"] is not None),
        "nodes_before_output_observed_count": sum(1 for r in results if r["nodes_before_output_in_raw"] is True),
        "results": results,
    }
