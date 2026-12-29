"""Experiment H — Isolated per-operation anyOf/oneOf JSON Schema compatibility probe.

Does NOT modify production PLANNER_JSON_SCHEMA or QA-2 validators.
"""

from __future__ import annotations

import time
from typing import Any

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.ollama_client import (
    OllamaPlannerError,
    call_ollama_chat_json,
    get_ollama_planner_config,
)
from assistant.planner import build_system_prompt
from assistant.session_context import validate_plan_uuids
from assistant.types import CallerScope, DomainState, OperationType, ResultType

from oracle import check_semantic_plan_equivalence


def build_discriminated_anyof_schema() -> dict[str, Any]:
    """Build a compact candidate per-operation `anyOf` discriminated Query IR schema."""
    common_props = {
        "id": {"type": "string"},
        "inputs": {"type": "array", "items": {"type": "string"}},
        "output_type": {"type": "string", "enum": [t.value for t in ResultType]},
    }

    def _op_branch(op: str, arg_props: dict[str, Any], required_args: list[str]) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op", "inputs", "args", "output_type"],
            "properties": {
                **common_props,
                "op": {"type": "string", "const": op},
                "args": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": required_args,
                    "properties": arg_props,
                },
            },
        }

    branches = [
        _op_branch("scan", {"entity": {"type": "string", "enum": ["Department", "FacultyProfile", "Publication", "PublicationAuthor"]}}, ["entity"]),
        _op_branch("resolve_entity", {"entity": {"type": "string", "enum": ["Department", "FacultyProfile", "Publication"]}, "query": {"type": "string"}}, ["entity", "query"]),
        _op_branch("search", {
            "entity": {"type": "string", "enum": ["FacultyProfile", "Publication"]},
            "query": {"type": "string"},
            "search_mode": {"type": "string", "enum": ["FACTUAL", "SEMANTIC_SUGGESTION"]},
            "topic_match_basis": {"type": ["string", "null"]},
        }, ["entity", "query", "search_mode"]),
        _op_branch("filter", {
            "field": {"type": "string"},
            "predicate_op": {"type": "string"},
            "value": {},
            "relative_amount": {"type": ["integer", "null"]},
            "relative_unit": {"type": ["string", "null"]},
            "relative_direction": {"type": ["string", "null"]},
        }, ["field", "predicate_op"]),
        _op_branch("traverse", {
            "relationship": {"type": "string"},
            "direction": {"type": ["string", "null"]},
            "depth": {"type": ["integer", "null"]},
            "author_role": {"type": ["string", "null"]},
        }, ["relationship"]),
        _op_branch("group", {"group_by": {"type": "array", "items": {"type": "string"}}}, ["group_by"]),
        _op_branch("aggregate", {
            "aggregate_fn": {"type": ["string", "null"]},
            "count_unit": {"type": ["string", "null"]},
            "metric_unit": {"type": ["string", "null"]},
            "field": {"type": ["string", "null"]},
        }, []),
        _op_branch("rank", {
            "requested_k": {"type": "integer"},
            "descending": {"type": ["boolean", "null"]},
            "include_ties": {"type": ["boolean", "null"]},
            "ranking_basis": {"type": ["string", "null"]},
        }, ["requested_k"]),
        _op_branch("compare", {
            "comparison_mode": {"type": "string"},
            "left_ref": {"type": ["string", "null"]},
            "right_ref": {"type": ["string", "null"]},
        }, ["comparison_mode"]),
        _op_branch("sort", {"field": {"type": "string"}, "descending": {"type": ["boolean", "null"]}}, ["field"]),
        _op_branch("limit", {"limit": {"type": "integer"}}, ["limit"]),
        _op_branch("get_details", {"limit": {"type": ["integer", "null"]}}, []),
        _op_branch("distinct", {}, []),
        _op_branch("set_operation", {"set_op": {"type": "string"}}, ["set_op"]),
        _op_branch("explain_result", {"explain_target": {"type": "string"}}, ["explain_target"]),
    ]

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["plan_id", "domain_state", "output_node_id", "nodes"],
        "properties": {
            "plan_id": {"type": "string"},
            "domain_state": {"type": "string", "enum": [s.value for s in DomainState]},
            "output_node_id": {"type": ["string", "null"]},
            "nodes": {"type": "array", "items": {"anyOf": branches}},
        },
    }


def run_schema_probe(
    cases: list[dict[str, Any]],
    *,
    flat_baseline_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare candidate per-op `anyOf` schema vs flat-union schema on a representative subset."""
    _, model, timeout_s = get_ollama_planner_config()
    sys_prompt = build_system_prompt()
    candidate_schema = build_discriminated_anyof_schema()
    caller_scope = CallerScope(mode="PUBLIC")
    results: list[dict[str, Any]] = []
    grammar_accepted_any = False

    for case in cases:
        t0 = time.monotonic()
        user_payload = {
            "question": case["question"],
            "local_today": "2026-12-29",
            "time_zone": "Asia/Kolkata",
            "conversation_context": {"recent_messages": [], "referenced_publication_ids": [], "referenced_faculty_ids": [], "referenced_department_ids": [], "last_interpreted_summary": None},
            "trusted_bindings": [],
        }
        entry: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "schema_accepted": False,
            "json_valid": False,
            "compile_valid": False,
            "arg_valid": False,
            "semantic_plan_ok": None,
            "semantic_reasons": [],
            "domain_state": None,
            "prompt_eval_count": None,
            "eval_count": None,
            "latency_ms": None,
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
            entry["json_valid"] = True
            entry["prompt_eval_count"] = usage.get("prompt_eval_count")
            entry["eval_count"] = usage.get("eval_count")
            entry["domain_state"] = raw.get("domain_state")
            try:
                compiled = compile_plan(raw, caller_scope=caller_scope)
                uuid_errs = validate_plan_uuids(compiled, frozenset())
                if not uuid_errs:
                    entry["compile_valid"] = True
                    entry["arg_valid"] = True
                    sem_ok, sem_reasons = check_semantic_plan_equivalence(case, compiled.to_dict())
                    entry["semantic_plan_ok"] = sem_ok
                    entry["semantic_reasons"] = sem_reasons
                else:
                    entry["error"] = "; ".join(uuid_errs[:3])
            except QueryPlanValidationError as exc:
                entry["arg_valid"] = not any("arg" in e.lower() or "unexpected" in e.lower() for e in exc.errors)
                entry["error"] = "; ".join(exc.errors[:3])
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

    n = len(results)
    return {
        "schema_type": "per_op_anyOf_discriminated",
        "model": model,
        "subset_size": n,
        "grammar_accepted_by_ollama": grammar_accepted_any,
        "json_valid_count": sum(1 for r in results if r["json_valid"]),
        "compile_valid_count": sum(1 for r in results if r["compile_valid"]),
        "arg_valid_count": sum(1 for r in results if r["arg_valid"]),
        "semantic_ok_count": sum(1 for r in results if r["semantic_plan_ok"] is True),
        "semantic_den": sum(1 for r in results if r["semantic_plan_ok"] is not None),
        "results": results,
    }
