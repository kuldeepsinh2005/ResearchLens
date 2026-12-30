"""Bounded QA-4 Agent Orchestrator (DIRECT / PLANNED / ADAPTIVE).

Reuses central budgets from `assistant.config`:
  - `MAX_AGENT_ITERATIONS = 3` (counts EVERY Ollama /api/chat call!)
  - `MAX_REPAIR_ATTEMPTS = 1`
  - `OVERALL_REQUEST_TIMEOUT_S = 55.0`
  - `DEFAULT_TIME_ZONE = "Asia/Kolkata"`

Strictly separates factual results (`data`) from semantic suggestions (`suggestions`),
preserves every QA-3 provenance/completeness flag, never auto-selects ambiguous
candidates, never widens AND to OR, and never runs Ollama inside DB transactions.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
import time
from typing import Any

from assistant.compiler import compile_plan
from assistant.config import (
    MAX_AGENT_ITERATIONS,
    MAX_REPAIR_ATTEMPTS,
    OVERALL_REQUEST_TIMEOUT_S,
)
from assistant.entity_resolver import bind_resolution_result, resolve_entity
from assistant.executor import execute_plan, read_only_timeout_block
from assistant.ir import QueryPlan
from assistant.runtime_types import (
    ExecutionContext,
    ExecutionObservation,
    RuntimeContractError,
    TrustedResolutionBinding,
)
from assistant.types import (
    CallerScope,
    DomainState,
    ObservationStatus,
    OperationType,
    ResolutionOutcome,
    ResultType,
)

from .domain_gate import DomainGateDecision, check_stage1_hard_block
from .intent_summary import (
    PlanExecutionSummary,
    build_plan_summary_from_plan,
    check_plan_semantic_integrity,
)
from .ollama_client import MIN_OLLAMA_DEADLINE_S, OllamaPlannerError
from .planner import plan_with_llm
from .query_spec import compile_query_spec_to_plan
from .session_context import (
    MAX_MESSAGE_CHARS,
    MAX_RECENT_MESSAGES,
    MAX_REFERENCED_IDS,
    MAX_SUMMARY_CHARS,
    ValidatedConversationContext,
    build_next_conversation_context,
    parse_standalone_uuid,
    plan_fingerprint,
    reverify_context_uuids,
    validate_plan_uuids,
)
from .trace_utils import (
    append_trace_entry,
    build_trace_entry,
    describe_plan,
    sanitize_text_snippet,
)


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000.0, 2)


def _record_observation_trace(
    trace: list[dict[str, Any]],
    obs: ExecutionObservation,
    *,
    step: int,
) -> None:
    for nid, prov in obs.node_provenance.items():
        append_trace_entry(
            trace,
            build_trace_entry(
                step=step,
                op_id=nid,
                operation=prov.operation_type.value,
                status=prov.status.value,
                row_count=prov.actual_count,
                count_unit=prov.count_unit.value if prov.count_unit else None,
                metric_unit=prov.metric_unit.value if prov.metric_unit else None,
                association_scope=prov.association_scope.value if prov.association_scope else None,
                match_quality=prov.match_quality.value if prov.match_quality else None,
                truncated=prov.truncated,
                duration_ms=prov.duration_ms,
                summary=f"{prov.operation_type.value} -> {prov.result_type.value} ({prov.status.value})",
            ),
        )


def _extract_factual_data(final_result: Any | None) -> dict[str, Any] | None:
    """Serialize strictly factual QA-3 typed results (never SuggestionSet)."""
    if final_result is None or final_result.result_type == ResultType.SUGGESTION_SET:
        return None
    return {
        "entity_name": final_result.entity_name,
        "entity_names": list(final_result.entity_names),
        "rows": list(final_result.rows),
        "scalar_value": final_result.scalar_value,
        "comparison": final_result.comparison,
        "group_by_fields": list(final_result.group_by_fields),
        "formula": final_result.formula,
        "operands": list(final_result.operands),
        "total_count": final_result.total_count,
        "completeness": dict(final_result.completeness),
        "relationship_name": final_result.relationship_name,
    }


_FILTER_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|2100)\b")


def _extract_applied_filter_years(plan: QueryPlan, obs: ExecutionObservation) -> list[int]:
    """Extract verified publication_year filter values strictly from executed FILTER nodes."""
    years: set[int] = set()
    for node in plan.nodes:
        if node.op_type != OperationType.FILTER or node.node_id not in obs.node_provenance:
            continue
        field_ref = str(node.args.get("field") or "").strip()
        if not (field_ref == "publication_year" or field_ref.endswith(".publication_year")):
            continue
        pred_op = str(node.args.get("predicate_op") or "").strip()
        if pred_op in {"neq", "not_in"}:
            continue
        if node.args.get("relative_amount") is not None:
            prov = obs.node_provenance[node.node_id]
            for desc in prov.applied_filters:
                if "publication_year" in desc:
                    for m in _FILTER_YEAR_RE.findall(desc):
                        years.add(int(m))
            continue
        val = node.args.get("value")
        if pred_op in {"eq", "gte", "lte", "gt", "lt"}:
            if isinstance(val, int) and not isinstance(val, bool) and 1900 <= val <= 2100:
                years.add(val)
        elif pred_op in {"in", "between"} and isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool) and 1900 <= item <= 2100:
                    years.add(item)
    return sorted(years)


def _provenance_with_filter_years(
    prov_dict: dict[str, Any],
    plan: QueryPlan,
    obs: ExecutionObservation,
) -> dict[str, Any]:
    filter_years = _extract_applied_filter_years(plan, obs)
    if filter_years:
        out = dict(prov_dict)
        out["applied_filter_years"] = filter_years
        return out
    return prov_dict


def _collect_provenance_flags(obs: ExecutionObservation, warnings: list[str]) -> None:
    """Propagate QA-3 completeness, truncation, and ambiguity flags without loss."""
    for w in obs.warnings:
        sw = sanitize_text_snippet(w, max_chars=200)
        if sw and sw not in warnings:
            warnings.append(sw)
    final = obs.final_result
    if final is None:
        return
    for note in final.provenance.notes:
        if note in {
            "scan_incomplete",
            "total_count_is_lower_bound",
            "shared_pub_ids_capped",
            "intermediate_partner_budget_exceeded",
            "hop2_skipped_incomplete_hop1_exclusion",
            "threshold_uncalibrated",
        } and note not in warnings:
            warnings.append(note)
    if any(isinstance(r, dict) and r.get("is_ambiguous_faculty_match") for r in final.rows):
        if "is_ambiguous_faculty_match" not in warnings:
            warnings.append("is_ambiguous_faculty_match")


def _non_answerable_response(
    decision: DomainGateDecision,
    *,
    execution_mode: str,
    started: float,
    safe_trace: list[dict[str, Any]],
    prior_context: ValidatedConversationContext,
    question: str,
    interpreted_as: str | None = None,
    plan_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    is_restricted = decision.domain_state in {
        DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE,
        DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC,
    }
    warnings: list[str] = []
    if decision.explanation:
        warnings.append(decision.explanation)
    # Attach non-public disclaimer STRICTLY to IN_DOMAIN_RESTRICTED_NON_PUBLIC.
    if decision.domain_state == DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC and decision.disclaimer:
        warnings.append(decision.disclaimer)
    summary = interpreted_as or decision.explanation or decision.domain_state.value
    return {
        "http_status": 200,
        "body": {
            "status": "restricted" if is_restricted else "unsupported",
            "domain_state": decision.domain_state.value,
            "execution_mode": execution_mode,
            "interpreted_as": sanitize_text_snippet(summary, max_chars=MAX_SUMMARY_CHARS),
            "result_type": None,
            "data": None,
            "suggestions": [],
            "clarification": None,
            "provenance": None,
            "safe_trace": safe_trace,
            "warnings": warnings,
            "error_code": decision.reason_code,
            "next_conversation_context": build_next_conversation_context(
                final_result=None,
                interpreted_as=summary,
                prior_context=prior_context,
                question=question,
            ),
            "duration_ms": _elapsed_ms(started),
        },
        "plan_payload": plan_payload,
    }


def _direct_uuid_lookup(
    uid: str,
    *,
    caller_scope: CallerScope,
    prior_context: ValidatedConversationContext,
    question: str,
    started: float,
    safe_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    """DIRECT mode (0 LLM calls) for a standalone exact UUID across public entities."""
    exec_ctx = ExecutionContext(caller_scope=caller_scope)
    hits: list[tuple[str, ExecutionObservation]] = []

    for ent in ("Publication", "FacultyProfile", "Department"):
        plan = compile_plan(
            {
                "plan_id": f"direct_uuid_{ent.lower()}",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "output_node_id": "n2",
                "nodes": [
                    {
                        "id": "n1",
                        "op": "resolve_entity",
                        "inputs": [],
                        "output_type": "ResolutionResult",
                        "args": {"entity": ent, "query": uid},
                    },
                    {
                        "id": "n2",
                        "op": "get_details",
                        "inputs": ["n1"],
                        "output_type": "RecordSet",
                        "args": {"limit": 1},
                    },
                ],
            },
            caller_scope=caller_scope,
        )
        obs = execute_plan(plan, context=exec_ctx)
        _record_observation_trace(safe_trace, obs, step=1)
        if obs.status == ObservationStatus.OK and obs.final_result and obs.final_result.rows:
            hits.append((ent, obs))

    if len(hits) == 1:
        ent, obs = hits[0]
        final = obs.final_result
        warnings: list[str] = []
        _collect_provenance_flags(obs, warnings)
        interpreted = f"Direct public lookup for {ent} by identifier."
        direct_summary = PlanExecutionSummary(
            domain_state=DomainState.IN_DOMAIN_ANSWERABLE.value,
            intent="lookup",
            target_entity=ent,
        )
        return {
            "http_status": 200,
            "_plan_execution_summary": direct_summary,
            "_context_entities": prior_context.canonical_entities,
            "body": {
                "status": "ok",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "execution_mode": "DIRECT",
                "interpreted_as": interpreted,
                "result_type": final.result_type.value,
                "data": _extract_factual_data(final),
                "suggestions": [],
                "clarification": None,
                "provenance": final.provenance.to_dict(),
                "safe_trace": safe_trace,
                "warnings": warnings,
                "error_code": None,
                "next_conversation_context": build_next_conversation_context(
                    final_result=final,
                    interpreted_as=interpreted,
                    prior_context=prior_context,
                    question=question,
                ),
                "duration_ms": _elapsed_ms(started),
            },
        }

    if len(hits) > 1:
        candidates = [
            {"entity_name": ent, **obs.final_result.rows[0]}
            for ent, obs in hits
            if obs.final_result and obs.final_result.rows
        ]
        interpreted = "Identifier matched multiple public entity types; clarification required."
        return {
            "http_status": 200,
            "body": {
                "status": "clarification_required",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "execution_mode": "DIRECT",
                "interpreted_as": interpreted,
                "result_type": ResultType.RESOLUTION_RESULT.value,
                "data": None,
                "suggestions": [],
                "clarification": {
                    "reason": "ambiguous_identifier",
                    "candidates": candidates,
                    "message": "The identifier matched multiple public record types. Please specify which entity you mean.",
                },
                "provenance": None,
                "safe_trace": safe_trace,
                "warnings": [],
                "error_code": "ambiguous_entity",
                "next_conversation_context": build_next_conversation_context(
                    final_result=None,
                    interpreted_as=interpreted,
                    prior_context=prior_context,
                    question=question,
                ),
                "duration_ms": _elapsed_ms(started),
            },
        }

    interpreted = "Direct public lookup found no matching record."
    return {
        "http_status": 200,
        "body": {
            "status": "empty",
            "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
            "execution_mode": "DIRECT",
            "interpreted_as": interpreted,
            "result_type": ResultType.RECORD_SET.value,
            "data": None,
            "suggestions": [],
            "clarification": None,
            "provenance": None,
            "safe_trace": safe_trace,
            "warnings": ["No publicly visible record matched the supplied identifier."],
            "error_code": "not_found",
            "next_conversation_context": build_next_conversation_context(
                final_result=None,
                interpreted_as=interpreted,
                prior_context=prior_context,
                question=question,
            ),
            "duration_ms": _elapsed_ms(started),
        },
    }


def _context_from_bindings(
    reverified_ctx: ValidatedConversationContext,
    active_bindings: list[TrustedResolutionBinding],
    last_interpreted: str,
    question: str,
) -> dict[str, Any]:
    """Build next_conversation_context preserving deduplicated verified active bindings."""
    recent = list(reverified_ctx.recent_messages)
    if question and question.strip():
        recent.append({"role": "user", "content": question.strip()[:MAX_MESSAGE_CHARS]})
    if last_interpreted and last_interpreted.strip():
        recent.append({"role": "assistant", "content": last_interpreted.strip()[:MAX_MESSAGE_CHARS]})
    recent = recent[-MAX_RECENT_MESSAGES:]

    def _dedup_ids(entity_name: str) -> list[str]:
        return list(
            dict.fromkeys(b.resolved_id for b in active_bindings if b.entity_name == entity_name)
        )[:MAX_REFERENCED_IDS]

    return {
        "recent_messages": recent,
        "referenced_publication_ids": _dedup_ids("Publication"),
        "referenced_faculty_ids": _dedup_ids("FacultyProfile"),
        "referenced_department_ids": _dedup_ids("Department"),
        "last_interpreted_summary": sanitize_text_snippet(last_interpreted, max_chars=MAX_SUMMARY_CHARS) or None,
    }


def _finish_preserved_empty(
    *,
    last_factual_obs: ExecutionObservation,
    execution_mode: str,
    last_interpreted: str,
    suggestions: list[dict[str, Any]],
    safe_trace: list[dict[str, Any]],
    warnings: list[str],
    warning_msg: str,
    reverified_ctx: ValidatedConversationContext,
    question: str,
    started: float,
) -> dict[str, Any]:
    """Preserve factual EMPTY result when optional Step-2 suggestions fail or are invalid."""
    if warning_msg not in warnings:
        warnings.append(warning_msg)
    final = last_factual_obs.final_result
    return {
        "http_status": 200,
        "body": {
            "status": "empty",
            "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
            "execution_mode": execution_mode,
            "interpreted_as": last_interpreted,
            "result_type": final.result_type.value,
            "data": _extract_factual_data(final),
            "suggestions": suggestions,
            "clarification": None,
            "provenance": final.provenance.to_dict(),
            "safe_trace": safe_trace,
            "warnings": warnings,
            "error_code": None,
            "next_conversation_context": build_next_conversation_context(
                final_result=final,
                interpreted_as=last_interpreted,
                prior_context=reverified_ctx,
                question=question,
            ),
            "duration_ms": _elapsed_ms(started),
        },
    }


def _resolution_clarification_body(
    obs: ExecutionObservation,
    *,
    execution_mode: str,
    interpreted_as: str,
    safe_trace: list[dict[str, Any]],
    warnings: list[str],
    prior_context: ValidatedConversationContext,
    question: str,
    started: float,
    status_override: str | None = None,
) -> dict[str, Any]:
    final = obs.final_result
    rd = final.resolution
    if len(rd.candidates) == 1:
        clar_message = f"Did you mean {rd.candidates[0].display_label}? Please confirm to continue."
    else:
        clar_message = (
            f"Multiple or uncertain {rd.entity_name} matches were found; "
            "please clarify which record you mean."
        )
    return {
        "http_status": 200,
        "body": {
            "status": status_override or "clarification_required",
            "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
            "execution_mode": execution_mode,
            "interpreted_as": interpreted_as,
            "result_type": ResultType.RESOLUTION_RESULT.value,
            "data": None,
            "suggestions": [],
            "clarification": {
                "entity_name": rd.entity_name,
                "outcome": rd.outcome.value,
                "candidates": [c.to_dict() for c in rd.candidates],
                "match_evidence": list(rd.match_evidence),
                "message": clar_message,
            },
            "provenance": final.provenance.to_dict(),
            "safe_trace": safe_trace,
            "warnings": warnings,
            "error_code": "ambiguous_entity",
            "next_conversation_context": build_next_conversation_context(
                final_result=None,
                interpreted_as=interpreted_as,
                prior_context=prior_context,
                question=question,
            ),
            "duration_ms": _elapsed_ms(started),
        },
    }


def _partial_resolution_body(
    obs: ExecutionObservation,
    *,
    execution_mode: str,
    interpreted_as: str,
    safe_trace: list[dict[str, Any]],
    warnings: list[str],
    prior_context: ValidatedConversationContext,
    question: str,
    started: float,
) -> dict[str, Any]:
    """Defensive partial-data response for an incomplete EXACT/NORMALIZED/HIGH_CONFIDENCE scan."""
    final = obs.final_result
    rd = final.resolution
    return {
        "http_status": 200,
        "body": {
            "status": "partial_data",
            "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
            "execution_mode": execution_mode,
            "interpreted_as": interpreted_as,
            "result_type": ResultType.RESOLUTION_RESULT.value,
            "data": None,
            "suggestions": [],
            "clarification": {
                "entity_name": rd.entity_name,
                "outcome": rd.outcome.value,
                "candidates": [c.to_dict() for c in rd.candidates],
                "match_evidence": list(rd.match_evidence),
                "message": "Resolution scan was incomplete; the match was not automatically bound.",
            },
            "provenance": final.provenance.to_dict(),
            "safe_trace": safe_trace,
            "warnings": warnings,
            "error_code": "incomplete_resolution",
            "next_conversation_context": build_next_conversation_context(
                final_result=None,
                interpreted_as=interpreted_as,
                prior_context=prior_context,
                question=question,
            ),
            "duration_ms": _elapsed_ms(started),
        },
    }


def run_agent_ask(
    *,
    question: str,
    validated_context: ValidatedConversationContext,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Execute full QA-4 orchestration and attach internal `_deadline_monotonic` for QA-5."""
    started = time.monotonic()
    deadline = started + OVERALL_REQUEST_TIMEOUT_S
    result = _run_agent_ask_impl(
        question=question,
        validated_context=validated_context,
        model_override=model_override,
        started=started,
        deadline=deadline,
    )
    result["_deadline_monotonic"] = deadline
    return result


def _run_agent_ask_impl(
    *,
    question: str,
    validated_context: ValidatedConversationContext,
    model_override: str | None = None,
    started: float,
    deadline: float,
) -> dict[str, Any]:
    """Execute full QA-4 DIRECT / PLANNED / ADAPTIVE orchestration and return `{http_status, body}`."""
    caller_scope = CallerScope(mode="PUBLIC")
    safe_trace: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Stage-1 deterministic security hard block (0 DB queries, 0 LLM calls!).
    hard_block = check_stage1_hard_block(question)
    if hard_block is not None:
        append_trace_entry(
            safe_trace,
            build_trace_entry(
                step=0,
                op_id="domain_gate",
                operation="domain_gate",
                status="restricted",
                summary=f"Stage-1 hard block: {hard_block.domain_state.value}",
            ),
        )
        res = _non_answerable_response(
            hard_block,
            execution_mode="DIRECT",
            started=started,
            safe_trace=safe_trace,
            prior_context=validated_context,
            question=question,
        )
        return {"http_status": res["http_status"], "body": res["body"]}

    # 2. Re-verify carried-over conversation context UUIDs against live public querysets.
    reverified_ctx = reverify_context_uuids(validated_context)
    trusted_uuids: set[str] = set(reverified_ctx.all_uuids())

    # 3. DIRECT mode for an exact standalone UUID string (0 LLM calls).
    standalone_uid = parse_standalone_uuid(question)
    if standalone_uid is not None:
        return _direct_uuid_lookup(
            standalone_uid,
            caller_scope=caller_scope,
            prior_context=reverified_ctx,
            question=question,
            started=started,
            safe_trace=safe_trace,
        )

    # 4. Bounded PLANNED / ADAPTIVE loop (every Ollama call counts against MAX_AGENT_ITERATIONS = 3).
    exec_ctx = ExecutionContext(caller_scope=caller_scope)
    llm_calls_used = 0
    step_num = 0
    execution_mode = "PLANNED"
    active_bindings: list[TrustedResolutionBinding] = []
    seen_fingerprints: set[str] = set()
    suggestions: list[dict[str, Any]] = []
    last_factual_obs: ExecutionObservation | None = None
    last_interpreted = ""
    last_plan_summary: PlanExecutionSummary | None = None
    previous_step_summary: str | None = None
    adaptive_instruction: str | None = None
    empty_followup_used = False
    include_related_faculty = False

    def _recent_context_snippet() -> dict[str, str] | None:
        out: dict[str, str] = {}
        for msg in reversed(reverified_ctx.recent_messages):
            if msg.get("role") == "user" and msg.get("content"):
                out["last_user_question"] = sanitize_text_snippet(msg["content"], max_chars=200)
                break
        if reverified_ctx.last_interpreted_summary:
            out["last_verified_summary"] = sanitize_text_snippet(
                reverified_ctx.last_interpreted_summary, max_chars=240
            )
        return out or None

    def _effective_plan_summary() -> PlanExecutionSummary | None:
        if last_plan_summary is None:
            return None
        if include_related_faculty and not last_plan_summary.include_related_faculty:
            return replace(last_plan_summary, include_related_faculty=True)
        return last_plan_summary

    def _finish_with_preserved_evidence(
        *,
        error_code: str,
        warning_msg: str,
        default_http_status: int,
    ) -> dict[str, Any]:
        if warning_msg not in warnings:
            warnings.append(warning_msg)
        if last_factual_obs is not None and last_factual_obs.final_result is not None:
            final = last_factual_obs.final_result
            return {
                "http_status": 200,
                "_plan_execution_summary": _effective_plan_summary(),
                "_context_entities": reverified_ctx.canonical_entities,
                "_recent_context": _recent_context_snippet(),
                "body": {
                    "status": "partial_data",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted or "Partial public evidence preserved.",
                    "result_type": final.result_type.value,
                    "data": _extract_factual_data(final),
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": final.provenance.to_dict(),
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": error_code,
                    "next_conversation_context": build_next_conversation_context(
                        final_result=final,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }
        # If a trusted binding was already verified before a later LLM failure, preserve it safely.
        if active_bindings:
            last_b = active_bindings[-1]
            return {
                "http_status": 200,
                "body": {
                    "status": "partial_data",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted or "Resolved entity before subsequent planning error.",
                    "result_type": ResultType.RESOLUTION_RESULT.value,
                    "data": {
                        "entity_name": last_b.entity_name,
                        "resolved_bindings": [
                            {
                                "entity_name": b.entity_name,
                                "id": b.resolved_id,
                                "outcome": b.outcome.value,
                                "label": b.canonical_label,
                            }
                            for b in active_bindings
                        ],
                    },
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": None,
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": error_code,
                    "next_conversation_context": _context_from_bindings(
                        reverified_ctx, active_bindings, last_interpreted, question
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }
        status_label = (
            "service_unavailable"
            if default_http_status == 503
            else "failed"
        )
        return {
            "http_status": default_http_status,
            "body": {
                "status": status_label,
                "domain_state": None,
                "execution_mode": execution_mode,
                "interpreted_as": last_interpreted or "",
                "result_type": None,
                "data": None,
                "suggestions": suggestions,
                "clarification": None,
                "provenance": None,
                "safe_trace": safe_trace,
                "warnings": warnings,
                "error_code": error_code,
                "next_conversation_context": build_next_conversation_context(
                    final_result=None,
                    interpreted_as=last_interpreted or None,
                    prior_context=reverified_ctx,
                    question=question,
                ),
                "duration_ms": _elapsed_ms(started),
            },
        }

    while llm_calls_used < MAX_AGENT_ITERATIONS:
        step_num += 1
        try:
            outcome = plan_with_llm(
                question=question,
                context=reverified_ctx,
                caller_scope=caller_scope,
                trusted_uuids=frozenset(trusted_uuids),
                deadline_monotonic=deadline,
                max_llm_calls=MAX_AGENT_ITERATIONS,
                llm_calls_already_used=llm_calls_used,
                trusted_bindings=tuple(active_bindings),
                previous_step_summary=previous_step_summary,
                adaptive_mode_instruction=adaptive_instruction,
                model_override=model_override,
            )
        except OllamaPlannerError as exc:
            append_trace_entry(
                safe_trace,
                build_trace_entry(
                    step=step_num,
                    op_id="planner",
                    operation="planner",
                    status="error",
                    summary=f"Planner failed ({exc.code}).",
                ),
            )
            if empty_followup_used and last_factual_obs is not None and last_factual_obs.final_result is not None:
                return _finish_preserved_empty(
                    last_factual_obs=last_factual_obs,
                    execution_mode=execution_mode,
                    last_interpreted=last_interpreted,
                    suggestions=suggestions,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    warning_msg="Optional semantic suggestions could not be generated; factual EMPTY result preserved.",
                    reverified_ctx=reverified_ctx,
                    question=question,
                    started=started,
                )
            return _finish_with_preserved_evidence(
                error_code=exc.code,
                warning_msg=str(exc),
                default_http_status=503,
            )

        llm_calls_used += outcome.llm_calls_used
        if getattr(outcome, "include_related_faculty", False):
            include_related_faculty = True
        for w in outcome.warnings:
            if w not in warnings:
                warnings.append(w)

        ds_label = (
            outcome.domain_decision.domain_state.value
            if outcome.domain_decision is not None
            else "unclassified"
        )
        append_trace_entry(
            safe_trace,
            build_trace_entry(
                step=step_num,
                op_id="planner",
                operation="planner",
                status=outcome.status,
                summary=f"Planned {ds_label} (repairs={outcome.repair_attempts}).",
            ),
        )

        if outcome.status == "failed" or outcome.compiled_plan is None:
            if empty_followup_used and last_factual_obs is not None and last_factual_obs.final_result is not None:
                return _finish_preserved_empty(
                    last_factual_obs=last_factual_obs,
                    execution_mode=execution_mode,
                    last_interpreted=last_interpreted,
                    suggestions=suggestions,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    warning_msg="Optional semantic suggestions could not be generated; factual EMPTY result preserved.",
                    reverified_ctx=reverified_ctx,
                    question=question,
                    started=started,
                )
            if outcome.error_code == "missing_entity_reference":
                return {
                    "http_status": 200,
                    "body": {
                        "status": "clarification_required",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": execution_mode,
                        "interpreted_as": last_interpreted or "Entity reference was incomplete; clarification required.",
                        "result_type": None,
                        "data": None,
                        "suggestions": suggestions,
                        "clarification": {
                            "reason": "missing_entity_reference",
                            "candidates": [],
                            "message": "Please specify which faculty member, department, or publication you are referring to, or rephrase if you want all matching records.",
                        },
                        "provenance": None,
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": "missing_entity_reference",
                        "next_conversation_context": build_next_conversation_context(
                            final_result=None,
                            interpreted_as=last_interpreted or "Clarification required (missing entity reference).",
                            prior_context=reverified_ctx,
                            question=question,
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }
            return _finish_with_preserved_evidence(
                error_code=outcome.error_code or "planning_failed",
                warning_msg="Query planner could not construct a valid Query IR plan.",
                default_http_status=200,
            )

        if outcome.domain_decision is not None and not outcome.domain_decision.is_answerable:
            if empty_followup_used and last_factual_obs is not None and last_factual_obs.final_result is not None:
                return _finish_preserved_empty(
                    last_factual_obs=last_factual_obs,
                    execution_mode=execution_mode,
                    last_interpreted=last_interpreted,
                    suggestions=suggestions,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    warning_msg="Optional semantic suggestions were skipped as non-answerable; factual EMPTY result preserved.",
                    reverified_ctx=reverified_ctx,
                    question=question,
                    started=started,
                )
            res = _non_answerable_response(
                outcome.domain_decision,
                execution_mode=execution_mode,
                started=started,
                safe_trace=safe_trace,
                prior_context=reverified_ctx,
                question=question,
                interpreted_as=outcome.interpreted_as,
            )
            return {"http_status": res["http_status"], "body": res["body"]}

        plan: QueryPlan = outcome.compiled_plan

        # Guard: EMPTY factual follow-up may ONLY add SEMANTIC_SUGGESTION suggestions (never widen AND to OR!).
        if empty_followup_used and adaptive_instruction is not None:
            out_node = plan.node_map().get(plan.output_node_id or "")
            if out_node is None or out_node.output_type != ResultType.SUGGESTION_SET:
                return _finish_preserved_empty(
                    last_factual_obs=last_factual_obs,
                    execution_mode=execution_mode,
                    last_interpreted=last_interpreted,
                    suggestions=suggestions,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    warning_msg="Adaptive follow-up refused because it attempted a non-suggestion factual rewrite.",
                    reverified_ctx=reverified_ctx,
                    question=question,
                    started=started,
                )
        else:
            last_interpreted = outcome.interpreted_as
            last_plan_summary = getattr(outcome, "plan_summary", None) or build_plan_summary_from_plan(
                plan,
                raw_spec=getattr(outcome, "raw_spec", None),
                trusted_bindings=tuple(active_bindings),
            )

        # D-5.1 Batch multi-entity resolution: when a QuerySpec has >=2 subject_entities
        # and emitted a standalone resolve_entity step, resolve EVERY unbound subject in
        # one deterministic DB pass (saves 1-3 LLM calls and guarantees no entity is dropped!).
        raw_spec_obj = getattr(outcome, "raw_spec", None)
        raw_subjs_list = (
            [s for s in (raw_spec_obj.get("subject_entities") or []) if isinstance(s, dict)]
            if isinstance(raw_spec_obj, dict)
            else []
        )
        if (
            len(plan.nodes) == 1
            and plan.nodes[0].op_type == OperationType.RESOLVE_ENTITY
            and len(raw_subjs_list) >= 2
        ):
            used_ids: set[str] = set()
            batch_bindings: list[TrustedResolutionBinding] = list(active_bindings)
            batch_trusted_uuids: set[str] = set(trusted_uuids)
            batch_clar_res = None
            batch_clar_ent = None
            batch_not_found: list[tuple[str, str]] = []
            resolved_labels: list[str] = []

            with read_only_timeout_block(exec_ctx.db_statement_timeout_ms):
                for subj in raw_subjs_list[:4]:
                    ent_name = str(subj.get("entity") or "").strip()
                    q_text = str(subj.get("query") or "").strip()
                    if not ent_name or not q_text:
                        continue
                    # Skip if already bound in active_bindings
                    existing = [
                        b for b in batch_bindings
                        if b.entity_name == ent_name
                        and b.resolved_id not in used_ids
                        and (
                            q_text == b.resolved_id
                            or q_text.lower() == b.canonical_label.lower()
                        )
                    ]
                    if existing:
                        used_ids.add(existing[0].resolved_id)
                        resolved_labels.append(f"{ent_name}: {existing[0].canonical_label}")
                        continue
                    rd_item = resolve_entity(ent_name, q_text, caller_scope=caller_scope)
                    for m in rd_item.match_evidence:
                        sm = sanitize_text_snippet(m, max_chars=200)
                        if sm and sm not in warnings:
                            warnings.append(sm)
                    if rd_item.outcome in {ResolutionOutcome.AMBIGUOUS, ResolutionOutcome.SUGGESTED}:
                        batch_clar_res = rd_item
                        batch_clar_ent = (ent_name, q_text)
                        break
                    if rd_item.outcome == ResolutionOutcome.NOT_FOUND:
                        batch_not_found.append((ent_name, q_text))
                        continue
                    try:
                        b_item = bind_resolution_result(rd_item, caller_scope=caller_scope)
                    except RuntimeContractError:
                        batch_clar_res = rd_item
                        batch_clar_ent = (ent_name, q_text)
                        break
                    if b_item.resolved_id not in {b.resolved_id for b in batch_bindings}:
                        batch_bindings.append(b_item)
                    used_ids.add(b_item.resolved_id)
                    batch_trusted_uuids.add(b_item.resolved_id)
                    resolved_labels.append(f"{b_item.entity_name}: {b_item.canonical_label}")

            if batch_clar_res is not None:
                clar_q = batch_clar_ent[1] if batch_clar_ent else ""
                if len(batch_clar_res.candidates) == 1:
                    clar_msg = f"Did you mean {batch_clar_res.candidates[0].display_label} for '{clar_q}'? Please confirm to continue."
                else:
                    clar_msg = (
                        f"Multiple or uncertain {batch_clar_res.entity_name} matches were found for '{clar_q}'; "
                        "please clarify which record you mean."
                    )
                if resolved_labels:
                    warnings.append("Resolved other reference(s): " + ", ".join(resolved_labels) + ".")
                append_trace_entry(
                    safe_trace,
                    build_trace_entry(
                        step=step_num,
                        op_id="batch_resolve",
                        operation="resolve_entity",
                        status="ambiguous",
                        summary=f"Batch resolution halted on ambiguous/suggested {batch_clar_res.entity_name}.",
                    ),
                )
                return {
                    "http_status": 200,
                    "body": {
                        "status": "clarification_required",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": "ADAPTIVE",
                        "interpreted_as": last_interpreted,
                        "result_type": ResultType.RESOLUTION_RESULT.value,
                        "data": None,
                        "suggestions": suggestions,
                        "clarification": {
                            "entity_name": batch_clar_res.entity_name,
                            "outcome": batch_clar_res.outcome.value,
                            "candidates": [c.to_dict() for c in batch_clar_res.candidates],
                            "match_evidence": list(batch_clar_res.match_evidence),
                            "message": clar_msg,
                        },
                        "provenance": None,
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": "ambiguous_entity",
                        "next_conversation_context": build_next_conversation_context(
                            final_result=None,
                            interpreted_as=last_interpreted,
                            prior_context=reverified_ctx,
                            question=question,
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }

            if batch_not_found:
                missing_desc = ", ".join(f"{e} '{q}'" for e, q in batch_not_found)
                warnings.append(f"Could not find publicly visible record(s): {missing_desc}.")
                if resolved_labels:
                    warnings.append("Resolved other reference(s): " + ", ".join(resolved_labels) + ".")
                append_trace_entry(
                    safe_trace,
                    build_trace_entry(
                        step=step_num,
                        op_id="batch_resolve",
                        operation="resolve_entity",
                        status="empty",
                        summary="Batch resolution halted because at least one required entity was not found.",
                    ),
                )
                return {
                    "http_status": 200,
                    "_plan_execution_summary": last_plan_summary,
                    "_context_entities": reverified_ctx.canonical_entities,
                    "_recent_context": _recent_context_snippet(),
                    "body": {
                        "status": "empty",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": "ADAPTIVE",
                        "interpreted_as": f"Could not resolve {missing_desc}; factual query was not executed.",
                        "result_type": ResultType.RESOLUTION_RESULT.value,
                        "data": None,
                        "suggestions": suggestions,
                        "clarification": None,
                        "provenance": None,
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": "not_found",
                        "next_conversation_context": build_next_conversation_context(
                            final_result=None,
                            interpreted_as=f"Entity not found: {missing_desc}.",
                            prior_context=reverified_ctx,
                            question=question,
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }

            # All subjects resolved cleanly -> compile the full factual plan immediately (0 extra LLM calls!).
            try:
                re_raw = compile_query_spec_to_plan(
                    raw_spec_obj,
                    trusted_bindings=tuple(batch_bindings),
                    caller_scope=caller_scope,
                )
                re_compiled = compile_plan(re_raw, caller_scope=caller_scope)
                re_errs = validate_plan_uuids(re_compiled, frozenset(batch_trusted_uuids))
                re_errs.extend(
                    check_plan_semantic_integrity(
                        raw_spec=raw_spec_obj,
                        compiled_plan=re_compiled,
                        trusted_bindings=tuple(batch_bindings),
                    )
                )
                if not re_errs and not (
                    len(re_compiled.nodes) == 1
                    and re_compiled.nodes[0].op_type == OperationType.RESOLVE_ENTITY
                ):
                    active_bindings = batch_bindings
                    trusted_uuids = batch_trusted_uuids
                    plan = re_compiled
                    execution_mode = "ADAPTIVE"
                    last_interpreted = describe_plan(re_compiled)
                    last_plan_summary = build_plan_summary_from_plan(
                        re_compiled,
                        raw_spec=raw_spec_obj,
                        trusted_bindings=tuple(active_bindings),
                    )
                    # Automatically surface approved faculty attribution on multi-faculty Publication queries.
                    fac_count = sum(1 for b in active_bindings if b.entity_name == "FacultyProfile")
                    if raw_spec_obj.get("target_entity") == "Publication" and fac_count >= 2:
                        include_related_faculty = True
            except Exception:
                # Fall through cleanly to normal single-step resolution path if direct compilation fails.
                pass

        fp = plan_fingerprint(plan, active_bindings)
        if fp in seen_fingerprints:
            warnings.append("duplicate_plan_prevented")
            break
        seen_fingerprints.add(fp)

        bindings_map = {f"{b.entity_name}:{b.resolved_id}": b for b in active_bindings}
        obs = execute_plan(plan, context=exec_ctx, bindings=bindings_map)
        _record_observation_trace(safe_trace, obs, step=step_num)
        _collect_provenance_flags(obs, warnings)

        final = obs.final_result

        # 1) FAILED -> halt with stable error_code (or preserve factual EMPTY on optional Step 2).
        if obs.status == ObservationStatus.FAILED or final is None:
            if empty_followup_used and last_factual_obs is not None and last_factual_obs.final_result is not None:
                return _finish_preserved_empty(
                    last_factual_obs=last_factual_obs,
                    execution_mode=execution_mode,
                    last_interpreted=last_interpreted,
                    suggestions=suggestions,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    warning_msg="Optional semantic suggestions failed to execute; factual EMPTY result preserved.",
                    reverified_ctx=reverified_ctx,
                    question=question,
                    started=started,
                )
            return {
                "http_status": 200,
                "body": {
                    "status": "failed",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted,
                    "result_type": None,
                    "data": _extract_factual_data(last_factual_obs.final_result) if last_factual_obs else None,
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": None,
                    "safe_trace": safe_trace,
                    "warnings": warnings + ([sanitize_text_snippet(obs.error, max_chars=200)] if obs.error else []),
                    "error_code": obs.error_code or "execution_failed",
                    "next_conversation_context": build_next_conversation_context(
                        final_result=last_factual_obs.final_result if last_factual_obs else None,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }

        # 2) SuggestionSet -> keep strictly inside `suggestions` (never `data` or `next_conversation_context`!).
        if final.result_type == ResultType.SUGGESTION_SET:
            suggestions.extend(final.suggestions)
            if obs.status == ObservationStatus.PARTIAL_DATA:
                if last_factual_obs is not None and last_factual_obs.final_result is not None:
                    return _finish_preserved_empty(
                        last_factual_obs=last_factual_obs,
                        execution_mode=execution_mode,
                        last_interpreted=last_interpreted,
                        suggestions=suggestions,
                        safe_trace=safe_trace,
                        warnings=warnings,
                        warning_msg="Optional semantic suggestions were only partially available; factual EMPTY result preserved.",
                        reverified_ctx=reverified_ctx,
                        question=question,
                        started=started,
                    )
                return {
                    "http_status": 200,
                    "body": {
                        "status": "partial_data",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": execution_mode,
                        "interpreted_as": last_interpreted,
                        "result_type": ResultType.SUGGESTION_SET.value,
                        "data": None,
                        "suggestions": suggestions,
                        "clarification": None,
                        "provenance": final.provenance.to_dict(),
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": None,
                        "next_conversation_context": build_next_conversation_context(
                            final_result=None,
                            interpreted_as=last_interpreted,
                            prior_context=reverified_ctx,
                            question=question,
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }
            return {
                "http_status": 200,
                "_plan_execution_summary": _effective_plan_summary(),
                "_context_entities": reverified_ctx.canonical_entities,
                "_recent_context": _recent_context_snippet(),
                "body": {
                    "status": "empty" if last_factual_obs is not None else "ok",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted,
                    "result_type": (
                        last_factual_obs.final_result.result_type.value
                        if last_factual_obs and last_factual_obs.final_result
                        else ResultType.SUGGESTION_SET.value
                    ),
                    "data": _extract_factual_data(last_factual_obs.final_result) if last_factual_obs else None,
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": (
                        last_factual_obs.final_result.provenance.to_dict()
                        if last_factual_obs and last_factual_obs.final_result
                        else final.provenance.to_dict()
                    ),
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": None,
                    "next_conversation_context": build_next_conversation_context(
                        final_result=last_factual_obs.final_result if last_factual_obs else None,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }

        # Propagate separate non-factual suggestions attached by hybrid factual SEARCH
        # (never promotes them into `data`, `citations`, or `next_conversation_context`).
        if final.result_type != ResultType.SUGGESTION_SET and final.suggestions:
            seen_sug_ids = {str(s.get("id")) for s in suggestions if isinstance(s, dict) and s.get("id")}
            for s in final.suggestions:
                sid = str(s.get("id")) if isinstance(s, dict) and s.get("id") else None
                if sid and sid in seen_sug_ids:
                    continue
                if sid:
                    seen_sug_ids.add(sid)
                suggestions.append(s)

        # 3) ResolutionResult handling STRICTLY BEFORE generic PARTIAL_DATA so candidates,
        #    match_evidence, clarification, and incomplete-scan semantics are never lost!
        if final.result_type == ResultType.RESOLUTION_RESULT and final.resolution is not None:
            rd = final.resolution
            is_partial = obs.status == ObservationStatus.PARTIAL_DATA
            for m in rd.match_evidence:
                sm = sanitize_text_snippet(m, max_chars=200)
                if sm and sm not in warnings:
                    warnings.append(sm)
            if rd.outcome in {ResolutionOutcome.AMBIGUOUS, ResolutionOutcome.SUGGESTED}:
                return _resolution_clarification_body(
                    obs,
                    execution_mode=execution_mode,
                    interpreted_as=last_interpreted,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    prior_context=reverified_ctx,
                    question=question,
                    started=started,
                    status_override="partial_data" if is_partial else None,
                )
            if rd.outcome == ResolutionOutcome.NOT_FOUND:
                budget_overflow = is_partial or any(
                    "budget" in m.lower() and "exceeded" in m.lower() for m in rd.match_evidence
                )
                return {
                    "http_status": 200,
                    "body": {
                        "status": "partial_data" if budget_overflow else "empty",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": execution_mode,
                        "interpreted_as": last_interpreted,
                        "result_type": ResultType.RESOLUTION_RESULT.value,
                        "data": None,
                        "suggestions": suggestions,
                        "clarification": None,
                        "provenance": final.provenance.to_dict(),
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": "not_found",
                        "next_conversation_context": build_next_conversation_context(
                            final_result=None,
                            interpreted_as=last_interpreted,
                            prior_context=reverified_ctx,
                            question=question,
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }
            # Defensive guard: never auto-bind a PARTIAL_DATA resolution even if
            # EXACT/NORMALIZED/HIGH_CONFIDENCE ever arrives with incomplete scan status.
            if is_partial:
                return _partial_resolution_body(
                    obs,
                    execution_mode=execution_mode,
                    interpreted_as=last_interpreted,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    prior_context=reverified_ctx,
                    question=question,
                    started=started,
                )
            try:
                binding = bind_resolution_result(rd, caller_scope=caller_scope)
            except RuntimeContractError:
                return _resolution_clarification_body(
                    obs,
                    execution_mode=execution_mode,
                    interpreted_as=last_interpreted,
                    safe_trace=safe_trace,
                    warnings=warnings,
                    prior_context=reverified_ctx,
                    question=question,
                    started=started,
                )
            active_bindings.append(binding)
            trusted_uuids.add(binding.resolved_id)
            execution_mode = "ADAPTIVE"
            previous_step_summary = (
                f"Resolved {binding.entity_name} via {binding.outcome.value} "
                f"to trusted binding {binding.canonical_label!r}."
            )
            adaptive_instruction = (
                "Use the newly resolved trusted_bindings UUID in a validated factual Query IR plan "
                "to answer the original question. Do not re-emit the same resolve_entity step."
            )
            if llm_calls_used >= MAX_AGENT_ITERATIONS or (deadline - time.monotonic()) < MIN_OLLAMA_DEADLINE_S:
                warnings.append("iteration_budget_reached")
                return {
                    "http_status": 200,
                    "body": {
                        "status": "partial_data",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "execution_mode": execution_mode,
                        "interpreted_as": last_interpreted,
                        "result_type": ResultType.RESOLUTION_RESULT.value,
                        "data": {
                            "entity_name": binding.entity_name,
                            "resolved_bindings": [
                                {
                                    "entity_name": b.entity_name,
                                    "id": b.resolved_id,
                                    "outcome": b.outcome.value,
                                    "label": b.canonical_label,
                                }
                                for b in active_bindings
                            ],
                        },
                        "suggestions": suggestions,
                        "clarification": None,
                        "provenance": final.provenance.to_dict(),
                        "safe_trace": safe_trace,
                        "warnings": warnings,
                        "error_code": "iteration_budget_exceeded",
                        "next_conversation_context": _context_from_bindings(
                            reverified_ctx, active_bindings, last_interpreted, question
                        ),
                        "duration_ms": _elapsed_ms(started),
                    },
                }
            continue

        # 4) Generic PARTIAL_DATA -> halt immediately and preserve all evidence/flags (NEVER retry or coerce to EMPTY!).
        if obs.status == ObservationStatus.PARTIAL_DATA:
            return {
                "http_status": 200,
                "_include_related_faculty": include_related_faculty,
                "_plan_execution_summary": _effective_plan_summary(),
                "_context_entities": reverified_ctx.canonical_entities,
                "_recent_context": _recent_context_snippet(),
                "body": {
                    "status": "partial_data",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted,
                    "result_type": final.result_type.value,
                    "data": _extract_factual_data(final),
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": _provenance_with_filter_years(final.provenance.to_dict(), plan, obs),
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": None,
                    "next_conversation_context": build_next_conversation_context(
                        final_result=final,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }

        # 5) Factual EMPTY on retrieval/filter -> at most 1 adaptive SEMANTIC_SUGGESTION follow-up!
        last_factual_obs = obs
        if obs.status == ObservationStatus.EMPTY:
            out_node = plan.node_map().get(plan.output_node_id or "")
            can_suggest = (
                not empty_followup_used
                and not suggestions
                and out_node is not None
                and out_node.op_type in {OperationType.SEARCH, OperationType.FILTER}
                and llm_calls_used < MAX_AGENT_ITERATIONS
                and (deadline - time.monotonic()) >= MIN_OLLAMA_DEADLINE_S
            )
            if can_suggest:
                empty_followup_used = True
                execution_mode = "ADAPTIVE"
                previous_step_summary = "Factual retrieval returned 0 records."
                adaptive_instruction = (
                    "The previous factual query returned EMPTY. Do NOT widen AND to OR or drop user filters. "
                    "Emit a single search node with search_mode='SEMANTIC_SUGGESTION' and output_type='SuggestionSet' "
                    "to provide optional related suggestions only."
                )
                continue
            return {
                "http_status": 200,
                "_plan_execution_summary": _effective_plan_summary(),
                "_context_entities": reverified_ctx.canonical_entities,
                "_recent_context": _recent_context_snippet(),
                "body": {
                    "status": "empty",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted,
                    "result_type": final.result_type.value,
                    "data": _extract_factual_data(final),
                    "suggestions": suggestions,
                    "clarification": None,
                    "provenance": final.provenance.to_dict(),
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": None,
                    "next_conversation_context": build_next_conversation_context(
                        final_result=final,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }

        # 6) Ambiguous GET_DETAILS on unresolved ResolutionResult -> clarification_required.
        if obs.status == ObservationStatus.AMBIGUOUS:
            return {
                "http_status": 200,
                "body": {
                    "status": "clarification_required",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": execution_mode,
                    "interpreted_as": last_interpreted,
                    "result_type": final.result_type.value,
                    "data": None,
                    "suggestions": suggestions,
                    "clarification": {
                        "entity_name": final.entity_name,
                        "candidates": list(final.rows),
                        "message": "Multiple or uncertain records matched; please clarify which one you mean.",
                    },
                    "provenance": final.provenance.to_dict(),
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": "ambiguous_entity",
                    "next_conversation_context": build_next_conversation_context(
                        final_result=None,
                        interpreted_as=last_interpreted,
                        prior_context=reverified_ctx,
                        question=question,
                    ),
                    "duration_ms": _elapsed_ms(started),
                },
            }

        # 7) RANK with actual_count < requested_k -> halt honestly with shortfall note.
        if (
            final.result_type == ResultType.RANKED_RESULT
            and final.provenance.requested_count is not None
            and (final.provenance.actual_count or 0) < final.provenance.requested_count
        ):
            warnings.append(
                f"Only {final.provenance.actual_count or 0} matching records were found for requested top {final.provenance.requested_count}."
            )

        # 8) Normal OK factual completion (including resolve_entity -> get_details with zero wasted Step 2!).
        return {
            "http_status": 200,
            "_include_related_faculty": include_related_faculty,
            "_plan_execution_summary": _effective_plan_summary(),
            "_context_entities": reverified_ctx.canonical_entities,
            "_recent_context": _recent_context_snippet(),
            "body": {
                "status": "ok",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "execution_mode": execution_mode,
                "interpreted_as": last_interpreted,
                "result_type": final.result_type.value,
                "data": _extract_factual_data(final),
                "suggestions": suggestions,
                "clarification": None,
                "provenance": _provenance_with_filter_years(final.provenance.to_dict(), plan, obs),
                "safe_trace": safe_trace,
                "warnings": warnings,
                "error_code": None,
                "next_conversation_context": build_next_conversation_context(
                    final_result=final,
                    interpreted_as=last_interpreted,
                    prior_context=reverified_ctx,
                    question=question,
                ),
                "duration_ms": _elapsed_ms(started),
            },
        }

    # Loop exited due to duplicate plan prevention or budget cap with optional factual EMPTY preserved.
    if last_factual_obs is not None and last_factual_obs.final_result is not None:
        final = last_factual_obs.final_result
        return {
            "http_status": 200,
            "_plan_execution_summary": _effective_plan_summary(),
            "_context_entities": reverified_ctx.canonical_entities,
            "_recent_context": _recent_context_snippet(),
            "body": {
                "status": "empty" if last_factual_obs.status == ObservationStatus.EMPTY else "partial_data",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "execution_mode": execution_mode,
                "interpreted_as": last_interpreted,
                "result_type": final.result_type.value,
                "data": _extract_factual_data(final),
                "suggestions": suggestions,
                "clarification": None,
                "provenance": final.provenance.to_dict(),
                "safe_trace": safe_trace,
                "warnings": warnings,
                "error_code": None,
                "next_conversation_context": build_next_conversation_context(
                    final_result=final,
                    interpreted_as=last_interpreted,
                    prior_context=reverified_ctx,
                    question=question,
                ),
                "duration_ms": _elapsed_ms(started),
            },
        }

    return _finish_with_preserved_evidence(
        error_code="iteration_budget_exceeded",
        warning_msg="Agent iteration budget reached before completing the request.",
        default_http_status=200,
    )


__all__ = [
    "run_agent_ask",
]
