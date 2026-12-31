"""DRF views for ResearchLens Q&A v2 (`plan/` and `ask/`) — QA-4.

Read-only public APIs (`AllowAny` with server-enforced `CallerScope(mode="PUBLIC")`),
independently protected by DRF `ScopedRateThrottle` (`assistant_v2_plan`,
`assistant_v2_ask`). Zero QA-5 answer synthesis, zero DB/Redis chat persistence,
and zero leakage of prompts, SQL, secrets, or stack traces.
"""

from __future__ import annotations

import time

from django.conf import settings
from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from assistant.compiler import compile_plan
from assistant.config import OVERALL_REQUEST_TIMEOUT_S
from assistant.types import CallerScope, DomainState

from .admission import (
    QAOverloadedError,
    build_qa_overloaded_v2_ask_response,
    build_qa_overloaded_v2_plan_response,
    qa_admission_slot,
)
from .agent import run_agent_ask
from .answer_generator import synthesize_and_verify_answer
from .domain_gate import check_stage1_hard_block
from .evidence_builder import build_evidence_bundle
from .intent_summary import build_verified_context_summary, enrich_plan_summary_with_execution
from .ollama_client import OllamaPlannerError
from .planner import plan_with_llm
from .serializers import RequestValidationError, validate_assistant_v2_request
from .session_context import (
    enrich_next_conversation_context,
    parse_standalone_uuid,
    reverify_context_uuids,
)
from .trace_utils import append_trace_entry, build_trace_entry, describe_plan


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000.0, 2)


class AssistantV2PlanView(APIView):
    """POST /api/v1/assistant/v2/plan/ — classify, plan, and validate Query IR without executing it."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant_v2_plan"

    def post(self, request):
        started = time.monotonic()
        deadline = started + OVERALL_REQUEST_TIMEOUT_S
        caller_scope = CallerScope(mode="PUBLIC")
        safe_trace: list[dict] = []

        try:
            question, validated_ctx = validate_assistant_v2_request(request.data)
        except RequestValidationError as exc:
            return Response(
                {
                    "domain_state": None,
                    "execution_mode": None,
                    "interpreted_as": "",
                    "plan": None,
                    "validation_errors": [str(exc)],
                    "repair_attempts": 0,
                    "safe_trace": safe_trace,
                    "warnings": [],
                    "error_code": exc.code,
                    "duration_ms": _elapsed_ms(started),
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Stage-1 deterministic hard block: 0 DB queries, 0 LLM calls.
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
            warnings = [hard_block.explanation] if hard_block.explanation else []
            if hard_block.domain_state == DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC and hard_block.disclaimer:
                warnings.append(hard_block.disclaimer)
            return Response(
                {
                    "domain_state": hard_block.domain_state.value,
                    "execution_mode": "DIRECT",
                    "interpreted_as": hard_block.explanation or hard_block.domain_state.value,
                    "plan": {
                        "plan_id": "stage1_blocked",
                        "domain_state": hard_block.domain_state.value,
                        "output_node_id": None,
                        "nodes": [],
                    },
                    "validation_errors": [],
                    "repair_attempts": 0,
                    "safe_trace": safe_trace,
                    "warnings": warnings,
                    "error_code": hard_block.reason_code,
                    "duration_ms": _elapsed_ms(started),
                },
                status=status.HTTP_200_OK,
            )

        # DB access on v2/plan/ is strictly limited to re-verifying carried-over UUIDs.
        reverified_ctx = reverify_context_uuids(validated_ctx)
        trusted_uuids = reverified_ctx.all_uuids()

        # Standalone UUID -> deterministic DIRECT plan (0 LLM calls, NOT executed here).
        standalone_uid = parse_standalone_uuid(question)
        if standalone_uid is not None:
            plan = compile_plan(
                {
                    "plan_id": "direct_uuid_lookup",
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "output_node_id": "n2",
                    "nodes": [
                        {
                            "id": "n1",
                            "op": "resolve_entity",
                            "inputs": [],
                            "output_type": "ResolutionResult",
                            "args": {"entity": "Publication", "query": standalone_uid},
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
            append_trace_entry(
                safe_trace,
                build_trace_entry(
                    step=1,
                    op_id="planner",
                    operation="direct_plan",
                    status="ok",
                    summary="Constructed direct standalone UUID plan.",
                ),
            )
            return Response(
                {
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                    "execution_mode": "DIRECT",
                    "interpreted_as": describe_plan(plan),
                    "plan": plan.to_dict(),
                    "validation_errors": [],
                    "repair_attempts": 0,
                    "safe_trace": safe_trace,
                    "warnings": ["Direct UUID lookup checks Publication, FacultyProfile, and Department on /ask/."],
                    "error_code": None,
                    "duration_ms": _elapsed_ms(started),
                },
                status=status.HTTP_200_OK,
            )

        try:
            with qa_admission_slot():
                outcome = plan_with_llm(
                    question=question,
                    context=reverified_ctx,
                    caller_scope=caller_scope,
                    trusted_uuids=trusted_uuids,
                    deadline_monotonic=deadline,
                )
        except QAOverloadedError as exc:
            return build_qa_overloaded_v2_plan_response(exc, duration_ms=_elapsed_ms(started))
        except OllamaPlannerError as exc:
            append_trace_entry(
                safe_trace,
                build_trace_entry(
                    step=1,
                    op_id="planner",
                    operation="planner",
                    status="error",
                    summary=f"Planner failed ({exc.code}).",
                ),
            )
            return Response(
                {
                    "domain_state": None,
                    "execution_mode": "PLANNED",
                    "interpreted_as": "",
                    "plan": None,
                    "validation_errors": [],
                    "repair_attempts": 0,
                    "safe_trace": safe_trace,
                    "warnings": [str(exc)],
                    "error_code": exc.code,
                    "duration_ms": _elapsed_ms(started),
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        ds = outcome.domain_decision
        ds_label = ds.domain_state.value if ds is not None else "unclassified"
        append_trace_entry(
            safe_trace,
            build_trace_entry(
                step=1,
                op_id="planner",
                operation="planner",
                status=outcome.status,
                summary=f"Planned {ds_label} (repairs={outcome.repair_attempts}).",
            ),
        )

        warnings = list(outcome.warnings)
        if ds is not None and not ds.is_answerable:
            if ds.explanation:
                warnings.append(ds.explanation)
            if (
                ds.domain_state == DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC
                and ds.disclaimer
            ):
                warnings.append(ds.disclaimer)

        return Response(
            {
                "domain_state": ds.domain_state.value if ds is not None else None,
                "execution_mode": "PLANNED",
                "interpreted_as": outcome.interpreted_as,
                "plan": outcome.compiled_plan.to_dict() if outcome.compiled_plan is not None else None,
                "validation_errors": list(outcome.validation_errors),
                "repair_attempts": outcome.repair_attempts,
                "safe_trace": safe_trace,
                "warnings": warnings,
                "error_code": outcome.error_code,
                "duration_ms": _elapsed_ms(started),
            },
            status=status.HTTP_200_OK,
        )


class AssistantV2AskView(APIView):
    """POST /api/v1/assistant/v2/ask/ — orchestrate DIRECT/PLANNED/ADAPTIVE Query IR execution."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant_v2_ask"

    def post(self, request):
        started = time.monotonic()
        try:
            question, validated_ctx = validate_assistant_v2_request(request.data)
        except RequestValidationError as exc:
            return Response(
                {
                    "status": "failed",
                    "domain_state": None,
                    "execution_mode": None,
                    "interpreted_as": "",
                    "result_type": None,
                    "data": None,
                    "suggestions": [],
                    "clarification": None,
                    "provenance": None,
                    "safe_trace": [],
                    "warnings": [str(exc)],
                    "error_code": exc.code,
                    "next_conversation_context": None,
                    "duration_ms": _elapsed_ms(started),
                    "answer": str(exc),
                    "citations": [],
                    "evidence": None,
                    "verification_status": "not_applicable",
                    "verification_issues": [],
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        planner_mode = str(getattr(settings, "ASSISTANT_V2_PLANNER_MODE", "query_spec") or "query_spec").strip().lower()
        try:
            with qa_admission_slot():
                if planner_mode == "tools":
                    from .tool_agent import run_tools_ask

                    tools_result = run_tools_ask(question=question, validated_context=validated_ctx)
                    return Response(tools_result["body"], status=tools_result["http_status"])

                result = run_agent_ask(question=question, validated_context=validated_ctx)
                body = dict(result["body"])
                deadline_mono = result.get("_deadline_monotonic")
                remaining_deadline_s = (
                    max(0.0, float(deadline_mono) - time.monotonic())
                    if isinstance(deadline_mono, (int, float))
                    else 0.0
                )

                # QA-5: Evidence construction, bounded synthesis (when factual data exists),
                # and deterministic claim-to-evidence verification — strictly outside DB timeouts.
                include_related_faculty = bool(result.get("_include_related_faculty"))
                context_entities = tuple(result.get("_context_entities") or ())
                recent_context = result.get("_recent_context")
                bundle = build_evidence_bundle(body, include_related_faculty=include_related_faculty)
                plan_summary = enrich_plan_summary_with_execution(
                    result.get("_plan_execution_summary"),
                    ask_body=body,
                    bundle=bundle,
                )
                verified, extra_warnings = synthesize_and_verify_answer(
                    question=question,
                    ask_body=body,
                    bundle=bundle,
                    remaining_deadline_s=remaining_deadline_s,
                    plan_summary=plan_summary,
                    context_entities=context_entities,
                    recent_context=recent_context,
                )
        except QAOverloadedError as exc:
            return build_qa_overloaded_v2_ask_response(exc, duration_ms=_elapsed_ms(started))

        warnings = list(body.get("warnings") or [])
        for ew in extra_warnings:
            if ew not in warnings:
                warnings.append(ew)
        body["warnings"] = warnings
        body["answer"] = verified.answer
        body["citations"] = bundle.citations if bundle.has_factual_data else []
        body["evidence"] = bundle.to_api_dict()
        body["verification_status"] = verified.verification_status
        body["verification_issues"] = verified.issues
        verified_ctx_summary = build_verified_context_summary(
            ask_body=body,
            bundle=bundle,
            plan_summary=plan_summary,
        )
        body["next_conversation_context"] = enrich_next_conversation_context(
            body.get("next_conversation_context"),
            verified_summary=verified_ctx_summary,
        )
        body["duration_ms"] = _elapsed_ms(started)
        return Response(body, status=result["http_status"])


__all__ = [
    "AssistantV2AskView",
    "AssistantV2PlanView",
]
