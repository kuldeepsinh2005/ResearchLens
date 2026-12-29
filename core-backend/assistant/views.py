"""DRF views for ResearchLens Q&A v2 (`plan/` and `ask/`) — QA-4.

Read-only public APIs (`AllowAny` with server-enforced `CallerScope(mode="PUBLIC")`),
independently protected by DRF `ScopedRateThrottle` (`assistant_v2_plan`,
`assistant_v2_ask`). Zero QA-5 answer synthesis, zero DB/Redis chat persistence,
and zero leakage of prompts, SQL, secrets, or stack traces.
"""

from __future__ import annotations

import time

from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from assistant.compiler import compile_plan
from assistant.config import OVERALL_REQUEST_TIMEOUT_S
from assistant.types import CallerScope, DomainState

from .agent import run_agent_ask
from .domain_gate import check_stage1_hard_block
from .ollama_client import OllamaPlannerError
from .planner import plan_with_llm
from .serializers import RequestValidationError, validate_assistant_v2_request
from .session_context import parse_standalone_uuid, reverify_context_uuids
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
            outcome = plan_with_llm(
                question=question,
                context=reverified_ctx,
                caller_scope=caller_scope,
                trusted_uuids=trusted_uuids,
                deadline_monotonic=deadline,
            )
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
                    "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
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

        append_trace_entry(
            safe_trace,
            build_trace_entry(
                step=1,
                op_id="planner",
                operation="planner",
                status=outcome.status,
                summary=f"Planned {outcome.domain_decision.domain_state.value} (repairs={outcome.repair_attempts}).",
            ),
        )

        warnings = list(outcome.warnings)
        if not outcome.domain_decision.is_answerable:
            if outcome.domain_decision.explanation:
                warnings.append(outcome.domain_decision.explanation)
            if (
                outcome.domain_decision.domain_state == DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC
                and outcome.domain_decision.disclaimer
            ):
                warnings.append(outcome.domain_decision.disclaimer)

        return Response(
            {
                "domain_state": outcome.domain_decision.domain_state.value,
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
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        result = run_agent_ask(question=question, validated_context=validated_ctx)
        return Response(result["body"], status=result["http_status"])


__all__ = [
    "AssistantV2AskView",
    "AssistantV2PlanView",
]
