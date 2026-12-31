"""Read-only API view for Step 6 query planning and context preparation."""

from __future__ import annotations

from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from assistant.admission import (
    QAOverloadedError,
    build_qa_overloaded_v1_response,
    qa_admission_slot,
)

from .answer_generator import generate_grounded_answer
from .context_builder import execute_plan_and_build_context, validate_context_limits
from .query_planner import plan_query, validate_conversation_context, validate_question


class AssistantPlanView(APIView):
    """Plan a natural-language question and return bounded, public-safe evidence context.

    Strictly read-only. Does NOT persist conversation history or generate LLM answers (Step 7).
    """

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant_plan"

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        max_pubs, max_faculty = validate_context_limits(
            data.get("max_publications"),
            data.get("max_faculty"),
        )
        conversation_context = validate_conversation_context(data.get("conversation_context"))
        question = validate_question(data.get("question"))
        try:
            plan = plan_query(
                question,
                conversation_context=conversation_context,
            )
        except QAOverloadedError as exc:
            return build_qa_overloaded_v1_response(exc)
        context = execute_plan_and_build_context(
            plan,
            max_publications=max_pubs,
            max_faculty=max_faculty,
        )
        return Response(
            {
                "plan": plan,
                "context": context,
            },
            status=status.HTTP_200_OK,
        )


class AssistantAskView(APIView):
    """Run Step 6 planning/retrieval and generate a citation-validated answer via Ollama (Step 7).

    Strictly read-only. Does NOT persist conversation history or expose private data.
    Protected by DRF ScopedRateThrottle ('assistant_ask').
    """

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "assistant_ask"

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        max_pubs, max_faculty = validate_context_limits(
            data.get("max_publications"),
            data.get("max_faculty"),
        )
        conversation_context = validate_conversation_context(data.get("conversation_context"))
        question = validate_question(data.get("question"))
        try:
            with qa_admission_slot():
                plan = plan_query(
                    question,
                    conversation_context=conversation_context,
                )
                context = execute_plan_and_build_context(
                    plan,
                    max_publications=max_pubs,
                    max_faculty=max_faculty,
                )
                generated = generate_grounded_answer(
                    plan,
                    context,
                    recent_messages=conversation_context["recent_messages"],
                )
        except QAOverloadedError as exc:
            return build_qa_overloaded_v1_response(exc)

        http_status = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if generated["status"] == "error"
            and generated.get("error_code") in {"service_unavailable", "timeout", "model_not_found"}
            else status.HTTP_200_OK
        )
        return Response(
            {
                **generated,
                "plan": {
                    "intent": plan["intent"],
                    "planner_source": plan["planner_source"],
                    "filters": plan["filters"],
                    "requires_clarification": plan["requires_clarification"],
                },
                "evidence": {
                    "publications": context["publications"],
                    "related_suggestions": context.get("related_suggestions", []),
                    "faculty": context["faculty"],
                    "analytics": context["analytics"],
                    "evidence_ids": context["evidence_ids"],
                },
            },
            status=http_status,
        )
