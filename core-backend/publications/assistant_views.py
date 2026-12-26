"""Read-only API view for Step 6 query planning and context preparation."""

from __future__ import annotations

from rest_framework import status
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from .context_builder import execute_plan_and_build_context, validate_context_limits
from .query_planner import plan_query, validate_conversation_context


class AssistantPlanView(APIView):
    """Plan a natural-language question and return bounded, public-safe evidence context.

    Strictly read-only. Does NOT persist conversation history or generate LLM answers (Step 7).
    """

    permission_classes = [AllowAny]

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        max_pubs, max_faculty = validate_context_limits(
            data.get("max_publications"),
            data.get("max_faculty"),
        )
        conversation_context = validate_conversation_context(data.get("conversation_context"))
        plan = plan_query(
            data.get("question"),
            conversation_context=conversation_context,
        )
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
