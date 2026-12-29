"""URL routes for ResearchLens Q&A v2 APIs (`/api/v1/assistant/v2/*`)."""

from django.urls import path

from .views import AssistantV2AskView, AssistantV2PlanView

urlpatterns = [
    path("plan/", AssistantV2PlanView.as_view(), name="assistant-v2-plan"),
    path("ask/", AssistantV2AskView.as_view(), name="assistant-v2-ask"),
]
