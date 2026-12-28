"""Django AppConfig for the ResearchLens assistant Query IR package."""

from django.apps import AppConfig


class AssistantConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "assistant"
    verbose_name = "ResearchLens Assistant v2 (Query IR)"
