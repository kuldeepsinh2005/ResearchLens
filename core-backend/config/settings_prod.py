"""Production Django settings overlay for ResearchLens.

Imports the established base settings unchanged and applies explicit,
environment-driven production configuration without altering development defaults.
"""

import os

from django.core.exceptions import ImproperlyConfigured

from .env_validation import validate_qa_gunicorn_config
from .settings import *  # noqa: F401, F403


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes"}


def _env_csv(name: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


_DISALLOWED_SECRET_KEYS = {
    "",
    "dev-insecure-change-me",
    "dev-insecure-change-me-at-least-32-bytes-long",
    "replace-with-a-long-random-django-secret-key",
    "replace-with-a-50-plus-char-random-secret-key",
}

DEBUG = _env_bool("DJANGO_DEBUG", False)
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "").strip()

if not DEBUG:
    if SECRET_KEY in _DISALLOWED_SECRET_KEYS or len(SECRET_KEY) < 32:
        raise ImproperlyConfigured(
            "DJANGO_SECRET_KEY must be set to a strong random value (at least 32 characters) in production."
        )

ALLOWED_HOSTS = _env_csv("DJANGO_ALLOWED_HOSTS")
if not DEBUG and (not ALLOWED_HOSTS or "*" in ALLOWED_HOSTS):
    raise ImproperlyConfigured(
        "DJANGO_ALLOWED_HOSTS must list explicit hostnames in production (wildcards are not allowed)."
    )

CSRF_TRUSTED_ORIGINS = _env_csv("DJANGO_CSRF_TRUSTED_ORIGINS")
CORS_ALLOWED_ORIGINS = _env_csv("CORS_ALLOWED_ORIGINS")

# Static files collected into STATIC_ROOT and served read-only by Nginx.
STATIC_ROOT = BASE_DIR / "staticfiles"

# Reverse-proxy & TLS security flags (configurable so local HTTP validation works
# without silently breaking; enable these when terminating HTTPS in front of Nginx).
if _env_bool("DJANGO_USE_X_FORWARDED_PROTO", True):
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

SECURE_SSL_REDIRECT = _env_bool("DJANGO_SECURE_SSL_REDIRECT", False)
SESSION_COOKIE_SECURE = _env_bool("DJANGO_SESSION_COOKIE_SECURE", False)
CSRF_COOKIE_SECURE = _env_bool("DJANGO_CSRF_COOKIE_SECURE", False)
SECURE_HSTS_SECONDS = int(os.getenv("DJANGO_SECURE_HSTS_SECONDS", "0"))
SECURE_HSTS_INCLUDE_SUBDOMAINS = _env_bool("DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS", False)
SECURE_HSTS_PRELOAD = _env_bool("DJANGO_SECURE_HSTS_PRELOAD", False)
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = "DENY"

# Enforce backend-qa single-worker and Gunicorn thread headroom invariants strictly
# on the dedicated production backend-qa service (never on backend-web, migrate, or dev).
if os.getenv("BACKEND_SERVICE_ROLE", "").strip().lower() == "qa":
    try:
        validate_qa_gunicorn_config(
            os.environ,
            max_concurrent=QA_MAX_CONCURRENT,
            max_waiting=QA_MAX_WAITING,
        )
    except ValueError as exc:
        raise ImproperlyConfigured(str(exc)) from exc
