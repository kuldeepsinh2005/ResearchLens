"""Production Django settings overlay for ResearchLens.

Imports the established base settings unchanged and applies explicit,
environment-driven production configuration without altering development defaults.
Never makes outbound network calls (e.g. Ollama /api/tags) during import/startup.
"""

import os

from django.core.exceptions import ImproperlyConfigured

from .env_validation import (
    parse_int_env,
    validate_allowed_hosts,
    validate_db_password,
    validate_http_url,
    validate_origin_list,
    validate_qa_gunicorn_config,
)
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

    db_pwd_source = "DATABASE_URL" if os.getenv("DATABASE_URL", "").strip() else "POSTGRES_PASSWORD"
    try:
        validate_db_password(DATABASES["default"].get("PASSWORD", ""), name=db_pwd_source)
    except ValueError as exc:
        raise ImproperlyConfigured(str(exc)) from exc

    try:
        ALLOWED_HOSTS = validate_allowed_hosts(_env_csv("DJANGO_ALLOWED_HOSTS"))
    except ValueError as exc:
        raise ImproperlyConfigured(str(exc)) from exc
else:
    ALLOWED_HOSTS = _env_csv("DJANGO_ALLOWED_HOSTS")

# Reverse-proxy & TLS security flags (direct LAN Nginx edge proxy defaults to 1 trusted hop).
try:
    DJANGO_NUM_PROXIES = parse_int_env("DJANGO_NUM_PROXIES", 1, min_value=0, max_value=5)
    SECURE_HSTS_SECONDS = parse_int_env("DJANGO_SECURE_HSTS_SECONDS", 0, min_value=0, max_value=63072000)
except ValueError as exc:
    raise ImproperlyConfigured(str(exc)) from exc

REST_FRAMEWORK = {
    **REST_FRAMEWORK,
    "NUM_PROXIES": DJANGO_NUM_PROXIES,
}

SECURE_SSL_REDIRECT = _env_bool("DJANGO_SECURE_SSL_REDIRECT", False)
# Keep internal Docker HTTP health checks (/api/v1/health/) exempt from HTTPS redirect loops.
SECURE_REDIRECT_EXEMPT = [r"^api/v1/health/?$"]
USE_X_FORWARDED_HOST = False

if _env_bool("DJANGO_USE_X_FORWARDED_PROTO", True) and DJANGO_NUM_PROXIES >= 1:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
else:
    SECURE_PROXY_SSL_HEADER = None

SESSION_COOKIE_SECURE = _env_bool("DJANGO_SESSION_COOKIE_SECURE", False)
CSRF_COOKIE_SECURE = _env_bool("DJANGO_CSRF_COOKIE_SECURE", False)
SECURE_HSTS_INCLUDE_SUBDOMAINS = _env_bool("DJANGO_SECURE_HSTS_INCLUDE_SUBDOMAINS", False)
SECURE_HSTS_PRELOAD = _env_bool("DJANGO_SECURE_HSTS_PRELOAD", False)
SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = "DENY"

try:
    CSRF_TRUSTED_ORIGINS = validate_origin_list(
        "DJANGO_CSRF_TRUSTED_ORIGINS",
        _env_csv("DJANGO_CSRF_TRUSTED_ORIGINS"),
        require_https=(not DEBUG and SECURE_SSL_REDIRECT),
    )
    CORS_ALLOWED_ORIGINS = validate_origin_list(
        "CORS_ALLOWED_ORIGINS",
        _env_csv("CORS_ALLOWED_ORIGINS"),
        require_https=False,
    )
    if not DEBUG:
        OLLAMA_BASE_URL = validate_http_url("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
        NLP_SERVICE_URL = validate_http_url("NLP_SERVICE_URL", NLP_SERVICE_URL)
except ValueError as exc:
    raise ImproperlyConfigured(str(exc)) from exc

if not DEBUG:
    if not OLLAMA_ANSWER_MODEL:
        raise ImproperlyConfigured("OLLAMA_ANSWER_MODEL must be explicitly set and non-empty in production.")
    if not QUERY_PLANNER_OLLAMA_MODEL:
        raise ImproperlyConfigured(
            "QUERY_PLANNER_OLLAMA_MODEL must be explicitly set and non-empty in production."
        )

# Static files collected into STATIC_ROOT and served read-only by Nginx.
STATIC_ROOT = BASE_DIR / "staticfiles"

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
