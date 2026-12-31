"""Django settings for ResearchLens backend (v2.0)."""

from datetime import timedelta
import os
from pathlib import Path
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv

from .env_validation import parse_float_env, parse_int_env

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR.parent / ".env")
load_dotenv(BASE_DIR / ".env")


def _build_database_config() -> dict:
    """Configure PostgreSQL from DATABASE_URL or discrete DB_* environment variables."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        parsed = urlparse(database_url)
        return {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": parsed.path.lstrip("/") or "researchlens",
            "USER": unquote(parsed.username or "rl_admin"),
            "PASSWORD": unquote(parsed.password or ""),
            "HOST": parsed.hostname or "db",
            "PORT": str(parsed.port or 5432),
        }

    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.getenv("POSTGRES_DB", "researchlens"),
        "USER": os.getenv("POSTGRES_USER", "rl_admin"),
        "PASSWORD": os.getenv("POSTGRES_PASSWORD", "changeme_local_admin"),
        "HOST": os.getenv("DB_HOST", "db"),
        "PORT": os.getenv("DB_PORT", "5432"),
    }


SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "dev-insecure-change-me")
DEBUG = os.getenv("DJANGO_DEBUG", "True").lower() in {"1", "true", "yes"}
ALLOWED_HOSTS = [
    host.strip()
    for host in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,backend").split(",")
    if host.strip()
]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "corsheaders",
    "rest_framework",
    "accounts",
    "departments",
    "faculty",
    "publications",
    "assistant",
]

AUTH_USER_MODEL = "accounts.User"

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DB_CONN_MAX_AGE = parse_int_env("DB_CONN_MAX_AGE", 0, min_value=0, max_value=600)

DATABASES = {
    "default": {
        **_build_database_config(),
        "CONN_MAX_AGE": DB_CONN_MAX_AGE,
        "CONN_HEALTH_CHECKS": DB_CONN_MAX_AGE > 0,
    },
}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]
CORS_EXPOSE_HEADERS = ["Content-Disposition"]

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": (
        "rest_framework_simplejwt.authentication.JWTAuthentication",
    ),
    "DEFAULT_PERMISSION_CLASSES": (
        "rest_framework.permissions.IsAuthenticated",
    ),
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.PageNumberPagination",
    "PAGE_SIZE": 20,
    "DEFAULT_THROTTLE_RATES": {
        "assistant_ask": os.getenv("ASSISTANT_ASK_THROTTLE_RATE", "15/min"),
        "assistant_v2_plan": os.getenv("ASSISTANT_V2_PLAN_THROTTLE_RATE", "15/min"),
        "assistant_v2_ask": os.getenv("ASSISTANT_V2_ASK_THROTTLE_RATE", "15/min"),
        "password_reset_request": os.getenv("PASSWORD_RESET_REQUEST_THROTTLE_RATE", "5/hour"),
        "password_reset_confirm": os.getenv("PASSWORD_RESET_CONFIRM_THROTTLE_RATE", "10/hour"),
    },
}

EMAIL_BACKEND = os.getenv(
    "EMAIL_BACKEND", "django.core.mail.backends.console.EmailBackend"
)
EMAIL_HOST = os.getenv("EMAIL_HOST", "localhost")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
EMAIL_HOST_USER = os.getenv("EMAIL_HOST_USER", "")
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", "")
EMAIL_USE_TLS = os.getenv("EMAIL_USE_TLS", "True").lower() in {"1", "true", "yes"}
DEFAULT_FROM_EMAIL = os.getenv("DEFAULT_FROM_EMAIL", "ResearchLens <noreply@ddu.ac.in>")
FRONTEND_BASE_URL = os.getenv("FRONTEND_BASE_URL", "http://localhost:5173").strip().rstrip("/")
PASSWORD_RESET_TIMEOUT = int(os.getenv("PASSWORD_RESET_TIMEOUT", "3600"))

SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(minutes=int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", "30"))),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=int(os.getenv("JWT_REFRESH_TOKEN_DAYS", "7"))),
    "ROTATE_REFRESH_TOKENS": False,
    "AUTH_HEADER_TYPES": ("Bearer",),
    "USER_ID_FIELD": "id",
    "USER_ID_CLAIM": "user_id",
}

OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "researchlens-dev@ddu.ac.in")
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
CROSSREF_MAILTO = os.getenv("CROSSREF_MAILTO", "researchlens-dev@ddu.ac.in")
NLP_SERVICE_URL = os.getenv("NLP_SERVICE_URL", "http://nlp:8001")
EMBEDDING_MODEL = (
    os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    or "BAAI/bge-small-en-v1.5"
)
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
QUERY_PLANNER_LLM_FALLBACK_ENABLED = (
    os.getenv("QUERY_PLANNER_LLM_FALLBACK_ENABLED", "False").strip().lower()
    in {"1", "true", "yes"}
)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434").strip().rstrip("/")
OLLAMA_ANSWER_MODEL = os.getenv("OLLAMA_ANSWER_MODEL", "qwen3:4b-instruct-2507-q4_K_M").strip()
OLLAMA_ANSWER_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_ANSWER_TIMEOUT_SECONDS", "60.0"))
OLLAMA_DISABLE_THINKING = os.getenv("OLLAMA_DISABLE_THINKING", "false").strip().lower() in {"1", "true", "yes"}
QUERY_PLANNER_OLLAMA_MODEL = os.getenv("QUERY_PLANNER_OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M").strip()
ASSISTANT_V2_PLANNER_MODE = os.getenv("ASSISTANT_V2_PLANNER_MODE", "query_spec").strip()
QUERY_PLANNER_TIMEOUT_SECONDS = float(os.getenv("QUERY_PLANNER_TIMEOUT_SECONDS", "5.0"))
ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS = float(os.getenv("ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS", "25.0"))
ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS = float(os.getenv("ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS", "25.0"))
ASSISTANT_V2_REACT_THINKING = os.getenv("ASSISTANT_V2_REACT_THINKING", "true").strip().lower() in {"1", "true", "yes"}
QA_MAX_CONCURRENT = parse_int_env("QA_MAX_CONCURRENT", 2, min_value=1, max_value=8)
QA_MAX_WAITING = parse_int_env("QA_MAX_WAITING", 2, min_value=0, max_value=8)
QA_QUEUE_WAIT_SECONDS = parse_float_env("QA_QUEUE_WAIT_SECONDS", 2.0, min_value=0.5, max_value=30.0)
OLLAMA_CONNECT_TIMEOUT_SECONDS = parse_float_env(
    "OLLAMA_CONNECT_TIMEOUT_SECONDS", 5.0, min_value=1.0, max_value=15.0
)
EMBEDDING_SYNC_READ_TIMEOUT_SECONDS = parse_float_env(
    "EMBEDDING_SYNC_READ_TIMEOUT_SECONDS", 5.0, min_value=1.0, max_value=30.0
)
PUBLICATION_VECTOR_MIN_SIMILARITY = float(os.getenv("PUBLICATION_VECTOR_MIN_SIMILARITY", "0.62"))
FACULTY_VECTOR_MIN_SIMILARITY = float(os.getenv("FACULTY_VECTOR_MIN_SIMILARITY", "0.60"))

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "enrichment": {
            "format": "%(levelname)s %(asctime)s %(name)s %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "enrichment",
        },
    },
    "loggers": {
        "publications.providers": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
        "publications.discovery": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
        "publications.embedding_sync": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
        "assistant.admission": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False,
        },
        "django.request": {
            "handlers": ["console"],
            "level": "WARNING",
            "propagate": False,
        },
    },
}
