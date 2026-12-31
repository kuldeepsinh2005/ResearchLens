"""Small validation helpers for Stage A operational environment variables."""

from __future__ import annotations

import math
import os
import shlex
from typing import Mapping
from urllib.parse import urlparse

DISALLOWED_DB_PASSWORDS = frozenset(
    {
        "postgres",
        "password",
        "admin",
        "changeme",
        "changeme_local_admin",
        "replace-with-strong-unique-db-password",
    }
)
MIN_PROD_DB_PASSWORD_LENGTH = 16


def validate_db_password(value: object, *, name: str = "POSTGRES_PASSWORD") -> None:
    """Validate production database password without echoing secret values in errors."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be set to a strong non-empty password in production.")
    stripped = value.strip()
    if stripped.lower() in DISALLOWED_DB_PASSWORDS:
        raise ValueError(f"{name} uses a known weak or placeholder value and must be replaced.")
    if len(stripped) < MIN_PROD_DB_PASSWORD_LENGTH:
        raise ValueError(
            f"{name} must be at least {MIN_PROD_DB_PASSWORD_LENGTH} characters long in production."
        )


def validate_allowed_hosts(hosts: list[str]) -> list[str]:
    """Validate DJANGO_ALLOWED_HOSTS entries for production (no blanks or wildcards)."""
    cleaned: list[str] = []
    for raw in hosts:
        item = raw.strip() if isinstance(raw, str) else ""
        if not item:
            continue
        if "*" in item:
            raise ValueError(
                "DJANGO_ALLOWED_HOSTS must list explicit hostnames in production (wildcards are not allowed)."
            )
        if "://" in item or "/" in item or any(ch.isspace() for ch in item):
            raise ValueError(
                f"DJANGO_ALLOWED_HOSTS entry {item!r} must be a hostname without scheme, path, or whitespace."
            )
        cleaned.append(item)
    if not cleaned:
        raise ValueError(
            "DJANGO_ALLOWED_HOSTS must list explicit hostnames in production (wildcards are not allowed)."
        )
    return cleaned


def validate_http_url(name: str, value: object, *, require_https: bool = False) -> str:
    """Validate an HTTP(S) URL setting without exposing credentials in errors."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a valid HTTP(S) URL.")
    raw = value.strip()
    if any(ch.isspace() or ord(ch) < 0x20 for ch in raw):
        raise ValueError(f"{name} must not contain whitespace or control characters.")
    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    allowed_schemes = ("https",) if require_https else ("http", "https")
    if scheme not in allowed_schemes:
        expected = "https" if require_https else "http or https"
        raise ValueError(f"{name} must use scheme {expected}.")
    if not parsed.hostname:
        raise ValueError(f"{name} must include a valid hostname.")
    if parsed.port is not None:
        _ = parsed.port  # raises ValueError on malformed port
    return raw.rstrip("/")


def validate_origin_list(name: str, origins: list[str], *, require_https: bool = False) -> list[str]:
    """Validate CSRF/CORS origin entries (scheme://host[:port], no path/query/fragment)."""
    validated: list[str] = []
    for raw in origins:
        item = raw.strip() if isinstance(raw, str) else ""
        if not item:
            continue
        if any(ch.isspace() or ord(ch) < 0x20 for ch in item):
            raise ValueError(f"{name} contains an origin with invalid whitespace or control characters.")
        parsed = urlparse(item)
        scheme = parsed.scheme.lower()
        allowed_schemes = ("https",) if require_https else ("http", "https")
        if scheme not in allowed_schemes:
            expected = "https://" if require_https else "http:// or https://"
            raise ValueError(f"{name} origin must start with {expected}.")
        if not parsed.hostname:
            raise ValueError(f"{name} contains an origin without a hostname.")
        if parsed.username or parsed.password:
            raise ValueError(f"{name} origins must not contain embedded credentials.")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.params:
            raise ValueError(f"{name} origins must be scheme://host[:port] without path, query, or fragment.")
        try:
            _ = parsed.port
        except ValueError as exc:
            raise ValueError(f"{name} contains an origin with an invalid port.") from exc
        validated.append(item.rstrip("/"))
    return validated


def validate_int_value(
    name: str,
    value: object,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Validate an integer setting/env value within [min_value, max_value]."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer between {min_value} and {max_value}, got {value!r}.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"true", "false"}:
            raise ValueError(
                f"{name} must be an integer between {min_value} and {max_value}, got {value!r}."
            )
        try:
            parsed = int(stripped, 10)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be an integer between {min_value} and {max_value}, got {value!r}."
            ) from exc
    else:
        raise ValueError(f"{name} must be an integer between {min_value} and {max_value}, got {value!r}.")

    if parsed < min_value or parsed > max_value:
        raise ValueError(
            f"{name} must be between {min_value} and {max_value}, got {parsed}."
        )
    return parsed


def validate_float_value(
    name: str,
    value: object,
    *,
    min_value: float,
    max_value: float,
    allow_zero: bool = False,
) -> float:
    """Validate a finite floating-point setting/env value within [min_value, max_value]."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number between {min_value} and {max_value}, got {value!r}.")
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(
                f"{name} must be a finite number between {min_value} and {max_value}, got {value!r}."
            )
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise ValueError(
                f"{name} must be a finite number between {min_value} and {max_value}, got {value!r}."
            ) from exc
    else:
        raise ValueError(
            f"{name} must be a finite number between {min_value} and {max_value}, got {value!r}."
        )

    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite (NaN/Inf rejected), got {value!r}.")
    if not allow_zero and parsed <= 0.0:
        raise ValueError(f"{name} must be greater than 0, got {parsed}.")
    if parsed < min_value or parsed > max_value:
        raise ValueError(
            f"{name} must be between {min_value} and {max_value}, got {parsed}."
        )
    return parsed


def parse_int_env(
    name: str,
    default: int,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Read and validate an integer environment variable, using default when unset."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return validate_int_value(name, raw, min_value=min_value, max_value=max_value)


def parse_float_env(
    name: str,
    default: float,
    *,
    min_value: float,
    max_value: float,
    allow_zero: bool = False,
) -> float:
    """Read and validate a finite float environment variable, using default when unset."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return validate_float_value(
        name,
        raw,
        min_value=min_value,
        max_value=max_value,
        allow_zero=allow_zero,
    )


def _validate_single_worker_env(name: str, raw: str) -> None:
    parsed = validate_int_value(name, raw, min_value=1, max_value=64)
    if parsed != 1:
        raise ValueError(
            f"Unsupported backend-qa worker count override: {name}={raw!r}. "
            "backend-qa must run with exactly 1 Gunicorn worker because Q&A admission control is process-local."
        )


def _inspect_gunicorn_cmd_args(raw: str) -> tuple[int | None, int | None]:
    """Parse GUNICORN_CMD_ARGS for worker/thread flags that override Compose CLI flags."""
    if not raw.strip():
        return None, None
    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"GUNICORN_CMD_ARGS could not be parsed: {exc}") from exc

    worker_override: int | None = None
    thread_override: int | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in {"-w", "--workers"}:
            if idx + 1 >= len(tokens):
                raise ValueError(f"GUNICORN_CMD_ARGS flag {tok!r} is missing a value.")
            val = tokens[idx + 1]
            worker_override = validate_int_value("GUNICORN_CMD_ARGS --workers", val, min_value=1, max_value=64)
            idx += 2
            continue
        if tok.startswith("--workers="):
            val = tok.split("=", 1)[1]
            worker_override = validate_int_value("GUNICORN_CMD_ARGS --workers", val, min_value=1, max_value=64)
            idx += 1
            continue
        if tok.startswith("-w="):
            val = tok.split("=", 1)[1]
            worker_override = validate_int_value("GUNICORN_CMD_ARGS -w", val, min_value=1, max_value=64)
            idx += 1
            continue
        if tok.startswith("-w") and len(tok) > 2:
            val = tok[2:]
            worker_override = validate_int_value("GUNICORN_CMD_ARGS -w", val, min_value=1, max_value=64)
            idx += 1
            continue
        if tok == "--threads":
            if idx + 1 >= len(tokens):
                raise ValueError("GUNICORN_CMD_ARGS flag '--threads' is missing a value.")
            val = tokens[idx + 1]
            thread_override = validate_int_value("GUNICORN_CMD_ARGS --threads", val, min_value=1, max_value=128)
            idx += 2
            continue
        if tok.startswith("--threads="):
            val = tok.split("=", 1)[1]
            thread_override = validate_int_value("GUNICORN_CMD_ARGS --threads", val, min_value=1, max_value=128)
            idx += 1
            continue
        idx += 1
    return worker_override, thread_override


def validate_qa_gunicorn_config(
    environ: Mapping[str, str] | None = None,
    *,
    max_concurrent: object = 2,
    max_waiting: object = 2,
    default_threads: int = 6,
) -> int:
    """Validate backend-qa Gunicorn worker/thread invariants before serving traffic."""
    env = os.environ if environ is None else environ
    eff_concurrent = validate_int_value("QA_MAX_CONCURRENT", max_concurrent, min_value=1, max_value=8)
    eff_waiting = validate_int_value("QA_MAX_WAITING", max_waiting, min_value=0, max_value=8)

    raw_threads = env.get("QA_GUNICORN_THREADS")
    if raw_threads is None:
        eff_threads = default_threads
    else:
        eff_threads = validate_int_value("QA_GUNICORN_THREADS", raw_threads, min_value=1, max_value=128)

    for worker_var in ("QA_GUNICORN_WORKERS", "WEB_CONCURRENCY"):
        if worker_var in env and env[worker_var] is not None:
            _validate_single_worker_env(worker_var, env[worker_var])

    cmd_args = env.get("GUNICORN_CMD_ARGS")
    if cmd_args is not None:
        worker_override, thread_override = _inspect_gunicorn_cmd_args(cmd_args)
        if worker_override is not None and worker_override != 1:
            raise ValueError(
                f"Unsupported backend-qa worker count override: GUNICORN_CMD_ARGS specifies "
                f"workers={worker_override}. backend-qa must run with exactly 1 Gunicorn worker "
                "because Q&A admission control is process-local."
            )
        if thread_override is not None:
            if raw_threads is not None and thread_override != eff_threads:
                raise ValueError(
                    f"Conflicting backend-qa thread configuration: GUNICORN_CMD_ARGS specifies "
                    f"--threads={thread_override}, which differs from QA_GUNICORN_THREADS={eff_threads}."
                )
            eff_threads = thread_override

    required_threads = eff_concurrent + eff_waiting + 2
    if eff_threads < required_threads:
        raise ValueError(
            "Invalid backend-qa Gunicorn thread configuration: "
            "QA_GUNICORN_THREADS must be >= QA_MAX_CONCURRENT + QA_MAX_WAITING + 2 "
            f"(QA_GUNICORN_THREADS={eff_threads}, "
            f"QA_MAX_CONCURRENT={eff_concurrent}, "
            f"QA_MAX_WAITING={eff_waiting}, "
            f"minimum required={required_threads})."
        )
    return eff_threads


__all__ = [
    "DISALLOWED_DB_PASSWORDS",
    "MIN_PROD_DB_PASSWORD_LENGTH",
    "parse_float_env",
    "parse_int_env",
    "validate_allowed_hosts",
    "validate_db_password",
    "validate_float_value",
    "validate_http_url",
    "validate_int_value",
    "validate_origin_list",
    "validate_qa_gunicorn_config",
]
