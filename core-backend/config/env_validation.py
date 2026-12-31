"""Small validation helpers for Stage A operational environment variables."""

from __future__ import annotations

import math
import os
import shlex
from typing import Mapping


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
    "parse_float_env",
    "parse_int_env",
    "validate_float_value",
    "validate_int_value",
    "validate_qa_gunicorn_config",
]
