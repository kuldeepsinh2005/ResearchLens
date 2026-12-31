"""Small validation helpers for Stage A operational environment variables."""

from __future__ import annotations

import math
import os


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


__all__ = [
    "parse_float_env",
    "parse_int_env",
    "validate_float_value",
    "validate_int_value",
]
