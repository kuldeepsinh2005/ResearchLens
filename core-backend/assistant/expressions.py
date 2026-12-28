"""Typed declarative predicate, logical, relative-date, and derived expressions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
import math
from typing import Any
import uuid

from .config import MAX_IN_LIST_ITEMS
from .types import DerivedOperator


class PredicateOperator(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    IN = "in"
    NOT_IN = "not_in"
    BETWEEN = "between"
    CONTAINS = "contains"
    STARTS_WITH = "starts_with"
    IS_NULL = "is_null"
    IS_NOT_NULL = "is_not_null"
    IS_BLANK = "is_blank"
    IS_NOT_BLANK = "is_not_blank"


class LogicalOperator(str, Enum):
    AND = "AND"
    OR = "OR"
    NOT = "NOT"


class RelativeDateUnit(str, Enum):
    DAYS = "days"
    MONTHS = "months"
    YEARS = "years"


class FieldDataType(str, Enum):
    UUID = "uuid"
    STRING = "string"
    TEXT = "text"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    ENUM = "enum"
    STRING_LIST = "string_list"


@dataclass(frozen=True)
class RelativeDateWindow:
    """Declarative relative window resolved later via django.utils.timezone.localdate()."""

    amount: int
    unit: RelativeDateUnit
    direction: str = "past"  # "past" or "current_calendar_year"

    def __post_init__(self) -> None:
        if isinstance(self.amount, bool) or not isinstance(self.amount, int) or self.amount <= 0:
            raise ValueError("RelativeDateWindow.amount must be a positive integer (not bool).")
        if not isinstance(self.unit, RelativeDateUnit):
            raise ValueError(f"Invalid RelativeDateUnit: {self.unit!r}")
        if self.direction not in {"past", "current_calendar_year"}:
            raise ValueError(f"Invalid RelativeDateWindow.direction: {self.direction!r}")
        if self.direction == "current_calendar_year" and self.amount != 1:
            raise ValueError("RelativeDateWindow with direction='current_calendar_year' requires amount == 1.")


@dataclass(frozen=True)
class Predicate:
    """Atomic typed predicate expression (no SQL/ORM/Python)."""

    field: str
    op: PredicateOperator
    value: Any = None


@dataclass(frozen=True)
class LogicalExpression:
    """Boolean composition of predicates / nested logical expressions."""

    op: LogicalOperator
    children: tuple[Predicate | LogicalExpression, ...]


@dataclass(frozen=True)
class DerivedExpression:
    """Typed derived arithmetic/comparison expression."""

    op: DerivedOperator
    left_ref: str
    right_ref: str | None = None
    constant: int | float | None = None


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    """Return True for non-bool ints (always finite) and finite floats without raising OverflowError."""
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    return False


def _is_valid_date_value(val: Any) -> bool:
    if isinstance(val, date):
        return True
    if isinstance(val, str):
        try:
            date.fromisoformat(val)
            return True
        except ValueError:
            return False
    return False


def _matches_scalar_type(val: Any, dtype: FieldDataType, allowed_enum_values: frozenset[str] = frozenset()) -> bool:
    if dtype == FieldDataType.INTEGER:
        return _is_strict_int(val)
    if dtype == FieldDataType.FLOAT:
        return _is_finite_number(val)
    if dtype == FieldDataType.BOOLEAN:
        return isinstance(val, bool)
    if dtype == FieldDataType.DATE:
        return _is_valid_date_value(val)
    if dtype == FieldDataType.UUID:
        if not isinstance(val, str):
            return False
        try:
            uuid.UUID(val)
            return True
        except ValueError:
            return False
    if dtype in {FieldDataType.STRING, FieldDataType.TEXT}:
        return isinstance(val, str)
    if dtype == FieldDataType.ENUM:
        return isinstance(val, str) and (not allowed_enum_values or val in allowed_enum_values)
    if dtype == FieldDataType.STRING_LIST:
        return isinstance(val, str) or (isinstance(val, list) and all(isinstance(x, str) for x in val))
    return False


def blank_semantics_description(dtype: FieldDataType, nullable: bool) -> str:
    """Explicit contract separating `is_null` from `is_blank` by field type."""
    if dtype == FieldDataType.STRING_LIST:
        return "is_blank: empty list [] (or null if nullable); distinct from is_null."
    if dtype in {FieldDataType.STRING, FieldDataType.TEXT}:
        return (
            "is_blank: empty or whitespace-only string (or null if nullable); "
            "is_null checks SQL NULL strictly."
        )
    if dtype == FieldDataType.INTEGER and not nullable:
        return "Non-nullable integer: is_null and is_blank are always disallowed/false."
    return f"Type {dtype.value} (nullable={nullable}): is_null checks SQL NULL only; is_blank applies only to strings/lists."


def validate_predicate_operand(
    op: PredicateOperator,
    value: Any,
    dtype: FieldDataType,
    *,
    nullable: bool,
    allowed_enum_values: frozenset[str] = frozenset(),
) -> list[str]:
    """Validate predicate operator + operand type independently of ORM execution."""
    errors: list[str] = []

    if op in {PredicateOperator.IS_NULL, PredicateOperator.IS_NOT_NULL}:
        if not nullable:
            errors.append(
                f"Operator '{op.value}' is disallowed on non-nullable field (type={dtype.value}); "
                "NULL checks are only meaningful on nullable fields."
            )
            return errors
        if value is not None:
            errors.append(f"Operator '{op.value}' must not carry a non-null operand value.")
        return errors

    if op in {PredicateOperator.IS_BLANK, PredicateOperator.IS_NOT_BLANK}:
        if dtype not in {FieldDataType.STRING, FieldDataType.TEXT, FieldDataType.STRING_LIST}:
            errors.append(
                f"Operator '{op.value}' is only valid for string/text/string_list fields (got {dtype.value})."
            )
        if value is not None:
            errors.append(f"Operator '{op.value}' must not carry a non-null operand value.")
        return errors

    if op in {PredicateOperator.GT, PredicateOperator.GTE, PredicateOperator.LT, PredicateOperator.LTE}:
        if dtype not in {FieldDataType.INTEGER, FieldDataType.FLOAT, FieldDataType.DATE}:
            errors.append(f"Operator '{op.value}' requires an ordered field type (integer/float/date), got {dtype.value}.")
            return errors
        if not _matches_scalar_type(value, dtype):
            errors.append(f"Operator '{op.value}' operand does not match field type {dtype.value}.")
        return errors

    if op == PredicateOperator.BETWEEN:
        if dtype not in {FieldDataType.INTEGER, FieldDataType.FLOAT, FieldDataType.DATE}:
            errors.append(f"Operator 'between' requires integer, float, or date field, got {dtype.value}.")
            return errors
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            errors.append("Operator 'between' requires a 2-element ordered list [low, high].")
            return errors
        lo, hi = value
        if not (_matches_scalar_type(lo, dtype) and _matches_scalar_type(hi, dtype)):
            errors.append(f"Operator 'between' bounds must both be valid {dtype.value} values (not bool).")
            return errors
        if dtype == FieldDataType.DATE:
            lo_cmp = lo if isinstance(lo, date) else date.fromisoformat(lo)
            hi_cmp = hi if isinstance(hi, date) else date.fromisoformat(hi)
        else:
            lo_cmp, hi_cmp = lo, hi
        if lo_cmp > hi_cmp:
            errors.append("Operator 'between' requires low <= high.")
        return errors

    if op in {PredicateOperator.IN, PredicateOperator.NOT_IN}:
        if not isinstance(value, (list, tuple)) or len(value) == 0:
            errors.append(f"Operator '{op.value}' requires a non-empty list.")
            return errors
        if len(value) > MAX_IN_LIST_ITEMS:
            errors.append(f"Operator '{op.value}' list exceeds max {MAX_IN_LIST_ITEMS} items.")
            return errors
        for item in value:
            if not _matches_scalar_type(item, dtype, allowed_enum_values):
                errors.append(
                    f"Operator '{op.value}' contains an item incompatible with {dtype.value}."
                )
                break
        return errors

    if op in {PredicateOperator.CONTAINS, PredicateOperator.STARTS_WITH}:
        if dtype not in {FieldDataType.STRING, FieldDataType.TEXT, FieldDataType.STRING_LIST}:
            errors.append(
                f"Operator '{op.value}' is only valid on string/text/string_list fields (got {dtype.value})."
            )
            return errors
        if op == PredicateOperator.STARTS_WITH and dtype == FieldDataType.STRING_LIST:
            errors.append("Operator 'starts_with' is not valid on string_list fields.")
            return errors
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Operator '{op.value}' requires a non-empty string operand.")
        return errors

    if op in {PredicateOperator.EQ, PredicateOperator.NEQ}:
        if not _matches_scalar_type(value, dtype, allowed_enum_values):
            errors.append(f"Operator '{op.value}' operand is incompatible with {dtype.value}.")
        return errors

    errors.append(f"Unsupported predicate operator: {op!r}")
    return errors
