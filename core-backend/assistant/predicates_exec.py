"""Safe ORM Q-builder and in-memory predicate evaluation for allowlisted QA-2 fields."""

from __future__ import annotations

from datetime import date
from typing import Any

from django.db.models import Q

from assistant.expressions import FieldDataType, RelativeDateWindow
from assistant.registries import FieldSpec, get_field, is_denied_field

from .date_eval import ResolvedDateRange, build_relative_date_q, resolve_relative_date_range
from .runtime_types import RuntimeContractError


def resolve_registered_field(
    field_ref: str,
    entity_names: tuple[str, ...],
) -> FieldSpec:
    """Resolve a qualified or unqualified field reference strictly within allowlisted entities."""
    if "." in field_ref:
        ent, fname = field_ref.split(".", 1)
        if is_denied_field(ent, fname):
            raise RuntimeContractError(f"Access to denied field '{ent}.{fname}' is forbidden.")
        spec = get_field(ent, fname)
        if spec is None:
            raise RuntimeContractError(f"Unregistered field '{field_ref}'.")
        if entity_names and ent not in entity_names:
            raise RuntimeContractError(f"Field '{field_ref}' is outside current entity context {list(entity_names)}.")
        return spec

    matches = [get_field(ent, field_ref) for ent in entity_names]
    valid = [m for m in matches if m is not None]
    if len(valid) == 1:
        if is_denied_field(valid[0].entity, valid[0].logical_name):
            raise RuntimeContractError(f"Access to denied field '{valid[0].entity}.{valid[0].logical_name}' is forbidden.")
        return valid[0]
    if len(valid) > 1:
        raise RuntimeContractError(
            f"Ambiguous unqualified field '{field_ref}' matches {[m.entity for m in valid]}; qualify it."
        )
    raise RuntimeContractError(f"Unregistered field '{field_ref}' for context {list(entity_names)}.")


def build_filter_q(
    spec: FieldSpec,
    predicate_op: str,
    value: Any,
    *,
    relative_window: RelativeDateWindow | None = None,
    today: date | None = None,
) -> tuple[Q, ResolvedDateRange | None, str]:
    """Build a safe Django Q object for a registered FieldSpec."""
    mf = spec.model_field

    if relative_window is not None:
        if today is None:
            raise RuntimeContractError("Reference date is required to resolve RelativeDateWindow.")
        date_range = resolve_relative_date_range(
            relative_window,
            field_type=spec.data_type,
            today=today,
            granularity=spec.granularity,
        )
        return (
            build_relative_date_q(mf, predicate_op, date_range),
            date_range,
            f"{spec.entity}.{spec.logical_name} {predicate_op} {date_range.description}",
        )

    if predicate_op == "is_null":
        return Q(**{f"{mf}__isnull": True}), None, f"{spec.logical_name} IS NULL"
    if predicate_op == "is_not_null":
        return Q(**{f"{mf}__isnull": False}), None, f"{spec.logical_name} IS NOT NULL"

    if predicate_op == "is_blank":
        if spec.data_type == FieldDataType.STRING_LIST:
            return Q(**{mf: []}), None, f"{spec.logical_name} IS BLANK ([] )"
        return (
            Q(**{f"{mf}__isnull": True}) | Q(**{f"{mf}__exact": ""}) | Q(**{f"{mf}__regex": r"^\s+$"}),
            None,
            f"{spec.logical_name} IS BLANK",
        )
    if predicate_op == "is_not_blank":
        if spec.data_type == FieldDataType.STRING_LIST:
            return ~Q(**{mf: []}), None, f"{spec.logical_name} IS NOT BLANK"
        return (
            Q(**{f"{mf}__isnull": False}) & ~Q(**{f"{mf}__exact": ""}) & ~Q(**{f"{mf}__regex": r"^\s+$"}),
            None,
            f"{spec.logical_name} IS NOT BLANK",
        )

    if predicate_op == "eq":
        return Q(**{mf: value}), None, f"{spec.logical_name} = {value!r}"
    if predicate_op == "neq":
        return ~Q(**{mf: value}), None, f"{spec.logical_name} != {value!r}"
    if predicate_op == "gt":
        return Q(**{f"{mf}__gt": value}), None, f"{spec.logical_name} > {value!r}"
    if predicate_op == "gte":
        return Q(**{f"{mf}__gte": value}), None, f"{spec.logical_name} >= {value!r}"
    if predicate_op == "lt":
        return Q(**{f"{mf}__lt": value}), None, f"{spec.logical_name} < {value!r}"
    if predicate_op == "lte":
        return Q(**{f"{mf}__lte": value}), None, f"{spec.logical_name} <= {value!r}"
    if predicate_op == "in":
        return Q(**{f"{mf}__in": list(value)}), None, f"{spec.logical_name} IN {list(value)!r}"
    if predicate_op == "not_in":
        return ~Q(**{f"{mf}__in": list(value)}), None, f"{spec.logical_name} NOT IN {list(value)!r}"
    if predicate_op == "between":
        lo, hi = value
        return Q(**{f"{mf}__gte": lo, f"{mf}__lte": hi}), None, f"{spec.logical_name} BETWEEN {lo!r} AND {hi!r}"
    if predicate_op == "contains":
        if spec.data_type == FieldDataType.STRING_LIST:
            # Case-insensitive JSON list element search without unvalidated raw SQL.
            return Q(**{f"{mf}__icontains": str(value)}), None, f"{spec.logical_name} CONTAINS {value!r}"
        return Q(**{f"{mf}__icontains": str(value)}), None, f"{spec.logical_name} CONTAINS {value!r}"
    if predicate_op == "starts_with":
        return Q(**{f"{mf}__istartswith": str(value)}), None, f"{spec.logical_name} STARTS WITH {value!r}"

    raise RuntimeContractError(f"Unsupported predicate_op '{predicate_op}'.")


def _is_blank_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str):
        return not val.strip()
    if isinstance(val, (list, tuple)):
        return len(val) == 0
    return False


def eval_predicate_in_memory(row_val: Any, predicate_op: str, operand: Any) -> bool:
    """Safely evaluate a typed predicate in memory (used by HAVING)."""
    if predicate_op == "is_null":
        return row_val is None
    if predicate_op == "is_not_null":
        return row_val is not None
    if predicate_op == "is_blank":
        return _is_blank_value(row_val)
    if predicate_op == "is_not_blank":
        return not _is_blank_value(row_val)
    if row_val is None:
        return False
    if predicate_op == "eq":
        return row_val == operand
    if predicate_op == "neq":
        return row_val != operand
    if predicate_op == "gt":
        return row_val > operand
    if predicate_op == "gte":
        return row_val >= operand
    if predicate_op == "lt":
        return row_val < operand
    if predicate_op == "lte":
        return row_val <= operand
    if predicate_op == "in":
        return row_val in operand
    if predicate_op == "not_in":
        return row_val not in operand
    if predicate_op == "between":
        lo, hi = operand
        return lo <= row_val <= hi
    if predicate_op == "contains":
        return str(operand).lower() in str(row_val).lower()
    if predicate_op == "starts_with":
        return str(row_val).lower().startswith(str(operand).lower())
    raise RuntimeContractError(f"Unsupported in-memory predicate_op '{predicate_op}'.")
