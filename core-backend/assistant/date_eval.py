"""Timezone-aware RelativeDateWindow resolution (Asia/Kolkata via timezone.localdate()).

Never uses `date.today()`. Pure stdlib calendar arithmetic (handles Feb 29 clamping).
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

from django.db.models import Q

from assistant.expressions import FieldDataType, RelativeDateUnit, RelativeDateWindow

from .runtime_types import RuntimeContractError


@dataclass(frozen=True)
class ResolvedDateRange:
    """Inclusive [start, end] range resolved from a RelativeDateWindow."""

    start: date | int
    end: date | int
    description: str


def _subtract_months(d: date, months: int) -> date:
    total_months = (d.year * 12 + (d.month - 1)) - months
    year, month_idx = divmod(total_months, 12)
    month = month_idx + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, last_day))


def _subtract_years(d: date, years: int) -> date:
    year = d.year - years
    last_day = calendar.monthrange(year, d.month)[1]
    return date(year, d.month, min(d.day, last_day))


def resolve_relative_date_range(
    window: RelativeDateWindow,
    *,
    field_type: FieldDataType,
    today: date,
    granularity: str | None = None,
) -> ResolvedDateRange:
    """Resolve a declarative RelativeDateWindow into an inclusive [start, end] bound."""
    is_year_int = field_type == FieldDataType.INTEGER and granularity == "year"
    is_date = field_type == FieldDataType.DATE
    if not (is_date or is_year_int):
        raise RuntimeContractError(
            f"RelativeDateWindow is only supported on DATE or year-granularity INTEGER fields, got {field_type.value}."
        )

    if window.direction == "current_calendar_year":
        if window.unit != RelativeDateUnit.YEARS:
            raise RuntimeContractError(
                f"direction='current_calendar_year' requires unit='years', got '{window.unit.value}'."
            )
        if window.amount != 1:
            raise RuntimeContractError(
                f"direction='current_calendar_year' requires amount == 1, got {window.amount}."
            )
        if is_year_int:
            return ResolvedDateRange(
                start=today.year,
                end=today.year,
                description=f"current_calendar_year [{today.year}..{today.year}]",
            )
        return ResolvedDateRange(
            start=date(today.year, 1, 1),
            end=date(today.year, 12, 31),
            description=f"current_calendar_year [{today.year}-01-01..{today.year}-12-31]",
        )

    if window.direction != "past":
        raise RuntimeContractError(f"Unsupported RelativeDateWindow direction: {window.direction!r}")

    if is_year_int:
        if window.unit != RelativeDateUnit.YEARS:
            raise RuntimeContractError(
                f"Year-granularity INTEGER field supports only unit='years', got '{window.unit.value}'."
            )
        start_y = today.year - (window.amount - 1)
        end_y = today.year
        return ResolvedDateRange(
            start=start_y,
            end=end_y,
            description=f"past {window.amount} year(s) [{start_y}..{end_y}]",
        )

    if window.unit == RelativeDateUnit.DAYS:
        start_d = today - timedelta(days=window.amount)
    elif window.unit == RelativeDateUnit.MONTHS:
        start_d = _subtract_months(today, window.amount)
    elif window.unit == RelativeDateUnit.YEARS:
        start_d = _subtract_years(today, window.amount)
    else:
        raise RuntimeContractError(f"Unsupported RelativeDateUnit: {window.unit!r}")

    return ResolvedDateRange(
        start=start_d,
        end=today,
        description=f"past {window.amount} {window.unit.value} [{start_d.isoformat()}..{today.isoformat()}]",
    )


def build_relative_date_q(
    model_field: str,
    predicate_op: str,
    date_range: ResolvedDateRange,
) -> Q:
    """Map resolved inclusive [start, end] range to a Django Q object.

    Operator mapping:
      - eq:  field >= start AND field <= end
      - neq: field < start OR field > end
      - gte: field >= start AND field <= end
      - gt:  field > end
      - lte: field <= start
      - lt:  field < start
    """
    start = date_range.start
    end = date_range.end
    if predicate_op in {"eq", "gte"}:
        return Q(**{f"{model_field}__gte": start, f"{model_field}__lte": end})
    if predicate_op == "neq":
        return Q(**{f"{model_field}__lt": start}) | Q(**{f"{model_field}__gt": end})
    if predicate_op == "gt":
        return Q(**{f"{model_field}__gt": end})
    if predicate_op == "lte":
        return Q(**{f"{model_field}__lte": start})
    if predicate_op == "lt":
        return Q(**{f"{model_field}__lt": start})
    raise RuntimeContractError(
        f"Predicate operator '{predicate_op}' is not supported with RelativeDateWindow."
    )
