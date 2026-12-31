"""Read-only Publication Analytics v1 aggregation, drill-down, and CSV export logic."""

from __future__ import annotations

import csv
import io
import uuid
from typing import Any

from django.db.models import Count, Prefetch, Q
from rest_framework.exceptions import ValidationError

from departments.models import Department
from faculty.models import FacultyProfile

from .models import ApprovalStatus, Publication, PublicationAuthor, VenueType
from .services import _parse_int_query_param, normalize_doi, normalize_title

UNSPECIFIED_VENUE_KEY = "UNSPECIFIED"
UNSPECIFIED_VENUE_LABEL = "Unspecified"
MISSING_YEAR_LABEL = "Unspecified"

_NON_BLANK_TEXT_EXCLUDE = r"^\s*$"
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_EXPORT_TABLES = ("year", "department", "faculty", "publications")


def _venue_choices() -> list[dict[str, str]]:
    return [{"value": value, "label": label} for value, label in VenueType.choices]


def _venue_keys(*, include_unspecified: bool) -> list[str]:
    keys = [value for value, _ in VenueType.choices]
    if include_unspecified:
        keys.append(UNSPECIFIED_VENUE_KEY)
    return keys


def _zero_breakdown(keys: list[str]) -> dict[str, int]:
    return {key: 0 for key in keys}


def _venue_bucket(raw_venue_type: str | None) -> str:
    cleaned = (raw_venue_type or "").strip()
    if cleaned in VenueType.values:
        return cleaned
    return UNSPECIFIED_VENUE_KEY


def _non_blank_q(field_name: str) -> Q:
    return Q(**{f"{field_name}__isnull": False}) & ~Q(**{f"{field_name}__regex": _NON_BLANK_TEXT_EXCLUDE})


def _qualifying_author_q(prefix: str = "") -> Q:
    """Single source of truth matching PublicPublicationSerializer & get_public_publications_queryset."""
    return Q(
        **{
            f"{prefix}approval_status": ApprovalStatus.APPROVED,
            f"{prefix}is_removed": False,
            f"{prefix}faculty__isnull": False,
            f"{prefix}faculty__is_active": True,
            f"{prefix}faculty__user__is_active": True,
            f"{prefix}faculty__department__is_active": True,
        }
    )


def _active_public_faculty_qs():
    return FacultyProfile.objects.filter(
        is_active=True,
        user__is_active=True,
        department__is_active=True,
    ).select_related("department")


def parse_analytics_filters(params) -> dict[str, Any]:
    """Validate and normalize shared Publication Analytics query parameters."""
    year_from = _parse_int_query_param(params.get("year_from"), "year_from")
    year_to = _parse_int_query_param(params.get("year_to"), "year_to")
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ValidationError({"year_from": "'year_from' cannot be greater than 'year_to'."})

    department_obj: Department | None = None
    raw_dept = (params.get("department") or "").strip()
    if raw_dept:
        try:
            dept_uuid = uuid.UUID(raw_dept)
        except ValueError as exc:
            raise ValidationError({"department": "department must be a valid UUID."}) from exc
        department_obj = Department.objects.filter(pk=dept_uuid).first()
        if department_obj is None:
            raise ValidationError({"department": "Department not found."})

    faculty_obj: FacultyProfile | None = None
    raw_faculty = (params.get("faculty") or "").strip()
    if raw_faculty:
        try:
            fac_uuid = uuid.UUID(raw_faculty)
        except ValueError as exc:
            raise ValidationError({"faculty": "faculty must be a valid UUID."}) from exc
        faculty_obj = FacultyProfile.objects.filter(pk=fac_uuid).first()
        if faculty_obj is None:
            raise ValidationError({"faculty": "Faculty member not found."})

    venue_type = (params.get("venue_type") or "").strip()
    if venue_type:
        allowed_with_unspecified = set(VenueType.values) | {UNSPECIFIED_VENUE_KEY}
        if venue_type not in allowed_with_unspecified:
            raise ValidationError(
                {
                    "venue_type": (
                        f"Invalid venue_type. Allowed values: {', '.join(VenueType.values)}."
                    )
                }
            )

    return {
        "year_from": year_from,
        "year_to": year_to,
        "department_id": department_obj.id if department_obj else None,
        "faculty_id": faculty_obj.id if faculty_obj else None,
        "venue_type": venue_type or None,
    }


def _apply_pub_field_filters(qs, filters: dict[str, Any], *, prefix: str = ""):
    if filters["year_from"] is not None:
        qs = qs.filter(**{f"{prefix}publication_year__gte": filters["year_from"]})
    if filters["year_to"] is not None:
        qs = qs.filter(**{f"{prefix}publication_year__lte": filters["year_to"]})

    venue_type = filters["venue_type"]
    if venue_type == UNSPECIFIED_VENUE_KEY:
        qs = qs.filter(
            Q(**{f"{prefix}venue_type__isnull": True}) | Q(**{f"{prefix}venue_type": ""})
        )
    elif venue_type:
        qs = qs.filter(**{f"{prefix}venue_type": venue_type})
    return qs


def _get_filtered_qualifying_authors_qs(filters: dict[str, Any]):
    """Return approved, non-removed active-faculty associations matching all active filters.

    Applying department and faculty on the same PublicationAuthor row enforces normal
    AND filtering (e.g. CE + an IT-only faculty returns zero results).
    """
    qs = PublicationAuthor.objects.filter(_qualifying_author_q())
    if filters["department_id"] is not None:
        qs = qs.filter(faculty__department_id=filters["department_id"])
    if filters["faculty_id"] is not None:
        qs = qs.filter(faculty_id=filters["faculty_id"])
    return _apply_pub_field_filters(qs, filters, prefix="publication__")


def _get_filtered_publications_qs(filters: dict[str, Any]):
    """Return distinct publicly visible Publication records matching all active filters."""
    author_q = _qualifying_author_q(prefix="authors__")
    if filters["department_id"] is not None:
        author_q &= Q(authors__faculty__department_id=filters["department_id"])
    if filters["faculty_id"] is not None:
        author_q &= Q(authors__faculty_id=filters["faculty_id"])
    qs = Publication.objects.filter(author_q)
    qs = _apply_pub_field_filters(qs, filters)
    return qs.distinct()


def _pct(available: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round((available / total) * 100.0, 2)


def _completeness_item(field: str, label: str, description: str, available: int, total: int) -> dict[str, Any]:
    missing = max(0, total - available)
    return {
        "field": field,
        "label": label,
        "description": description,
        "available": available,
        "missing": missing,
        "total": total,
        "percentage": _pct(available, total),
    }


def _compute_analytics_core(filters: dict[str, Any]) -> dict[str, Any]:
    """Run bounded ORM aggregations for KPIs, charts, summary tables, and completeness."""
    pub_qs = _get_filtered_publications_qs(filters)
    link_qs = _get_filtered_qualifying_authors_qs(filters)

    # Query 1: Overall unique publication KPIs & publication metadata completeness
    pub_stats = pub_qs.aggregate(
        total_publications=Count("id", distinct=True),
        doi_available=Count("id", filter=_non_blank_q("doi"), distinct=True),
        year_available=Count(
            "id",
            filter=Q(publication_year__isnull=False) & Q(publication_year__gt=0),
            distinct=True,
        ),
        date_available=Count("id", filter=Q(publication_date__isnull=False), distinct=True),
        abstract_available=Count("id", filter=_non_blank_q("abstract"), distinct=True),
        venue_name_available=Count("id", filter=_non_blank_q("venue_name"), distinct=True),
        unspecified_venue_count=Count(
            "id",
            filter=Q(venue_type__isnull=True) | Q(venue_type=""),
            distinct=True,
        ),
    )
    total_publications = pub_stats["total_publications"] or 0
    doi_available = pub_stats["doi_available"] or 0
    year_available = pub_stats["year_available"] or 0
    missing_year_count = max(0, total_publications - year_available)
    include_unspecified = (pub_stats["unspecified_venue_count"] or 0) > 0
    venue_keys = _venue_keys(include_unspecified=include_unspecified)
    venue_labels = {value: label for value, label in VenueType.choices}
    if include_unspecified:
        venue_labels[UNSPECIFIED_VENUE_KEY] = UNSPECIFIED_VENUE_LABEL

    # Query 2: Active publishing faculty count (distinct qualifying faculty in filtered links)
    active_faculty = link_qs.aggregate(count=Count("faculty_id", distinct=True))["count"] or 0
    papers_per_active_faculty = (
        round(total_publications / active_faculty, 2) if active_faculty > 0 else 0.0
    )

    # Query 3: Year x venue_type counts (distinct publications)
    year_raw = (
        pub_qs.values("publication_year", "venue_type")
        .annotate(count=Count("id", distinct=True))
        .order_by("publication_year", "venue_type")
    )
    year_buckets: dict[int | None, dict[str, Any]] = {}
    venue_totals = _zero_breakdown(venue_keys)
    for row in year_raw:
        raw_year = row["publication_year"]
        year_key: int | None = raw_year if (raw_year is not None and raw_year > 0) else None
        v_key = _venue_bucket(row["venue_type"])
        count = row["count"]
        entry = year_buckets.get(year_key)
        if entry is None:
            entry = {
                "year": year_key,
                "label": str(year_key) if year_key is not None else MISSING_YEAR_LABEL,
                "total": 0,
                "venue_breakdown": _zero_breakdown(venue_keys),
            }
            year_buckets[year_key] = entry
        entry["total"] += count
        entry["venue_breakdown"][v_key] = entry["venue_breakdown"].get(v_key, 0) + count
        venue_totals[v_key] = venue_totals.get(v_key, 0) + count

    # Chart sorted chronologically (missing year last); table sorted newest first (missing year last).
    year_series = sorted(
        year_buckets.values(),
        key=lambda item: (item["year"] is None, item["year"] or 0),
    )
    year_table = sorted(
        year_buckets.values(),
        key=lambda item: (item["year"] is None, -(item["year"] or 0)),
    )

    publication_type_chart = [
        {
            "venue_type": key,
            "label": venue_labels[key],
            "count": venue_totals.get(key, 0),
            "percentage": _pct(venue_totals.get(key, 0), total_publications),
        }
        for key in venue_keys
    ]

    # Query 4: Department x venue_type counts (distinct publications per department)
    dept_raw = (
        link_qs.values(
            "faculty__department_id",
            "faculty__department__code",
            "faculty__department__name",
            "publication__venue_type",
        )
        .annotate(count=Count("publication_id", distinct=True))
        .order_by("faculty__department__code", "faculty__department_id", "publication__venue_type")
    )
    dept_buckets: dict[str, dict[str, Any]] = {}
    for row in dept_raw:
        dept_id = str(row["faculty__department_id"])
        v_key = _venue_bucket(row["publication__venue_type"])
        count = row["count"]
        entry = dept_buckets.get(dept_id)
        if entry is None:
            entry = {
                "department_id": dept_id,
                "department_code": row["faculty__department__code"],
                "department_name": row["faculty__department__name"],
                "total": 0,
                "venue_breakdown": _zero_breakdown(venue_keys),
            }
            dept_buckets[dept_id] = entry
        entry["total"] += count
        entry["venue_breakdown"][v_key] = entry["venue_breakdown"].get(v_key, 0) + count

    department_table = sorted(
        dept_buckets.values(),
        key=lambda item: (-item["total"], item["department_code"], item["department_name"], item["department_id"]),
    )

    # Query 5: Faculty x venue_type counts (distinct publications per faculty credit)
    fac_raw = (
        link_qs.values(
            "faculty_id",
            "faculty__full_name",
            "faculty__department_id",
            "faculty__department__code",
            "faculty__department__name",
            "publication__venue_type",
        )
        .annotate(count=Count("publication_id", distinct=True))
        .order_by("faculty__full_name", "faculty_id", "publication__venue_type")
    )
    fac_buckets: dict[str, dict[str, Any]] = {}
    for row in fac_raw:
        fac_id = str(row["faculty_id"])
        v_key = _venue_bucket(row["publication__venue_type"])
        count = row["count"]
        entry = fac_buckets.get(fac_id)
        if entry is None:
            entry = {
                "faculty_id": fac_id,
                "full_name": row["faculty__full_name"],
                "department_id": str(row["faculty__department_id"]),
                "department_code": row["faculty__department__code"],
                "department_name": row["faculty__department__name"],
                "total": 0,
                "venue_breakdown": _zero_breakdown(venue_keys),
            }
            fac_buckets[fac_id] = entry
        entry["total"] += count
        entry["venue_breakdown"][v_key] = entry["venue_breakdown"].get(v_key, 0) + count

    faculty_table = sorted(
        fac_buckets.values(),
        key=lambda item: (-item["total"], item["full_name"].lower(), item["department_code"], item["faculty_id"]),
    )
    top_faculty_chart = faculty_table[:10]

    return {
        "venue_keys": venue_keys,
        "venue_labels": venue_labels,
        "include_unspecified_venue": include_unspecified,
        "pub_stats": pub_stats,
        "kpis": {
            "total_publications": total_publications,
            "active_publishing_faculty": active_faculty,
            "papers_per_active_faculty": papers_per_active_faculty,
            "doi_count": doi_available,
            "doi_percentage": _pct(doi_available, total_publications),
        },
        "missing_year_count": missing_year_count,
        "charts": {
            "year_series": year_series,
            "publication_types": publication_type_chart,
            "top_faculty": top_faculty_chart,
        },
        "tables": {
            "year": year_table,
            "department": department_table,
            "faculty": faculty_table,
        },
    }


def get_analytics_summary(params) -> dict[str, Any]:
    """Return KPIs, chart datasets, summary tables, completeness, and filter options."""
    filters = parse_analytics_filters(params)
    core = _compute_analytics_core(filters)
    pub_stats = core["pub_stats"]
    total_publications = core["kpis"]["total_publications"]

    # Query 6: Active, publicly visible faculty research-interests completeness
    scoped_faculty_qs = _active_public_faculty_qs()
    if filters["department_id"] is not None:
        scoped_faculty_qs = scoped_faculty_qs.filter(department_id=filters["department_id"])
    if filters["faculty_id"] is not None:
        scoped_faculty_qs = scoped_faculty_qs.filter(pk=filters["faculty_id"])

    fac_interest_stats = scoped_faculty_qs.aggregate(
        total=Count("id"),
        with_interests=Count("id", filter=_non_blank_q("research_interests")),
    )
    total_active_faculty = fac_interest_stats["total"] or 0
    interests_available = fac_interest_stats["with_interests"] or 0

    metadata_completeness = [
        _completeness_item(
            "doi",
            "DOI",
            "Distinct filtered publications with a non-empty DOI.",
            pub_stats["doi_available"] or 0,
            total_publications,
        ),
        _completeness_item(
            "publication_year",
            "Publication Year",
            "Distinct filtered publications with a valid positive publication year.",
            pub_stats["year_available"] or 0,
            total_publications,
        ),
        _completeness_item(
            "publication_date",
            "Publication Date",
            "Distinct filtered publications with a full publication date recorded.",
            pub_stats["date_available"] or 0,
            total_publications,
        ),
        _completeness_item(
            "abstract",
            "Abstract",
            "Distinct filtered publications with a non-empty abstract.",
            pub_stats["abstract_available"] or 0,
            total_publications,
        ),
        _completeness_item(
            "venue_name",
            "Venue Name",
            "Distinct filtered publications with a non-empty venue name.",
            pub_stats["venue_name_available"] or 0,
            total_publications,
        ),
        _completeness_item(
            "faculty_research_interests",
            "Faculty Research Interests",
            "Active, publicly visible faculty profiles (scoped by department/faculty filter) with non-empty research interests.",
            interests_available,
            total_active_faculty,
        ),
    ]

    # Query 7: Filter options — active departments
    departments = [
        {"id": str(d.id), "code": d.code, "name": d.name}
        for d in Department.objects.filter(is_active=True).order_by("code", "id")
    ]
    # Query 8: Filter options — active, publicly visible faculty (no private fields)
    faculty_options = [
        {
            "id": str(f.id),
            "full_name": f.full_name,
            "department_id": str(f.department_id),
            "department_code": f.department.code,
        }
        for f in _active_public_faculty_qs().order_by("full_name", "id")
    ]

    venue_type_columns = [
        {"value": key, "label": core["venue_labels"][key]}
        for key in core["venue_keys"]
    ]

    return {
        "applied_filters": {
            "year_from": filters["year_from"],
            "year_to": filters["year_to"],
            "department": str(filters["department_id"]) if filters["department_id"] else None,
            "faculty": str(filters["faculty_id"]) if filters["faculty_id"] else None,
            "venue_type": filters["venue_type"],
        },
        "kpis": core["kpis"],
        "missing_year_count": core["missing_year_count"],
        "venue_types": venue_type_columns,
        "include_unspecified_venue": core["include_unspecified_venue"],
        "charts": core["charts"],
        "tables": core["tables"],
        "metadata_completeness": metadata_completeness,
        "filter_options": {
            "departments": departments,
            "faculty": faculty_options,
            "venue_types": _venue_choices(),
        },
    }


def get_analytics_drilldown_queryset(params):
    """Return filtered, searchable, deterministically ordered public publications for drill-down."""
    filters = parse_analytics_filters(params)
    qs = _get_filtered_publications_qs(filters)

    q = (params.get("q") or "").strip()
    if q:
        q_filter = (
            Q(title__icontains=q)
            | Q(doi__icontains=q)
            | Q(venue_name__icontains=q)
            | Q(authors__author_name__icontains=q)
        )
        norm_q_title = normalize_title(q)
        if norm_q_title:
            q_filter |= Q(normalized_title__icontains=norm_q_title)
        norm_q_doi = normalize_doi(q)
        if norm_q_doi:
            q_filter |= Q(normalized_doi__icontains=norm_q_doi)
        qs = qs.filter(q_filter).distinct()

    return qs.prefetch_related(
        Prefetch(
            "authors",
            queryset=PublicationAuthor.objects.only(
                "id", "publication_id", "author_name", "author_position"
            ).order_by("author_position"),
        )
    ).order_by("-publication_year", "title", "id")


def csv_safe_cell(value: Any) -> Any:
    """Neutralize CSV formula injection (including leading whitespace) while preserving numbers."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    stripped = text.lstrip()
    if text and (text[0] in _CSV_FORMULA_PREFIXES or (stripped and stripped[0] in _CSV_FORMULA_PREFIXES)):
        return "'" + text
    return text


def _build_csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, quoting=csv.QUOTE_MINIMAL)
    writer.writerow([csv_safe_cell(h) for h in headers])
    for row in rows:
        writer.writerow([csv_safe_cell(cell) for cell in row])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def export_analytics_csv(params) -> tuple[str, bytes]:
    """Export the full filtered analytics table or drill-down list as UTF-8 BOM CSV."""
    table = (params.get("table") or "").strip().lower()
    if table not in _EXPORT_TABLES:
        raise ValidationError(
            {"table": f"Invalid export table. Allowed values: {', '.join(_EXPORT_TABLES)}."}
        )

    if table == "publications":
        qs = get_analytics_drilldown_queryset(params)
        venue_labels = {value: label for value, label in VenueType.choices}
        headers = [
            "Title",
            "Publication Year",
            "Venue Name",
            "Venue Type",
            "DOI",
            "Authors",
        ]
        rows: list[list[Any]] = []
        for pub in qs.iterator(chunk_size=500):
            year_val = pub.publication_year if (pub.publication_year and pub.publication_year > 0) else MISSING_YEAR_LABEL
            venue_label = venue_labels.get(pub.venue_type, UNSPECIFIED_VENUE_LABEL) if pub.venue_type else UNSPECIFIED_VENUE_LABEL
            author_names = "; ".join(a.author_name for a in pub.authors.all() if a.author_name)
            rows.append([
                pub.title,
                year_val,
                pub.venue_name or "",
                venue_label,
                pub.doi or "",
                author_names,
            ])
        return "researchlens-analytics-publications.csv", _build_csv_bytes(headers, rows)

    filters = parse_analytics_filters(params)
    core = _compute_analytics_core(filters)
    venue_keys = core["venue_keys"]
    venue_headers = [core["venue_labels"][key] for key in venue_keys]

    if table == "year":
        headers = ["Publication Year", "Total Unique Publications", *venue_headers]
        rows = [
            [
                row["label"],
                row["total"],
                *[row["venue_breakdown"].get(k, 0) for k in venue_keys],
            ]
            for row in core["tables"]["year"]
        ]
        return "researchlens-analytics-year.csv", _build_csv_bytes(headers, rows)

    if table == "department":
        headers = ["Department Code", "Department Name", "Unique Publications", *venue_headers]
        rows = [
            [
                row["department_code"],
                row["department_name"],
                row["total"],
                *[row["venue_breakdown"].get(k, 0) for k in venue_keys],
            ]
            for row in core["tables"]["department"]
        ]
        return "researchlens-analytics-department.csv", _build_csv_bytes(headers, rows)

    # table == "faculty"
    headers = ["Faculty Name", "Department Code", "Department Name", "Publications", *venue_headers]
    rows = [
        [
            row["full_name"],
            row["department_code"],
            row["department_name"],
            row["total"],
            *[row["venue_breakdown"].get(k, 0) for k in venue_keys],
        ]
        for row in core["tables"]["faculty"]
    ]
    return "researchlens-analytics-faculty.csv", _build_csv_bytes(headers, rows)
