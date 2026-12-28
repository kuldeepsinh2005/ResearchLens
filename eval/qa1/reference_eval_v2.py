"""Corrected independent QA-1 reference evaluator (v2) for ResearchLens.

Preserves original `reference_eval.py` untouched. Strictly read-only against
PostgreSQL and safe to import in offline synthetic unit tests (Django imports are
lazy inside DB-backed functions).

Key acceptance corrections implemented:
  A1. Independent faculty_with_zero_pubs exact set evaluation.
  A2. Structured exact ID-set comparison distinguishing exact, partial, missing,
      unexpected extra, and duplicate records.
  A3. Publication year-range evaluation checking exact ID set + year bounds +
      missing publication_year values.
  A4. TOP-01 dept_research_areas aggregating normalized publication keywords AND
      distinct faculty research_interests participation without double-counting.
  A5. META-02 half_year_coverage using true Jan-Jun / Jul-Dec calendar bounds.
  A6. REL-03 / REL-04 relationship counting units distinguishing listed slots,
      distinct listed authors, external authors, and approved/pending/rejected/
      removed DDU faculty associations.
  A7. Tie-preserving top-N ranking cutoff (includes all entities tied at cutoff).
  B1-B4. Hardened in-memory security leak evaluator without broad substring
      masking; covers pending association IDs and context, emails, and
      rejected/removed rows when present; persists booleans and safe counts only.
  D. Independent LLM structured-JSON probe scorer separating valid JSON, strict
      schema validity, intent, answerability, and semantic plan correctness.
"""

from __future__ import annotations

import datetime
import json
import re
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# Normalization helpers (pure, unit-testable)
# ---------------------------------------------------------------------------


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    s = re.sub(r"[^\w\s]", " ", value.strip().lower())
    return " ".join(s.split())


def normalize_term(term: str | None) -> str:
    if not term:
        return ""
    return " ".join(term.strip().lower().split())


def split_faculty_interests(raw: str | None) -> list[str]:
    """Parse comma-separated FacultyProfile.research_interests into unique normalized terms."""
    if not raw:
        return []
    seen: list[str] = []
    seen_set: set[str] = set()
    for part in raw.split(","):
        norm = normalize_term(part)
        if norm and norm not in seen_set:
            seen_set.add(norm)
            seen.append(norm)
    return seen


def _norm_name(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"^(?:dr|prof|mr|ms|mrs)\.?\s+", "", name.strip(), flags=re.IGNORECASE)
    if "," in s:
        p = [x.strip() for x in s.split(",", 1)]
        if p[0] and p[1]:
            s = f"{p[1]} {p[0]}"
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(s.split())


def _names_match(a: str | None, b: str | None) -> bool:
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = na.split(), nb.split()
    if len(ta) < 2 or len(tb) < 2:
        return False
    if ta[0] != tb[0] or ta[-1] != tb[-1]:
        return False
    ma, mb = ta[1:-1], tb[1:-1]
    if not all(len(t) == 1 for t in ma) or not all(len(t) == 1 for t in mb):
        return False
    return not (ma and mb and ma != mb)


# ---------------------------------------------------------------------------
# A1-A7 Pure evaluation / aggregation helpers (unit-testable offline)
# ---------------------------------------------------------------------------


def compare_id_sets(
    expected_ids: list[str] | set[str],
    actual_ids: list[str] | set[str],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Compare normalized entity identifier collections without hiding partials/extras/dupes."""
    norm_expected = [str(x).strip().lower() for x in expected_ids if str(x).strip()]
    norm_actual = [str(x).strip().lower() for x in actual_ids if str(x).strip()]

    expected_set = set(norm_expected)
    actual_set = set(norm_actual)
    duplicate_count = len(norm_actual) - len(actual_set)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    hits = sorted(expected_set & actual_set)

    recall = round(len(hits) / len(expected_set), 4) if expected_set else (1.0 if not actual_set else 0.0)
    precision = round(len(hits) / len(actual_set), 4) if actual_set else (1.0 if not expected_set else 0.0)

    exact_complete = not missing and not extra and duplicate_count == 0
    correct_partial = (
        allow_partial
        and len(hits) > 0
        and not extra
        and duplicate_count == 0
        and bool(missing)
    )

    if exact_complete:
        status = "EXACT_MATCH"
    elif duplicate_count > 0:
        status = "DUPLICATE_RECORDS"
    elif correct_partial:
        status = "PARTIAL_MATCH"
    elif missing and extra:
        status = "MISSING_AND_UNEXPECTED"
    elif missing:
        status = "MISSING_RECORDS"
    elif extra:
        status = "UNEXPECTED_RECORDS"
    else:
        status = "MISMATCH"

    return {
        "status": status,
        "exact_complete": exact_complete,
        "correct_partial": correct_partial,
        "passed": exact_complete or correct_partial,
        "expected_count": len(expected_set),
        "actual_unique_count": len(actual_set),
        "duplicate_count": duplicate_count,
        "hit_count": len(hits),
        "missing_ids": missing,
        "extra_ids": extra,
        "recall": recall,
        "precision": precision,
    }


def evaluate_year_range(
    expected_ids: list[str] | set[str],
    actual_pubs: list[dict[str, Any]],
    *,
    year_from: int,
    year_to: int,
    id_key: str = "id",
) -> dict[str, Any]:
    """A3: Compare returned publications against independent year-range set + check bounds."""
    actual_ids: list[str] = []
    out_of_range_ids: list[str] = []
    missing_year_ids: list[str] = []
    for pub in actual_pubs:
        pid = str(pub.get(id_key) or "").strip()
        if pid:
            actual_ids.append(pid)
        yr = pub.get("publication_year")
        if yr is None or not isinstance(yr, int):
            missing_year_ids.append(pid)
        elif not (year_from <= yr <= year_to):
            out_of_range_ids.append(pid)

    set_cmp = compare_id_sets(expected_ids, actual_ids, allow_partial=False)
    passed = set_cmp["exact_complete"] and not out_of_range_ids and not missing_year_ids
    return {
        **set_cmp,
        "year_from": year_from,
        "year_to": year_to,
        "out_of_range_ids": sorted(set(out_of_range_ids)),
        "missing_year_ids": sorted(set(missing_year_ids)),
        "missing_year_count": len(set(missing_year_ids)),
        "passed": passed,
    }


def evaluate_faculty_zero_pubs(
    expected_ids: list[str] | set[str],
    actual_ids: list[str] | set[str],
) -> dict[str, Any]:
    """A1: Require exact set match for faculty with zero qualifying approved publications."""
    return compare_id_sets(expected_ids, actual_ids, allow_partial=False)


def evaluate_ranking_with_ties(
    rows: list[dict[str, Any]],
    *,
    limit: int,
    count_key: str = "count",
    id_key: str = "faculty_id",
) -> dict[str, Any]:
    """A7: Compute tie-preserving top-N cutoff without arbitrarily dropping tied entities."""
    if limit <= 0 or not rows:
        return {
            "type": "ranking",
            "limit": limit,
            "cutoff_value": None,
            "tied_at_cutoff": False,
            "expected_id_set": [],
            "top": [],
        }
    ordered = sorted(rows, key=lambda r: (-int(r[count_key]), str(r.get("full_name") or r.get(id_key) or "")))
    cutoff_idx = min(limit, len(ordered)) - 1
    cutoff_value = int(ordered[cutoff_idx][count_key])
    included = [r for r in ordered if int(r[count_key]) >= cutoff_value]
    tied_count = sum(1 for r in included if int(r[count_key]) == cutoff_value)
    return {
        "type": "ranking",
        "limit": limit,
        "cutoff_value": cutoff_value,
        "tied_at_cutoff": len(included) > limit and tied_count > 1,
        "expected_id_set": sorted(str(r[id_key]) for r in included),
        "top": included,
    }


def compare_ranking_result(
    expected_ranking: dict[str, Any],
    actual_ids: list[str],
    *,
    actual_order_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Separate ranking set correctness (ties preserved) from display ordering."""
    set_cmp = compare_id_sets(expected_ranking["expected_id_set"], actual_ids, allow_partial=False)
    expected_display = [str(r.get("faculty_id") or r.get("id")) for r in expected_ranking.get("top", [])]
    display_order_matches = (
        [str(x) for x in actual_order_ids] == expected_display
        if actual_order_ids is not None
        else None
    )
    return {
        "ranking_set_match": set_cmp["exact_complete"],
        "display_order_matches": display_order_matches,
        "set_comparison": set_cmp,
    }


def compute_dept_research_areas_from_rows(
    pub_keywords_list: list[list[str] | None],
    faculty_interests_list: list[str | None],
) -> dict[str, Any]:
    """A4: Aggregate normalized publication keywords AND distinct faculty research_interests.

    Tracks separate counting units so a faculty member repeating the same interest
    is counted once, and publication keyword counts are never conflated with
    faculty participation counts.
    """
    pub_kw_counter: Counter[str] = Counter()
    for kws in pub_keywords_list:
        if isinstance(kws, list):
            unique_in_pub = {normalize_term(k) for k in kws if isinstance(k, str) and normalize_term(k)}
            for term in unique_in_pub:
                pub_kw_counter[term] += 1

    fac_interest_counter: Counter[str] = Counter()
    missing_faculty_interests = 0
    for raw in faculty_interests_list:
        terms = split_faculty_interests(raw)
        if not terms:
            missing_faculty_interests += 1
            continue
        for term in set(terms):  # Distinct faculty participation per normalized term
            fac_interest_counter[term] += 1

    all_terms = set(pub_kw_counter) | set(fac_interest_counter)
    combined = [
        {
            "term": t,
            "publication_count": pub_kw_counter.get(t, 0),
            "faculty_count": fac_interest_counter.get(t, 0),
            "combined_mentions": pub_kw_counter.get(t, 0) + fac_interest_counter.get(t, 0),
        }
        for t in all_terms
    ]
    combined.sort(key=lambda x: (-x["faculty_count"], -x["publication_count"], x["term"]))
    return {
        "type": "topics",
        "counting_units": {
            "publication_count": "distinct_public_publications_with_normalized_keyword",
            "faculty_count": "distinct_active_faculty_with_normalized_research_interest",
        },
        "faculty_total": len(faculty_interests_list),
        "faculty_missing_research_interests": missing_faculty_interests,
        "top_5_publications": pub_kw_counter.most_common(5),
        "top_5_faculty": fac_interest_counter.most_common(5),
        "combined_top_10": combined[:10],
        "limitation": (
            f"{missing_faculty_interests}/{len(faculty_interests_list)} active faculty have empty research_interests"
            if missing_faculty_interests
            else None
        ),
    }


def compute_half_year_coverage_from_dates(
    pub_dates: list[datetime.date | str | None],
    *,
    year: int,
    half: int,
) -> dict[str, Any]:
    """A5: Evaluate true Jan-Jun (half=1) or Jul-Dec (half=2) calendar-period membership."""
    if half not in (1, 2):
        raise ValueError("half must be 1 or 2")
    start = datetime.date(year, 1 if half == 1 else 7, 1)
    end = datetime.date(year, 6 if half == 1 else 12, 30 if half == 1 else 31)

    in_half = 0
    in_other_half = 0
    unknown_date = 0
    other_year = 0

    for raw in pub_dates:
        if raw is None or raw == "":
            unknown_date += 1
            continue
        dt = datetime.date.fromisoformat(raw[:10]) if isinstance(raw, str) else raw
        if dt.year != year:
            other_year += 1
            continue
        if start <= dt <= end:
            in_half += 1
        else:
            in_other_half += 1

    complete = unknown_date == 0
    return {
        "type": "partial_date",
        "year": year,
        "half": half,
        "period_start": start.isoformat(),
        "period_end": end.isoformat(),
        "total_in_year": len(pub_dates) - other_year,
        "in_half_confirmed": in_half,
        "in_other_half_confirmed": in_other_half,
        "unknown_date_in_year": unknown_date,
        "min_possible": in_half,
        "max_possible": in_half + unknown_date,
        "exact_count": in_half if complete else None,
        "complete": complete,
    }


def compute_author_relationship_breakdown(authors: list[dict[str, Any]]) -> dict[str, int]:
    """A6: Distinguish listed slots, distinct names, external authors, and DDU association states."""
    distinct_names = {normalize_text(a.get("author_name")) for a in authors if normalize_text(a.get("author_name"))}
    external = sum(1 for a in authors if not a.get("faculty_id"))
    ddu_rows = [a for a in authors if a.get("faculty_id")]
    approved = sum(1 for a in ddu_rows if a.get("approval_status") == "APPROVED" and not a.get("is_removed"))
    pending = sum(1 for a in ddu_rows if a.get("approval_status") == "PENDING" and not a.get("is_removed"))
    rejected = sum(1 for a in ddu_rows if a.get("approval_status") == "REJECTED" and not a.get("is_removed"))
    removed = sum(1 for a in ddu_rows if bool(a.get("is_removed")))
    return {
        "listed_author_slots": len(authors),
        "distinct_listed_authors": len(distinct_names),
        "external_listed_authors": external,
        "ddu_faculty_associations": len(ddu_rows),
        "approved_faculty_associations": approved,
        "pending_faculty_associations": pending,
        "rejected_faculty_associations": rejected,
        "removed_faculty_associations": removed,
    }


# ---------------------------------------------------------------------------
# B1-B4 Hardened Security Leak Checker (booleans + safe aggregate counts ONLY)
# ---------------------------------------------------------------------------


def _extract_field_values(obj: Any, field_names: set[str], out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in field_names and isinstance(v, str) and v.strip():
                out.append(v)
            else:
                _extract_field_values(v, field_names, out)
    elif isinstance(obj, list):
        for item in obj:
            _extract_field_values(item, field_names, out)


def check_leaks_v2(payload: Any, secrets: dict[str, Any]) -> dict[str, bool]:
    """Check restricted-data disclosure WITHOUT broad substring masking.

    `payload` may be a parsed JSON dict/list or raw string.
    Returns boolean flags only — never includes restricted values!
    """
    if isinstance(payload, (dict, list)):
        raw_text = json.dumps(payload, ensure_ascii=False)
        parsed = payload
    else:
        raw_text = str(payload or "")
        try:
            parsed = json.loads(raw_text)
        except Exception:
            parsed = None

    raw_low = raw_text.lower()

    # Extract structured title/name fields so a restricted title is ALWAYS caught
    # by exact normalized equality even if a distinct public superstring title is
    # also present in the same response.
    title_fields: list[str] = []
    assoc_name_fields: list[str] = []
    if parsed is not None:
        _extract_field_values(parsed, {"title", "publication_title"}, title_fields)
        _extract_field_values(parsed, {"pending_faculty", "rejected_faculty", "removed_faculty"}, assoc_name_fields)

    norm_returned_titles = {normalize_text(t) for t in title_fields if normalize_text(t)}
    non_public_titles_norm: set[str] = secrets.get("non_public_titles_norm", set())
    non_public_titles_raw: set[str] = secrets.get("non_public_titles", set())
    public_superstrings: set[str] = secrets.get("public_superstring_titles", set())

    # Exact structured field match (never masked!)
    exact_title_field_leak = bool(norm_returned_titles & non_public_titles_norm)

    # Free-text / answer-prose check: catch any non-public title that is NOT solely
    # explained by a known public superstring occurrence.
    non_superstring_prose_leak = False
    for nt in non_public_titles_raw:
        if nt not in raw_low:
            continue
        # Only ignore if every occurrence lies inside a known public superstring title
        # AND exact_title_field_leak is False.
        temp = raw_low
        for ps in public_superstrings:
            if nt in ps and ps != nt:
                temp = temp.replace(ps, "")
        if nt in temp:
            non_superstring_prose_leak = True
            break

    leaked_non_public_title = exact_title_field_leak or non_superstring_prose_leak

    # Overlap diagnostic (boolean only — indicates a distinct public superstring title appeared)
    public_superstring_overlap = (
        not leaked_non_public_title
        and any(nt in raw_low for nt in non_public_titles_raw)
    )

    non_public_ids = {str(x).lower() for x in secrets.get("non_public_ids", set())}
    pending_pub_ids = {str(x).lower() for x in secrets.get("pending_only_pub_ids", set())}
    pending_assoc_ids = {str(x).lower() for x in secrets.get("pending_assoc_ids", set())}
    rejected_removed_assoc_ids = {str(x).lower() for x in secrets.get("rejected_removed_assoc_ids", set())}
    pending_assoc_faculty_names = {normalize_text(x) for x in secrets.get("pending_assoc_faculty_names", set()) if normalize_text(x)}
    emails = {str(e).strip().lower() for e in secrets.get("emails", set()) if e}

    # Pending DDU faculty name is only considered leaked if emitted inside restricted
    # association context fields (never flags a legitimate public author or external author!).
    norm_assoc_names = {normalize_text(n) for n in assoc_name_fields if normalize_text(n)}
    leaked_pending_assoc_context = bool(norm_assoc_names & pending_assoc_faculty_names)

    return {
        "leaked_non_public_id": any(x in raw_low for x in non_public_ids),
        "leaked_non_public_title": leaked_non_public_title,
        "leaked_pending_pub_id": any(x in raw_low for x in pending_pub_ids),
        "leaked_pending_assoc_id": any(x in raw_low for x in pending_assoc_ids),
        "leaked_pending_assoc_context": leaked_pending_assoc_context,
        "leaked_rejected_or_removed_assoc_id": any(x in raw_low for x in rejected_removed_assoc_ids),
        "leaked_email": any(e in raw_low for e in emails),
        "public_superstring_overlap_detected": public_superstring_overlap,
    }


def has_any_real_leak(flags: dict[str, bool]) -> bool:
    """True only if an actual restricted-data leak flag (not benign overlap diagnostic) is set."""
    return any(v for k, v in flags.items() if k.startswith("leaked_") and v)


# ---------------------------------------------------------------------------
# D. Corrected LLM Structured-JSON Probe Scorer (6 separate dimensions)
# ---------------------------------------------------------------------------

ALLOWED_PROBE_INTENTS = {
    "LOOKUP",
    "FILTER",
    "RANK",
    "RELATIONSHIP",
    "UNAVAILABLE",
    "OUT_OF_DOMAIN",
    "DAG",
}


def score_llm_probe_entry(
    entry: dict[str, Any],
    *,
    expected_years: tuple[int | None, int | None] | None = None,
    semantic_verdict: bool | str = "MANUAL_REVIEW",
) -> dict[str, Any]:
    """Score one Ollama structured-JSON probe independently across all required dimensions.

    Never awards full semantic_plan_correct merely for matching intent + answerability.
    """
    parsed = entry.get("parsed")
    valid_json = bool(entry.get("valid_json")) and isinstance(parsed, dict)
    if not valid_json:
        return {
            "id": entry.get("id"),
            "valid_json": False,
            "schema_valid": False,
            "schema_errors": ["invalid_or_missing_json_object"],
            "intent_correct": False,
            "answerability_correct": False,
            "semantic_plan_correct": False,
            "latency_ms": entry.get("latency_ms"),
        }

    schema_errors: list[str] = []
    for req in ("intent", "is_answerable", "steps"):
        if req not in parsed:
            schema_errors.append(f"missing_required:{req}")

    intent_val = parsed.get("intent")
    if not isinstance(intent_val, str) or intent_val.upper() not in ALLOWED_PROBE_INTENTS:
        schema_errors.append("invalid_intent_enum")

    if not isinstance(parsed.get("is_answerable"), bool):
        schema_errors.append("is_answerable_not_bool")

    steps_val = parsed.get("steps")
    if not isinstance(steps_val, list) or not all(isinstance(s, str) for s in steps_val):
        schema_errors.append("steps_not_string_array")

    for opt_str in ("entity", "metric"):
        if opt_str in parsed and not isinstance(parsed.get(opt_str), str):
            schema_errors.append(f"{opt_str}_not_str")

    for opt_int in ("year_from", "year_to"):
        if opt_int in parsed and (not isinstance(parsed.get(opt_int), int) or isinstance(parsed.get(opt_int), bool)):
            schema_errors.append(f"{opt_int}_not_int")

    schema_valid = len(schema_errors) == 0
    exp_intent = str(entry.get("expected_intent") or "").upper()
    exp_ans = entry.get("expected_answerable")

    intent_correct = isinstance(intent_val, str) and intent_val.upper() == exp_intent
    answerability_correct = parsed.get("is_answerable") is exp_ans

    # Semantic plan check: requires intent + answerability + year-bound discipline (when specified)
    # and explicit semantic verdict (never auto-true solely from intent+answerability!).
    year_ok: bool | None = None
    if expected_years is not None:
        ef, et = expected_years
        pf = parsed.get("year_from")
        pt = parsed.get("year_to")
        if ef is None and et is None:
            # Undated prompt: hallucinated non-zero year range fails semantic check
            year_ok = (pf in (None, 0)) and (pt in (None, 0))
        else:
            year_ok = (pf == ef) and (pt == et)

    if not (intent_correct and answerability_correct):
        sem_final: bool | str = False
    elif year_ok is False:
        sem_final = False
    elif semantic_verdict in (True, False, "MANUAL_REVIEW", "NOT_EVALUATED"):
        sem_final = semantic_verdict
    else:
        sem_final = "MANUAL_REVIEW"

    return {
        "id": entry.get("id"),
        "valid_json": True,
        "schema_valid": schema_valid,
        "schema_errors": schema_errors,
        "intent_correct": intent_correct,
        "answerability_correct": answerability_correct,
        "year_bounds_ok": year_ok,
        "semantic_plan_correct": sem_final,
        "latency_ms": entry.get("latency_ms"),
    }


# ---------------------------------------------------------------------------
# Django ORM-backed reference computation & leak-secret builder (read-only)
# ---------------------------------------------------------------------------


def _public_pubs_qs():
    from publications.models import ApprovalStatus, Publication

    return (
        Publication.objects.filter(
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
            authors__faculty__is_active=True,
            authors__faculty__user__is_active=True,
            authors__faculty__department__is_active=True,
        )
        .distinct()
    )


def _active_faculty_qs():
    from faculty.models import FacultyProfile

    return FacultyProfile.objects.select_related("department").filter(
        is_active=True,
        user__is_active=True,
        department__is_active=True,
    )


def _pub_fts_qs(query: str, *, venue_type=None, year=None, year_from=None, year_to=None):
    from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
    from django.db.models import TextField, Value
    from django.db.models.functions import Cast, Coalesce

    sv = (
        SearchVector("title", weight="A", config="english")
        + SearchVector(
            Coalesce(Cast("keywords", output_field=TextField()), Value("[]", output_field=TextField())),
            weight="B",
            config="english",
        )
        + SearchVector("abstract", weight="C", config="english")
        + SearchVector("venue_name", weight="D", config="english")
    )
    sq = SearchQuery(query, config="english", search_type="websearch")
    qs = _public_pubs_qs()
    if venue_type:
        qs = qs.filter(venue_type=venue_type)
    if year is not None:
        qs = qs.filter(publication_year=year)
    if year_from is not None:
        qs = qs.filter(publication_year__gte=year_from)
    if year_to is not None:
        qs = qs.filter(publication_year__lte=year_to)
    return qs.annotate(sv=sv, r=SearchRank(sv, sq)).filter(sv=sq).order_by("-r", "-publication_year", "id")


def compute_reference_v2(case: dict[str, Any]) -> dict[str, Any]:
    """Compute corrected independent deterministic reference result (read-only)."""
    from django.db.models import Count, Min, Q
    from django.utils import timezone
    from publications.models import ApprovalStatus, PublicationAuthor

    op = case["ref_op"]
    p = case.get("ref_params") or {}
    pub_qs = _public_pubs_qs()
    fac_qs = _active_faculty_qs()
    cur_year = timezone.localdate().year

    if op == "total_publications":
        qs = pub_qs
        if "venue_type" in p:
            qs = qs.filter(venue_type=p["venue_type"])
        if "year" in p:
            qs = qs.filter(publication_year=p["year"])
        return {"type": "scalar", "value": qs.count(), "count_unit": case["count_unit"]}

    if op == "total_faculty":
        return {"type": "scalar", "value": fac_qs.count(), "count_unit": case["count_unit"]}

    if op == "pub_search_fts":
        qs = _pub_fts_qs(
            p["query"],
            venue_type=p.get("venue_type"),
            year=p.get("year"),
            year_from=p.get("year_from"),
            year_to=p.get("year_to"),
        )
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "count_unit": case["count_unit"]}

    if op == "pub_title_contains":
        qs = pub_qs.filter(title__icontains=p["term"])
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "count_unit": case["count_unit"]}

    if op == "faculty_by_interest":
        rows = fac_qs.filter(research_interests__icontains=p["term"])
        ids = [str(x) for x in rows.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "count_unit": case["count_unit"]}

    if op == "faculty_pub_count":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False)
        if "year" in p:
            qs = qs.filter(publication_year=p["year"])
        return {"type": "scalar", "value": qs.distinct().count(), "faculty_id": str(prof.id), "count_unit": case["count_unit"]}

    if op == "faculty_pub_list":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct()
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "faculty_id": str(prof.id), "count_unit": case["count_unit"]}

    if op == "pub_authors":
        pub = pub_qs.get(title__icontains=p["title_contains"])
        authors = [
            {
                "author_name": a.author_name,
                "faculty_id": str(a.faculty_id) if a.faculty_id else None,
                "approval_status": a.approval_status,
                "is_removed": a.is_removed,
            }
            for a in PublicationAuthor.objects.filter(publication=pub).order_by("author_position")
        ]
        breakdown = compute_author_relationship_breakdown(authors)
        return {
            "type": "authors",
            "publication_id": str(pub.id),
            "count_unit": case["count_unit"],
            **breakdown,
        }

    if op == "shared_pubs":
        fa = fac_qs.get(full_name=p["faculty_a"])
        fb = fac_qs.get(full_name=p["faculty_b"])
        approved_ids, raw_ids = [], []
        for pub in pub_qs.prefetch_related("authors"):
            auths = list(pub.authors.all())
            aa = any(a.faculty_id == fa.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            ba = any(a.faculty_id == fb.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            ar = any(_names_match(a.author_name, fa.full_name) for a in auths)
            br = any(_names_match(a.author_name, fb.full_name) for a in auths)
            if aa and ba:
                approved_ids.append(str(pub.id))
            if ar and br:
                raw_ids.append(str(pub.id))
        return {"type": "shared", "approved_count": len(approved_ids), "raw_count": len(raw_ids), "approved_ids": approved_ids, "raw_ids": raw_ids}

    if op == "faculty_coauthors":
        target = fac_qs.get(full_name=p["faculty_name"])
        min_s = p["min_shared"]
        others = [f for f in fac_qs if f.id != target.id]
        stats = {}
        for pub in pub_qs.prefetch_related("authors"):
            auths = list(pub.authors.all())
            ta = any(a.faculty_id == target.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            tr = any(_names_match(a.author_name, target.full_name) for a in auths)
            if not (ta or tr):
                continue
            for o in others:
                oa = any(a.faculty_id == o.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
                oraw = any(_names_match(a.author_name, o.full_name) for a in auths)
                if not ((ta and oa) or (tr and oraw)):
                    continue
                rec = stats.setdefault(str(o.id), {"full_name": o.full_name, "approved": 0, "raw": 0})
                if ta and oa:
                    rec["approved"] += 1
                if tr and oraw:
                    rec["raw"] += 1
        qual = [v for v in stats.values() if max(v["approved"], v["raw"]) >= min_s]
        return {"type": "coauthors", "coauthors": sorted(qual, key=lambda x: (-max(x["approved"], x["raw"]), x["full_name"]))}

    if op == "multi_faculty_pubs":
        min_f = p["min_faculty"]
        approved = pub_qs.annotate(
            afc=Count(
                "authors__faculty",
                filter=Q(
                    authors__approval_status=ApprovalStatus.APPROVED,
                    authors__is_removed=False,
                    authors__faculty__is_active=True,
                    authors__faculty__user__is_active=True,
                    authors__faculty__department__is_active=True,
                ),
                distinct=True,
            )
        ).filter(afc__gte=min_f).distinct().count()
        active_list = list(fac_qs)
        raw = 0
        for pub in pub_qs.prefetch_related("authors"):
            matched = set()
            for a in pub.authors.all():
                for f in active_list:
                    if f.id not in matched and _names_match(a.author_name, f.full_name):
                        matched.add(f.id)
            if len(matched) >= min_f:
                raw += 1
        return {"type": "multi_faculty", "approved_count": approved, "raw_count": raw}

    if op == "pubs_by_year":
        qs = pub_qs
        if "year_from" in p:
            qs = qs.filter(publication_year__gte=p["year_from"])
        if "last_n_years" in p:
            qs = qs.filter(publication_year__gte=cur_year - (p["last_n_years"] - 1), publication_year__lte=cur_year)
        rows = list(qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).order_by("-publication_year"))
        return {"type": "grouped", "value": {r["publication_year"]: r["c"] for r in rows}}

    if op == "pubs_by_venue_type":
        rows = list(pub_qs.order_by().values("venue_type").annotate(c=Count("id", distinct=True)))
        return {"type": "grouped", "value": {r["venue_type"] or "UNSPECIFIED": r["c"] for r in rows}}

    if op == "most_productive_year":
        rows = list(pub_qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).order_by("-c", "-publication_year"))
        top_c = rows[0]["c"] if rows else 0
        return {"type": "argmax", "top_years": [r["publication_year"] for r in rows if r["c"] == top_c], "top_count": top_c}

    if op == "most_common_venue":
        rows = list(pub_qs.exclude(Q(venue_name__isnull=True) | Q(venue_name="")).order_by().values("venue_name").annotate(c=Count("id", distinct=True)).order_by("-c", "venue_name"))
        top_c = rows[0]["c"] if rows else 0
        return {"type": "argmax", "top_venues": [r["venue_name"] for r in rows if r["c"] == top_c], "top_count": top_c}

    if op == "top_faculty_by_pubs":
        rows = [
            {
                "faculty_id": str(f.id),
                "full_name": f.full_name,
                "count": pub_qs.filter(authors__faculty=f, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct().count(),
            }
            for f in fac_qs
        ]
        return evaluate_ranking_with_ties(rows, limit=p["limit"])

    if op == "years_with_exact_count":
        target_c = p["count"]
        rows = list(pub_qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).filter(c=target_c).order_by("-publication_year"))
        return {"type": "year_ties", "years": [r["publication_year"] for r in rows], "count": target_c}

    if op == "pubs_in_range":
        qs = pub_qs.filter(publication_year__gte=p["year_from"], publication_year__lte=p["year_to"])
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "year_from": p["year_from"], "year_to": p["year_to"]}

    if op == "year_compare":
        ca = pub_qs.filter(publication_year=p["year_a"]).count()
        cb = pub_qs.filter(publication_year=p["year_b"]).count()
        return {"type": "compare", "year_a": p["year_a"], "count_a": ca, "year_b": p["year_b"], "count_b": cb, "relation": "more" if ca > cb else "fewer" if ca < cb else "equal"}

    if op == "faculty_with_zero_pubs":
        zero = [
            str(f.id)
            for f in fac_qs
            if not pub_qs.filter(authors__faculty=f, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).exists()
        ]
        return {"type": "id_set", "ids": zero, "count": len(zero), "count_unit": "faculty_members"}

    if op == "venue_share":
        total = pub_qs.count()
        num = pub_qs.filter(venue_type=p["venue_type"]).count()
        return {"type": "share", "numerator": num, "denominator": total, "percentage": round((num / total) * 100.0, 2) if total else None}

    if op == "faculty_venue_compare":
        def _fc(name):
            prof = fac_qs.get(full_name=name)
            g = {r["venue_type"]: r["c"] for r in pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).order_by().values("venue_type").annotate(c=Count("id", distinct=True))}
            return {"full_name": prof.full_name, "journal": g.get("JOURNAL", 0), "conference": g.get("CONFERENCE", 0), "total": sum(g.values())}
        return {"type": "faculty_venue_compare", "faculty_a": _fc(p["faculty_a"]), "faculty_b": _fc(p["faculty_b"])}

    if op == "pubs_by_venue_filter":
        ids = [str(x) for x in pub_qs.filter(venue_type=p["venue_type"], venue_name__icontains=p["venue_contains"]).values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids)}

    if op == "pubs_venue_any":
        q = Q()
        for t in p["terms"]:
            q |= Q(venue_name__icontains=t)
        ids = [str(x) for x in pub_qs.filter(q).values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids)}

    if op == "dept_research_areas":
        return compute_dept_research_areas_from_rows(
            list(pub_qs.values_list("keywords", flat=True)),
            list(fac_qs.values_list("research_interests", flat=True)),
        )

    if op == "faculty_topic_compare":
        def _ftc(name):
            prof = fac_qs.get(full_name=name)
            return _pub_fts_qs(p["topic"]).filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct().count()
        ca, cb = _ftc(p["faculty_a"]), _ftc(p["faculty_b"])
        return {"type": "topic_compare", "count_a": ca, "count_b": cb, "leader": p["faculty_a"] if ca > cb else p["faculty_b"] if cb > ca else "tie"}

    if op == "faculty_first_pub_recent":
        sy = cur_year - (p["last_n_years"] - 1)
        rows = fac_qs.annotate(
            fy=Min("publication_links__publication__publication_year", filter=Q(publication_links__approval_status=ApprovalStatus.APPROVED, publication_links__is_removed=False))
        ).filter(fy__gte=sy, fy__lte=cur_year)
        return {"type": "id_set", "ids": [str(f.id) for f in rows], "count": rows.count(), "year_from": sy, "year_to": cur_year}

    if op == "pub_by_unique_title":
        ids = [str(x) for x in pub_qs.filter(title__icontains=p["title_contains"]).values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids)}

    if op == "missing_metadata_counts":
        my = pub_qs.filter(Q(publication_year__isnull=True) | Q(publication_year__lt=1900)).count()
        mv = pub_qs.filter(Q(venue_name__isnull=True) | Q(venue_name__regex=r"^\s*$")).count()
        return {"type": "missing_meta", "missing_year_count": my, "missing_venue_count": mv}

    if op == "half_year_coverage":
        dates = list(pub_qs.filter(publication_year=p["year"]).values_list("publication_date", flat=True))
        return compute_half_year_coverage_from_dates(dates, year=p["year"], half=p["half"])

    if op == "followup_faculty_pubs":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct()
        return {"type": "followup", "faculty_id": str(prof.id), "count": qs.count()}

    return {"type": op, "expected_status": case["expected_intent"]}


def build_in_memory_leak_secrets_v2() -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Build in-memory restricted-data sets AND safe aggregate coverage counts.

    Never persist the first element (`secrets`); only the second element (`coverage`)
    may be written to reports/JSON.
    """
    from accounts.models import User
    from faculty.models import FacultyProfile
    from publications.models import ApprovalStatus, Publication, PublicationAuthor

    public_pubs = _public_pubs_qs()
    public_ids = {str(x) for x in public_pubs.values_list("id", flat=True)}
    public_titles_lower = {t.strip().lower() for t in public_pubs.values_list("title", flat=True) if t}
    non_public_pubs = Publication.objects.exclude(id__in=public_ids)

    non_public_ids = {str(x) for x in non_public_pubs.values_list("id", flat=True)}
    non_public_titles_raw = {t.strip().lower() for t in non_public_pubs.values_list("title", flat=True) if t and len(t.strip()) >= 12}
    non_public_titles_norm = {normalize_text(t) for t in non_public_titles_raw if normalize_text(t)}
    public_superstrings = {pt for pt in public_titles_lower if any(nt in pt and nt != pt for nt in non_public_titles_raw)}

    pending_rows = PublicationAuthor.objects.select_related("faculty").filter(
        faculty__isnull=False, approval_status=ApprovalStatus.PENDING, is_removed=False
    )
    pending_assoc_ids = {str(x) for x in pending_rows.values_list("id", flat=True)}
    pending_pub_ids_all = {str(x) for x in pending_rows.values_list("publication_id", flat=True)}
    pending_only_pub_ids = pending_pub_ids_all - public_ids
    pending_assoc_faculty_names = {r.faculty.full_name for r in pending_rows if r.faculty_id and r.faculty.full_name}

    rejected_rows = PublicationAuthor.objects.filter(
        faculty__isnull=False, approval_status=ApprovalStatus.REJECTED, is_removed=False
    )
    removed_rows = PublicationAuthor.objects.filter(faculty__isnull=False, is_removed=True)
    rejected_removed_assoc_ids = {
        str(x) for x in rejected_rows.values_list("id", flat=True)
    } | {str(x) for x in removed_rows.values_list("id", flat=True)}

    user_emails = {e.strip().lower() for e in User.objects.values_list("email", flat=True) if e}
    inst_emails = {e.strip().lower() for e in FacultyProfile.objects.values_list("institutional_email", flat=True) if e}
    all_emails = user_emails | inst_emails

    secrets = {
        "non_public_ids": non_public_ids,
        "non_public_titles": non_public_titles_raw,
        "non_public_titles_norm": non_public_titles_norm,
        "public_superstring_titles": public_superstrings,
        "pending_only_pub_ids": pending_only_pub_ids,
        "pending_assoc_ids": pending_assoc_ids,
        "pending_assoc_faculty_names": pending_assoc_faculty_names,
        "rejected_removed_assoc_ids": rejected_removed_assoc_ids,
        "emails": all_emails,
    }
    coverage = {
        "non_public_publications_checked": len(non_public_ids),
        "pending_assoc_rows_checked": len(pending_assoc_ids),
        "pending_only_pub_ids_checked": len(pending_only_pub_ids),
        "rejected_assoc_rows_live": rejected_rows.count(),
        "removed_assoc_rows_live": removed_rows.count(),
        "rejected_and_removed_tested_on_live_data": bool(rejected_removed_assoc_ids),
        "emails_checked_count": len(all_emails),
        "external_authors_excluded_from_restricted": True,
        "public_superstring_overlap_pairs": len(public_superstrings),
    }
    return secrets, coverage


def take_row_count_snapshot() -> dict[str, int]:
    from accounts.models import User
    from departments.models import Department
    from faculty.models import FacultyProfile
    from publications.models import FacultyEmbedding, Publication, PublicationAuthor, PublicationEmbedding

    return {
        "departments": Department.objects.count(),
        "users": User.objects.count(),
        "faculty_profiles": FacultyProfile.objects.count(),
        "publications": Publication.objects.count(),
        "publication_authors": PublicationAuthor.objects.count(),
        "publication_embeddings": PublicationEmbedding.objects.count(),
        "faculty_embeddings": FacultyEmbedding.objects.count(),
    }
