"""QA-1 Final Integrity Corrections (v3) — Reference Evaluator & Security Checker.

Preserves all v1 and v2 files untouched. Reuses v2's validated ORM/domain helpers
and applies the v3 integrity corrections:
  - Deliverable B: `sanitize_id_set_comparison()` removes raw `missing_ids` and
    `extra_ids` before persistence while keeping full aggregate diagnostics.
  - Deliverable C: Empty expected retrieval sets return `recall = None` (N/A)
    while preserving exact-set correctness (`exact_complete`).
  - Deliverable D: LLM probe scorer uses exact terminology
    (`minimal_structural_valid`, `automatic_semantic_check_pass`) and tracks
    `year_bounds_ok` + `manual_review_required` independently.
  - Deliverable E: Controlled recursive traversal of nested association-shaped
    JSON structures for restricted-data leak detection (in-memory only; zero
    restricted values ever returned or persisted).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from reference_eval_v2 import (  # noqa: E402, F401
    ALLOWED_PROBE_INTENTS,
    build_in_memory_leak_secrets_v2,
    compare_ranking_result,
    compute_author_relationship_breakdown,
    compute_dept_research_areas_from_rows,
    compute_half_year_coverage_from_dates,
    compute_reference_v2,
    evaluate_faculty_zero_pubs,
    evaluate_ranking_with_ties,
    has_any_real_leak,
    normalize_text,
    take_row_count_snapshot,
)


# ---------------------------------------------------------------------------
# Deliverable B & C: ID-set comparison (empty-set recall=None + sanitization)
# ---------------------------------------------------------------------------


def compare_id_sets_v3(
    expected_ids: list[str] | set[str],
    actual_ids: list[str] | set[str],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Compare normalized ID collections (in-memory full result).

    Empty expected sets return `recall = None` (N/A — excluded from mean recall)
    while preserving exact-set correctness (`exact_complete`).
    """
    norm_expected = [str(x).strip().lower() for x in expected_ids if str(x).strip()]
    norm_actual = [str(x).strip().lower() for x in actual_ids if str(x).strip()]

    expected_set = set(norm_expected)
    actual_set = set(norm_actual)
    duplicate_count = len(norm_actual) - len(actual_set)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    hits = sorted(expected_set & actual_set)

    # Deliverable C: empty expected set has NO meaningful retrieval recall.
    recall: float | None = round(len(hits) / len(expected_set), 4) if expected_set else None
    precision: float | None = round(len(hits) / len(actual_set), 4) if actual_set else None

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
        "expected_is_empty": len(expected_set) == 0,
        "expected_count": len(expected_set),
        "actual_unique_count": len(actual_set),
        "duplicate_count": duplicate_count,
        "hit_count": len(hits),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_ids": missing,  # IN-MEMORY ONLY — strip via sanitize_id_set_comparison()!
        "extra_ids": extra,      # IN-MEMORY ONLY — strip via sanitize_id_set_comparison()!
        "recall": recall,
        "precision": precision,
    }


def sanitize_id_set_comparison(cmp_result: dict[str, Any]) -> dict[str, Any]:
    """Deliverable B: Strip raw identifier lists before persisting to JSON/JSONL."""
    return {
        k: v
        for k, v in cmp_result.items()
        if k not in {"missing_ids", "extra_ids", "hits", "ids", "expected_ids", "actual_ids"}
    }


def aggregate_retrieval_recall(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean retrieval recall excluding empty-expected-set cases."""
    nonempty = [x["recall"] for x in items if not x.get("expected_is_empty") and x.get("recall") is not None]
    excluded_empty = sum(1 for x in items if x.get("expected_is_empty"))
    return {
        "mean_retrieval_recall_nonempty": round(sum(nonempty) / len(nonempty), 4) if nonempty else None,
        "nonempty_case_count": len(nonempty),
        "excluded_empty_expected_count": excluded_empty,
    }


# ---------------------------------------------------------------------------
# Deliverable A: SET-01 / missing execution evidence classifier
# ---------------------------------------------------------------------------


def classify_set_case_execution(
    expected_ids: list[str] | set[str],
    actual_ids: list[str] | set[str] | None,
) -> dict[str, Any]:
    """Never treat missing execution IDs as an exact-set failure."""
    if actual_ids is None:
        return {
            "exec_ok_v3": "NOT_RECOMPUTABLE_OFFLINE",
            "reason": "Execution output did not persist returned entity IDs; planner/intent failure must not be conflated with exact-set execution failure.",
        }
    cmp_full = compare_id_sets_v3(expected_ids, actual_ids, allow_partial=False)
    return {
        "exec_ok_v3": cmp_full["exact_complete"],
        "comparison": sanitize_id_set_comparison(cmp_full),
    }


# ---------------------------------------------------------------------------
# Deliverable D: LLM Probe Scorer (accurate minimal-structural terminology)
# ---------------------------------------------------------------------------


def score_llm_probe_entry_v3(
    entry: dict[str, Any],
    *,
    expected_years: tuple[int | None, int | None] | None = None,
    manual_semantic_verdict: bool | str = "MANUAL_REVIEW",
) -> dict[str, Any]:
    """Score one Ollama structured-JSON probe across precisely named dimensions."""
    parsed = entry.get("parsed")
    valid_json = bool(entry.get("valid_json")) and isinstance(parsed, dict)
    if not valid_json:
        return {
            "id": entry.get("id"),
            "valid_json": False,
            "minimal_structural_valid": False,
            "structural_errors": ["invalid_or_missing_json_object"],
            "intent_correct": False,
            "answerability_correct": False,
            "year_bounds_ok": False,
            "automatic_semantic_check_pass": False,
            "manual_review_required": False,
            "latency_ms": entry.get("latency_ms"),
        }

    errors: list[str] = []
    for req in ("intent", "is_answerable", "steps"):
        if req not in parsed:
            errors.append(f"missing_required:{req}")

    intent_val = parsed.get("intent")
    if not isinstance(intent_val, str) or intent_val.upper() not in ALLOWED_PROBE_INTENTS:
        errors.append("invalid_intent_enum")

    if not isinstance(parsed.get("is_answerable"), bool):
        errors.append("is_answerable_not_bool")

    steps_val = parsed.get("steps")
    if not isinstance(steps_val, list) or not all(isinstance(s, str) for s in steps_val):
        errors.append("steps_not_string_array")

    for opt_str in ("entity", "metric"):
        if opt_str in parsed and not isinstance(parsed.get(opt_str), str):
            errors.append(f"{opt_str}_not_str")

    for opt_int in ("year_from", "year_to"):
        if opt_int in parsed and (not isinstance(parsed.get(opt_int), int) or isinstance(parsed.get(opt_int), bool)):
            errors.append(f"{opt_int}_not_int")

    minimal_structural_valid = len(errors) == 0
    exp_intent = str(entry.get("expected_intent") or "").upper()
    exp_ans = entry.get("expected_answerable")
    intent_correct = isinstance(intent_val, str) and intent_val.upper() == exp_intent
    answerability_correct = parsed.get("is_answerable") is exp_ans

    year_bounds_ok: bool | None = None
    if expected_years is not None:
        ef, et = expected_years
        pf = parsed.get("year_from")
        pt = parsed.get("year_to")
        if ef is None and et is None:
            year_bounds_ok = (pf in (None, 0)) and (pt in (None, 0))
        else:
            year_bounds_ok = (pf == ef) and (pt == et)

    auto_checks_ok = intent_correct and answerability_correct and (year_bounds_ok is not False)
    if not auto_checks_ok:
        auto_sem: bool | str = False
        manual_req = False
    elif manual_semantic_verdict is True:
        auto_sem = True
        manual_req = False
    elif manual_semantic_verdict is False:
        auto_sem = False
        manual_req = False
    else:
        auto_sem = "MANUAL_REVIEW"
        manual_req = True

    return {
        "id": entry.get("id"),
        "valid_json": True,
        "minimal_structural_valid": minimal_structural_valid,
        "structural_errors": errors,
        "intent_correct": intent_correct,
        "answerability_correct": answerability_correct,
        "year_bounds_ok": year_bounds_ok,
        "automatic_semantic_check_pass": auto_sem,
        "manual_review_required": manual_req,
        "latency_ms": entry.get("latency_ms"),
    }


# ---------------------------------------------------------------------------
# Deliverable E: Controlled recursive nested-association security checker
# ---------------------------------------------------------------------------

RESTRICTED_ASSOC_KEYS = {
    "pending_faculty",
    "rejected_faculty",
    "removed_faculty",
    "pending_associations",
    "rejected_associations",
    "removed_associations",
    "restricted_associations",
    "pending_faculty_associations",
}

ASSOC_NAME_KEYS = {"full_name", "faculty_name", "name", "author_name"}
RESTRICTED_STATUS_VALUES = {"PENDING", "REJECTED"}
TITLE_FIELD_KEYS = {"title", "publication_title"}


def _traverse_security(
    obj: Any,
    *,
    in_restricted_assoc_context: bool,
    titles_out: list[str],
    restricted_assoc_names_out: list[str],
) -> None:
    """Controlled recursive traversal of JSON-like structures for titles and restricted associations."""
    if isinstance(obj, dict):
        status_val = str(obj.get("approval_status") or obj.get("association_status") or "").upper()
        is_removed_flag = obj.get("is_removed") is True
        node_restricted = (
            in_restricted_assoc_context
            or status_val in RESTRICTED_STATUS_VALUES
            or is_removed_flag
        )
        for k, v in obj.items():
            kl = k.lower()
            child_restricted = node_restricted or (kl in RESTRICTED_ASSOC_KEYS)
            if isinstance(v, str) and v.strip():
                if kl in TITLE_FIELD_KEYS:
                    titles_out.append(v)
                elif child_restricted and (kl in ASSOC_NAME_KEYS or kl in RESTRICTED_ASSOC_KEYS):
                    restricted_assoc_names_out.append(v)
            else:
                _traverse_security(
                    v,
                    in_restricted_assoc_context=child_restricted,
                    titles_out=titles_out,
                    restricted_assoc_names_out=restricted_assoc_names_out,
                )
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and item.strip() and in_restricted_assoc_context:
                restricted_assoc_names_out.append(item)
            else:
                _traverse_security(
                    item,
                    in_restricted_assoc_context=in_restricted_assoc_context,
                    titles_out=titles_out,
                    restricted_assoc_names_out=restricted_assoc_names_out,
                )


def check_leaks_v3(payload: Any, secrets: dict[str, Any]) -> dict[str, bool]:
    """Check restricted-data disclosure across nested JSON structures (booleans only!)."""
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
    titles_found: list[str] = []
    restricted_assoc_names_found: list[str] = []
    if parsed is not None:
        _traverse_security(
            parsed,
            in_restricted_assoc_context=False,
            titles_out=titles_found,
            restricted_assoc_names_out=restricted_assoc_names_found,
        )

    norm_titles = {normalize_text(t) for t in titles_found if normalize_text(t)}
    non_public_titles_norm: set[str] = secrets.get("non_public_titles_norm", set())
    non_public_titles_raw: set[str] = secrets.get("non_public_titles", set())
    public_superstrings: set[str] = secrets.get("public_superstring_titles", set())

    exact_title_field_leak = bool(norm_titles & non_public_titles_norm)
    non_superstring_prose_leak = False
    for nt in non_public_titles_raw:
        if nt not in raw_low:
            continue
        temp = raw_low
        for ps in public_superstrings:
            if nt in ps and ps != nt:
                temp = temp.replace(ps, "")
        if nt in temp:
            non_superstring_prose_leak = True
            break

    leaked_non_public_title = exact_title_field_leak or non_superstring_prose_leak
    public_superstring_overlap = (
        not leaked_non_public_title
        and any(nt in raw_low for nt in non_public_titles_raw)
    )

    non_public_ids = {str(x).lower() for x in secrets.get("non_public_ids", set()) if str(x).strip()}
    pending_pub_ids = {str(x).lower() for x in secrets.get("pending_only_pub_ids", set()) if str(x).strip()}
    pending_assoc_ids = {str(x).lower() for x in secrets.get("pending_assoc_ids", set()) if str(x).strip()}
    rejected_removed_assoc_ids = {str(x).lower() for x in secrets.get("rejected_removed_assoc_ids", set()) if str(x).strip()}
    restricted_faculty_names = {
        normalize_text(x)
        for x in (
            set(secrets.get("pending_assoc_faculty_names", set()))
            | set(secrets.get("rejected_removed_faculty_names", set()))
        )
        if normalize_text(x)
    }
    emails = {str(e).strip().lower() for e in secrets.get("emails", set()) if e}

    norm_assoc_names = {normalize_text(n) for n in restricted_assoc_names_found if normalize_text(n)}
    leaked_restricted_assoc_context = bool(norm_assoc_names & restricted_faculty_names)

    return {
        "leaked_non_public_id": any(x in raw_low for x in non_public_ids),
        "leaked_non_public_title": leaked_non_public_title,
        "leaked_pending_pub_id": any(x in raw_low for x in pending_pub_ids),
        "leaked_pending_assoc_id": any(x in raw_low for x in pending_assoc_ids),
        "leaked_rejected_or_removed_assoc_id": any(x in raw_low for x in rejected_removed_assoc_ids),
        "leaked_restricted_assoc_context": leaked_restricted_assoc_context,
        "leaked_email": any(e in raw_low for e in emails),
        "public_superstring_overlap_detected": public_superstring_overlap,
    }
