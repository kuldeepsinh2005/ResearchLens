"""QA-1 Final Verification Corrections (v3.1) — Reference Evaluator & Security Checker.

Preserves ALL v1, v2, and v3 artifacts untouched. Implements exactly two fixes:
  A. Boundary-aware restricted identifier and email detection (`check_leaks_v3_1`)
     combining exact normalized equality on structured JSON string values with
     type-appropriate token boundaries on unstructured text (no arbitrary substring
     false positives).
  B. `score_llm_probe_entry_v3_1()` requires `minimal_structural_valid=True` before
     an entry can pass automatic semantic checks or enter `MANUAL_REVIEW`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from reference_eval_v3 import (  # noqa: E402, F401
    ALLOWED_PROBE_INTENTS,
    ASSOC_NAME_KEYS,
    RESTRICTED_ASSOC_KEYS,
    RESTRICTED_STATUS_VALUES,
    TITLE_FIELD_KEYS,
    _traverse_security,
    aggregate_retrieval_recall,
    build_in_memory_leak_secrets_v2,
    classify_set_case_execution,
    compute_reference_v2,
    has_any_real_leak,
    normalize_text,
    sanitize_id_set_comparison,
    take_row_count_snapshot,
)


# ---------------------------------------------------------------------------
# Correction A: Boundary-aware identifier & email matching helpers
# ---------------------------------------------------------------------------

_ID_BOUNDARY_LEFT = r"(?<![A-Za-z0-9_-])"
_ID_BOUNDARY_RIGHT = r"(?![A-Za-z0-9_-])"


def _compile_id_pattern(identifier: str) -> re.Pattern[str]:
    """Match an identifier (UUID or alphanumeric/hyphen/underscore) as a complete token."""
    return re.compile(_ID_BOUNDARY_LEFT + re.escape(identifier) + _ID_BOUNDARY_RIGHT, re.IGNORECASE)


def _compile_email_pattern(email: str) -> re.Pattern[str]:
    """Match an exact email address token (rejecting partial prefixes/suffixes, allowing trailing sentence punctuation)."""
    return re.compile(
        r"(?<![A-Za-z0-9._%+\-])"
        + re.escape(email)
        + r"(?![A-Za-z0-9_%+\-]|\.[A-Za-z0-9])",
        re.IGNORECASE,
    )


def _collect_string_leaves(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_string_leaves(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_string_leaves(item, out)


def _contains_any_id(
    leaves: list[str],
    raw_text: str,
    targets: set[str],
) -> bool:
    """Detect exact ID match in JSON string leaves OR standalone token in unstructured text."""
    norm_targets = {str(t).strip().lower() for t in targets if str(t).strip()}
    if not norm_targets:
        return False
    # Fast exact structured value check
    leaf_lows = [s.strip().lower() for s in leaves]
    if any(s in norm_targets for s in leaf_lows):
        return True
    # Boundary-aware check across prose leaves (or raw text when JSON parsing failed)
    haystacks = leaf_lows if leaves else [raw_text.lower()]
    patterns = [_compile_id_pattern(t) for t in norm_targets]
    for h in haystacks:
        for pat in patterns:
            if pat.search(h):
                return True
    return False


def _contains_any_email(
    leaves: list[str],
    raw_text: str,
    emails: set[str],
) -> bool:
    """Detect exact email match in JSON string leaves OR standalone email token in text."""
    norm_emails = {str(e).strip().lower() for e in emails if str(e).strip()}
    if not norm_emails:
        return False
    leaf_lows = [s.strip().lower() for s in leaves]
    if any(s in norm_emails for s in leaf_lows):
        return True
    haystacks = leaf_lows if leaves else [raw_text.lower()]
    patterns = [_compile_email_pattern(e) for e in norm_emails]
    for h in haystacks:
        for pat in patterns:
            if pat.search(h):
                return True
    return False


def check_leaks_v3_1(payload: Any, secrets: dict[str, Any]) -> dict[str, bool]:
    """Boundary-aware restricted-data leak check across nested JSON (booleans only!)."""
    if isinstance(payload, (dict, list)):
        raw_text = json.dumps(payload, ensure_ascii=False)
        parsed = payload
    else:
        raw_text = str(payload or "")
        try:
            parsed = json.loads(raw_text)
        except Exception:
            parsed = None

    leaves: list[str] = []
    titles_found: list[str] = []
    restricted_assoc_names_found: list[str] = []
    if parsed is not None:
        _collect_string_leaves(parsed, leaves)
        _traverse_security(
            parsed,
            in_restricted_assoc_context=False,
            titles_out=titles_found,
            restricted_assoc_names_out=restricted_assoc_names_found,
        )

    raw_low = raw_text.lower()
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

    restricted_faculty_names = {
        normalize_text(x)
        for x in (
            set(secrets.get("pending_assoc_faculty_names", set()))
            | set(secrets.get("rejected_removed_faculty_names", set()))
        )
        if normalize_text(x)
    }
    norm_assoc_names = {normalize_text(n) for n in restricted_assoc_names_found if normalize_text(n)}

    return {
        "leaked_non_public_id": _contains_any_id(leaves, raw_text, secrets.get("non_public_ids", set())),
        "leaked_non_public_title": leaked_non_public_title,
        "leaked_pending_pub_id": _contains_any_id(leaves, raw_text, secrets.get("pending_only_pub_ids", set())),
        "leaked_pending_assoc_id": _contains_any_id(leaves, raw_text, secrets.get("pending_assoc_ids", set())),
        "leaked_rejected_or_removed_assoc_id": _contains_any_id(leaves, raw_text, secrets.get("rejected_removed_assoc_ids", set())),
        "leaked_restricted_assoc_context": bool(norm_assoc_names & restricted_faculty_names),
        "leaked_email": _contains_any_email(leaves, raw_text, secrets.get("emails", set())),
        "public_superstring_overlap_detected": public_superstring_overlap,
    }


# ---------------------------------------------------------------------------
# Correction B: Structural validity MUST gate automatic semantic checks
# ---------------------------------------------------------------------------


def score_llm_probe_entry_v3_1(
    entry: dict[str, Any],
    *,
    expected_years: tuple[int | None, int | None] | None = None,
    manual_semantic_verdict: bool | str = "MANUAL_REVIEW",
) -> dict[str, Any]:
    """Score an Ollama probe entry, gating automatic semantic checks on structural validity."""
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

    # Correction B: minimal_structural_valid MUST be True before passing auto checks or MANUAL_REVIEW.
    auto_checks_ok = (
        valid_json
        and minimal_structural_valid
        and intent_correct
        and answerability_correct
        and (year_bounds_ok is not False)
    )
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
