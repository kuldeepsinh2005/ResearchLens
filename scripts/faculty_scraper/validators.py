"""Validation, duplicate detection, and manual-review flagging for scraped records."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlparse

from .normalizers import normalize_department

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_AICTE_ID_RE = re.compile(r"^\d{1,4}-\d{6,14}$")
_QUAL_WITH_DESIG_RE = re.compile(r"^(?:assistant\s+professor|associate\s+professor|professor)\b", re.IGNORECASE)
_REQUIRED_FIELDS = ("full_name", "designation", "department", "institutional_email")


def _is_valid_email(email: str | None) -> bool:
    return bool(email and _EMAIL_RE.match(email))


def _is_valid_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _name_similarity_key(name: str) -> str:
    cleaned = re.sub(r"\b(dr|prof|mr|mrs|ms)\b\.?", "", name.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", cleaned)).strip()


def validate_and_flag_records(
    records: list[dict[str, Any]],
    *,
    expected_department: str | None = None,
) -> dict[str, Any]:
    """Validate scraped faculty records and emit duplicate/similar-name review flags."""
    expected_dept = (
        normalize_department(expected_department) if expected_department else None
    )

    valid_records: list[dict[str, Any]] = []
    validation_failures: list[dict[str, Any]] = []
    duplicate_warnings: list[dict[str, Any]] = []
    manual_review_flags: list[dict[str, Any]] = []

    seen_emails: dict[str, int] = {}
    seen_profile_urls: dict[str, int] = {}
    records_with_missing = 0

    for idx, rec in enumerate(records):
        errors: list[str] = []
        missing_fields = [f for f in _REQUIRED_FIELDS if not rec.get(f)]
        if missing_fields:
            records_with_missing += 1
            errors.append(f"Missing required fields: {', '.join(missing_fields)}")

        email = rec.get("institutional_email")
        if email and not _is_valid_email(email):
            errors.append(f"Invalid email format: {email}")

        for url_field in ("official_profile_url", "scholar_profile_url", "photo_url"):
            url_val = rec.get(url_field)
            if url_val and not _is_valid_http_url(url_val):
                errors.append(f"Invalid URL in {url_field}: {url_val}")

        aicte_id = rec.get("aicte_id")
        if aicte_id and not _AICTE_ID_RE.match(str(aicte_id)):
            errors.append(f"Invalid AICTE ID format: {aicte_id}")

        designation = rec.get("designation")
        if isinstance(designation, str) and designation.strip().lower() in {"assistant", "associate"}:
            errors.append(f"Truncated designation: {designation}")

        qualifications = rec.get("qualifications")
        if isinstance(qualifications, str) and _QUAL_WITH_DESIG_RE.match(qualifications.strip()):
            errors.append(f"Qualifications contain designation text: {qualifications}")

        dept = rec.get("department")
        if expected_dept and dept and normalize_department(dept) != expected_dept:
            errors.append(
                f"Inconsistent department '{dept}' (expected '{expected_dept}')"
            )

        if email and _is_valid_email(email):
            if email in seen_emails:
                duplicate_warnings.append(
                    {
                        "type": "DUPLICATE_EMAIL",
                        "email": email,
                        "indices": [seen_emails[email], idx],
                    }
                )
            else:
                seen_emails[email] = idx

        profile_url = rec.get("official_profile_url")
        if profile_url:
            if profile_url in seen_profile_urls:
                duplicate_warnings.append(
                    {
                        "type": "DUPLICATE_PROFILE_URL",
                        "official_profile_url": profile_url,
                        "indices": [seen_profile_urls[profile_url], idx],
                    }
                )
            else:
                seen_profile_urls[profile_url] = idx

        if errors:
            validation_failures.append(
                {
                    "index": idx,
                    "full_name": rec.get("full_name"),
                    "errors": errors,
                }
            )
        else:
            valid_records.append(rec)

    # Flag similar faculty names for manual review (never auto-merge).
    for i in range(len(records)):
        name_i = records[i].get("full_name")
        if not name_i:
            continue
        key_i = _name_similarity_key(name_i)
        for j in range(i + 1, len(records)):
            name_j = records[j].get("full_name")
            if not name_j:
                continue
            key_j = _name_similarity_key(name_j)
            ratio = SequenceMatcher(None, key_i, key_j).ratio()
            if ratio >= 0.85:
                manual_review_flags.append(
                    {
                        "type": "SIMILAR_NAME",
                        "indices": [i, j],
                        "names": [name_i, name_j],
                        "similarity": round(ratio, 3),
                        "message": "Potential duplicate or name variant; manual review required.",
                    }
                )

    return {
        "valid_records": valid_records,
        "records_with_missing_fields": records_with_missing,
        "duplicate_warnings": duplicate_warnings,
        "validation_failures": validation_failures,
        "manual_review_flags": manual_review_flags,
    }
