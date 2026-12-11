"""Researcher identifier normalization, validation, and external lookup/verification."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
from django.conf import settings
from rest_framework.exceptions import ValidationError

PROVIDER_TIMEOUT_SECONDS = 8.0

_ORCID_RAW_RE = re.compile(r"^(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$", re.I)
_ORCID_COMPACT_RE = re.compile(r"^(\d{15}[\dX])$", re.I)
_OPENALEX_RE = re.compile(r"^(?:https?://openalex\.org/(?:authors/)?)?(A\d+)$", re.I)
_SCHOLAR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,32}$")
_SCHOLAR_HOST_RE = re.compile(
    r"^scholar\.google\.(?:com(?:\.[a-z]{2})?|co\.[a-z]{2}|[a-z]{2,3})$"
)


def validate_orcid_checksum(orcid_digits: str) -> bool:
    """Validate 16-char ORCID string (without hyphens) using ISO 7064 MOD 11-2."""
    total = 0
    for ch in orcid_digits[:15]:
        if not ch.isdigit():
            return False
        total = (total + int(ch)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    expected = "X" if result == 10 else str(result)
    return orcid_digits[15].upper() == expected


def normalize_orcid(value: str | None) -> str | None:
    """Normalize ORCID ID or URL to XXXX-XXXX-XXXX-XXXX and verify checksum."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None

    m = _ORCID_RAW_RE.match(cleaned)
    if m:
        canonical = m.group(1).upper()
        compact = canonical.replace("-", "")
    else:
        m_compact = _ORCID_COMPACT_RE.match(cleaned)
        if not m_compact:
            raise ValidationError("Invalid ORCID format. Expected XXXX-XXXX-XXXX-XXXX or https://orcid.org/URL.")
        compact = m_compact.group(1).upper()
        canonical = f"{compact[0:4]}-{compact[4:8]}-{compact[8:12]}-{compact[12:16]}"

    if not validate_orcid_checksum(compact):
        raise ValidationError("Invalid ORCID checksum.")
    return canonical


def normalize_openalex_id(value: str | None) -> str | None:
    """Normalize OpenAlex author ID or URL to canonical A<digits>."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    m = _OPENALEX_RE.match(cleaned)
    if not m:
        raise ValidationError("Invalid OpenAlex author ID. Expected A<digits> or https://openalex.org/A<digits>.")
    return "A" + m.group(1)[1:]


def normalize_scholar_id(value: str | None) -> str | None:
    """Extract and validate Google Scholar user ID from a raw ID or profile URL."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None

    lowered = cleaned.lower()
    if lowered.startswith(("http://", "https://")) or "://" in cleaned or "/" in cleaned or "?" in cleaned:
        parsed = urlparse(cleaned)
        hostname = (parsed.hostname or "").lower()
        if parsed.scheme.lower() not in ("http", "https") or not _SCHOLAR_HOST_RE.match(hostname):
            raise ValidationError("Google Scholar URL must use an official scholar.google.* host.")
        if parsed.path.rstrip("/") != "/citations":
            raise ValidationError("Google Scholar URL must point to the /citations profile path.")
        qs = parse_qs(parsed.query)
        user_vals = qs.get("user")
        if not user_vals or not user_vals[0].strip():
            raise ValidationError("Google Scholar URL must contain a non-empty 'user' query parameter.")
        candidate = user_vals[0].strip()
    else:
        candidate = cleaned

    if not _SCHOLAR_ID_RE.match(candidate):
        raise ValidationError("Invalid Google Scholar user ID format.")
    return candidate


def _name_similarity(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    clean_a = re.sub(r"\b(dr|prof|mr|mrs|ms)\b\.?", "", a.lower())
    clean_b = re.sub(r"\b(dr|prof|mr|mrs|ms)\b\.?", "", b.lower())
    clean_a = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", clean_a)).strip()
    clean_b = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", clean_b)).strip()
    if not clean_a or not clean_b:
        return 0.0
    return SequenceMatcher(None, clean_a, clean_b).ratio()


def _has_ddu_affiliation(affiliations: list[str]) -> bool:
    for aff in affiliations:
        low = aff.lower()
        if "dharmsinh desai" in low or "ddu" in low.split():
            return True
    return False


def _evaluate_match(
    *,
    faculty_profile,
    external_name: str | None,
    external_affiliations: list[str],
    external_orcid: str | None = None,
    external_openalex_id: str | None = None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    name_score = _name_similarity(faculty_profile.full_name, external_name)
    ddu_aff = _has_ddu_affiliation(external_affiliations)

    if name_score >= 0.85:
        reasons.append(f"Name matches ({name_score:.2f}).")
    elif name_score >= 0.60:
        reasons.append(f"Partial name similarity ({name_score:.2f}).")
    else:
        reasons.append(f"Low name similarity ({name_score:.2f}).")

    if ddu_aff:
        reasons.append("Institutional affiliation mentions DDU.")

    id_corroborated = False
    if external_orcid and faculty_profile.orcid and external_orcid.upper() == faculty_profile.orcid.upper():
        id_corroborated = True
        reasons.append("ORCID matches existing profile.")
    if (
        external_openalex_id
        and faculty_profile.openalex_id
        and external_openalex_id.upper() == faculty_profile.openalex_id.upper()
    ):
        id_corroborated = True
        reasons.append("OpenAlex ID matches existing profile.")

    if name_score >= 0.85 and (ddu_aff or id_corroborated):
        return "VERIFIED_MATCH", reasons
    return "UNCERTAIN_MATCH", reasons


def lookup_openalex_author(openalex_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch public OpenAlex author metadata without modifying the database."""
    mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
    params = {"mailto": mailto} if mailto else {}
    headers = {
        "User-Agent": f"ResearchLens/1.0 (mailto:{mailto})" if mailto else "ResearchLens/1.0",
        "Accept": "application/json",
    }
    url = f"https://api.openalex.org/authors/{openalex_id}"

    try:
        with httpx.Client(timeout=PROVIDER_TIMEOUT_SECONDS, headers=headers) as client:
            resp = client.get(url, params=params)
    except httpx.TimeoutException:
        return None, "OpenAlex author lookup timed out."
    except httpx.HTTPError:
        return None, "OpenAlex author lookup failed due to a network error."

    if resp.status_code == 404:
        return None, None
    if resp.status_code == 429:
        return None, "OpenAlex rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return None, f"OpenAlex returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return None, "OpenAlex returned malformed JSON."

    if not isinstance(payload, dict) or not payload.get("id"):
        return None, "OpenAlex returned an unexpected response structure."

    affiliations: list[str] = []
    for aff in payload.get("affiliations") or []:
        if isinstance(aff, dict):
            inst = aff.get("institution")
            if isinstance(inst, dict) and inst.get("display_name"):
                affiliations.append(str(inst["display_name"]))
    for inst in payload.get("last_known_institutions") or []:
        if isinstance(inst, dict) and inst.get("display_name"):
            affiliations.append(str(inst["display_name"]))

    ids_obj = payload.get("ids") if isinstance(payload.get("ids"), dict) else {}
    raw_orcid = ids_obj.get("orcid") or payload.get("orcid")
    ext_orcid = None
    if isinstance(raw_orcid, str) and raw_orcid.strip():
        try:
            ext_orcid = normalize_orcid(raw_orcid)
        except ValidationError:
            ext_orcid = None

    return {
        "external_name": payload.get("display_name"),
        "external_affiliations": list(dict.fromkeys(affiliations)),
        "external_orcid": ext_orcid,
        "external_openalex_id": openalex_id,
        "external_url": payload.get("id"),
    }, None


def lookup_orcid_person(orcid: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch public ORCID person/record metadata without requiring private credentials."""
    headers = {
        "User-Agent": "ResearchLens/1.0",
        "Accept": "application/json",
    }
    url = f"https://pub.orcid.org/v3.0/{orcid}/record"

    try:
        with httpx.Client(timeout=PROVIDER_TIMEOUT_SECONDS, headers=headers) as client:
            resp = client.get(url)
    except httpx.TimeoutException:
        return None, "ORCID lookup timed out."
    except httpx.HTTPError:
        return None, "ORCID lookup failed due to a network error."

    if resp.status_code == 404:
        return None, None
    if resp.status_code == 429:
        return None, "ORCID rate limit exceeded (HTTP 429)."
    if resp.status_code >= 400:
        return None, f"ORCID returned HTTP {resp.status_code}."

    try:
        payload = resp.json()
    except ValueError:
        return None, "ORCID returned malformed JSON."

    if not isinstance(payload, dict):
        return None, "ORCID returned an unexpected response structure."

    person = payload.get("person") if isinstance(payload.get("person"), dict) else {}
    name_obj = person.get("name") if isinstance(person.get("name"), dict) else {}
    credit_name = (
        (name_obj.get("credit-name") or {}).get("value")
        if isinstance(name_obj.get("credit-name"), dict)
        else None
    )
    given = (
        (name_obj.get("given-names") or {}).get("value")
        if isinstance(name_obj.get("given-names"), dict)
        else None
    )
    family = (
        (name_obj.get("family-name") or {}).get("value")
        if isinstance(name_obj.get("family-name"), dict)
        else None
    )
    external_name = credit_name or " ".join(p for p in (given, family) if p) or None

    affiliations: list[str] = []
    activities = payload.get("activities-summary")
    if isinstance(activities, dict):
        employments = activities.get("employments")
        if isinstance(employments, dict):
            for group in employments.get("affiliation-group") or []:
                if not isinstance(group, dict):
                    continue
                for summary in group.get("summaries") or []:
                    if not isinstance(summary, dict):
                        continue
                    emp = summary.get("employment-summary")
                    if isinstance(emp, dict):
                        org = emp.get("organization")
                        if isinstance(org, dict) and org.get("name"):
                            affiliations.append(str(org["name"]))

    return {
        "external_name": external_name,
        "external_affiliations": list(dict.fromkeys(affiliations)),
        "external_orcid": orcid,
        "external_openalex_id": None,
        "external_url": f"https://orcid.org/{orcid}",
    }, None


def verify_researcher_identifier(
    *,
    faculty_profile,
    provider: str,
    identifier: str,
) -> dict[str, Any]:
    """Compare an external OpenAlex or ORCID profile against a FacultyProfile (read-only)."""
    provider_upper = provider.strip().upper()
    if provider_upper == "OPENALEX":
        norm_id = normalize_openalex_id(identifier)
        external_data, warning = lookup_openalex_author(norm_id)
    elif provider_upper == "ORCID":
        norm_id = normalize_orcid(identifier)
        external_data, warning = lookup_orcid_person(norm_id)
    else:
        raise ValidationError({"provider": "Supported verification providers are OPENALEX and ORCID."})

    if warning:
        return {
            "provider": provider_upper,
            "normalized_identifier": norm_id,
            "status": "LOOKUP_FAILED",
            "warning": warning,
            "comparison": None,
        }

    if external_data is None:
        return {
            "provider": provider_upper,
            "normalized_identifier": norm_id,
            "status": "NOT_FOUND",
            "warning": None,
            "comparison": None,
        }

    match_status, reasons = _evaluate_match(
        faculty_profile=faculty_profile,
        external_name=external_data.get("external_name"),
        external_affiliations=external_data.get("external_affiliations", []),
        external_orcid=external_data.get("external_orcid"),
        external_openalex_id=external_data.get("external_openalex_id"),
    )

    return {
        "provider": provider_upper,
        "normalized_identifier": norm_id,
        "status": match_status,
        "warning": None,
        "comparison": {
            "profile_name": faculty_profile.full_name,
            "profile_department": faculty_profile.department.name,
            "external_name": external_data.get("external_name"),
            "external_affiliations": external_data.get("external_affiliations", []),
            "external_url": external_data.get("external_url"),
            "reasons": reasons,
        },
    }
