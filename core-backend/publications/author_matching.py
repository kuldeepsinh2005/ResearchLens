"""Shared Phase 5 author identification and cross-department faculty matching."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from rest_framework.exceptions import ValidationError as DrfValidationError

from faculty.identifiers import normalize_openalex_id, normalize_orcid
from faculty.models import FacultyProfile

from .nlp_client import suggest_author_matches

_PREFIX_RE = re.compile(r"^(?:professor|dr|prof|mr|mrs|ms|miss|shri|smt|er)\.?(?:\s+|$)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^\w\s]")


def normalize_person_name(name: str | None) -> str:
    """Normalize a person name for comparison while preserving initials and meaningful parts."""
    if not isinstance(name, str) or not name.strip():
        return ""

    decomposed = unicodedata.normalize("NFKD", name)
    ascii_ish = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    text = _WHITESPACE_RE.sub(" ", ascii_ish).strip()

    # Strip leading academic/honorific prefixes repeatedly (e.g., "Prof. Dr. Name")
    while True:
        match = _PREFIX_RE.match(text)
        if not match:
            break
        text = text[match.end() :].strip()

    # Handle "Surname, Given Middle" ordering
    if "," in text:
        parts = [p.strip() for p in text.split(",", 1)]
        if parts[0] and parts[1]:
            text = f"{parts[1]} {parts[0]}"
            while True:
                match = _PREFIX_RE.match(text)
                if not match:
                    break
                text = text[match.end() :].strip()

    lowercased = text.lower()
    no_punct = _NON_ALNUM_SPACE_RE.sub(" ", lowercased).replace("_", " ")
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def author_names_match_for_slot(name_a: str | None, name_b: str | None) -> bool:
    """Return True when two author names match for slot linking without risking false merges.

    Strips honorifics, punctuation, and extra whitespace via normalize_person_name(), and treats
    standalone single-character middle initials as optional when omitted on one side.
    Rejects differing first names, differing surnames, conflicting middle initials, or single-letter
    first-initial abbreviations unless both normalized names match identically.
    """
    norm_a = normalize_person_name(name_a)
    norm_b = normalize_person_name(name_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    tokens_a = norm_a.split()
    tokens_b = norm_b.split()
    if len(tokens_a) < 2 or len(tokens_b) < 2:
        return False

    if tokens_a[0] != tokens_b[0] or len(tokens_a[0]) <= 1:
        return False
    if tokens_a[-1] != tokens_b[-1] or len(tokens_a[-1]) <= 1:
        return False

    mid_a = tokens_a[1:-1]
    mid_b = tokens_b[1:-1]
    if not all(len(tok) == 1 for tok in mid_a) or not all(len(tok) == 1 for tok in mid_b):
        return False
    if mid_a and mid_b and mid_a != mid_b:
        return False

    return True


def _serialize_faculty_candidate(profile: FacultyProfile) -> dict[str, Any]:
    return {
        "faculty_profile_id": str(profile.id),
        "full_name": profile.full_name,
        "department_id": str(profile.department_id),
        "department_code": profile.department.code,
        "department_name": profile.department.name,
    }


def _tokens_compatible_variant(norm_author: str, norm_faculty: str) -> bool:
    """Check whether two normalized names are compatible initial/middle-name variants or >= 0.85 similar."""
    if not norm_author or not norm_faculty:
        return False

    if SequenceMatcher(None, norm_author, norm_faculty).ratio() >= 0.85:
        return True

    a_tokens = norm_author.split()
    f_tokens = norm_faculty.split()
    if len(a_tokens) < 2 or len(f_tokens) < 2:
        return False

    # Require identical surname (last token) for initial/middle-name variant matching
    if a_tokens[-1] != f_tokens[-1]:
        return False

    # Missing middle name: first + last match
    if a_tokens[0] == f_tokens[0]:
        return True

    # Initial compatibility: e.g. "b s bhatt" vs "brijesh s bhatt" or "b bhatt" vs "brijesh bhatt"
    a_given = a_tokens[:-1]
    f_given = f_tokens[:-1]
    shorter, longer = (a_given, f_given) if len(a_given) <= len(f_given) else (f_given, a_given)
    if shorter and shorter[0][0] == longer[0][0] and (len(shorter[0]) == 1 or len(longer[0]) == 1):
        # If both have middle tokens, verify middle initials/tokens also agree
        if len(shorter) == 1:
            return True
        if len(shorter) == len(longer):
            return all(
                s == l or ((len(s) == 1 or len(l) == 1) and s[0] == l[0])
                for s, l in zip(shorter, longer)
            )

    return False


def get_active_faculty_profiles() -> list[FacultyProfile]:
    """Load all active faculty profiles across all active departments."""
    return list(
        FacultyProfile.objects.filter(
            is_active=True,
            user__is_active=True,
            department__is_active=True,
        )
        .select_related("department")
        .order_by("full_name", "id")
    )


def match_authors_to_faculty(
    authors: list[dict[str, Any]],
    *,
    faculty_profiles: list[FacultyProfile] | None = None,
    verified_orcids: set[str] | None = None,
    verified_openalex_ids: set[str] | None = None,
    use_nlp_assistance: bool = True,
) -> list[dict[str, Any]]:
    """Match publication authors against active DDU faculty profiles using the 5-level hierarchy.

    Stored `FacultyProfile.orcid` and `FacultyProfile.openalex_id` are not treated as verified
    unless their normalized uppercase value is included in `verified_orcids` or
    `verified_openalex_ids`.
    """
    profiles = faculty_profiles if faculty_profiles is not None else get_active_faculty_profiles()
    verified_orcid_set = {v.strip().upper() for v in (verified_orcids or set()) if v and v.strip()}
    verified_oa_set = {v.strip().upper() for v in (verified_openalex_ids or set()) if v and v.strip()}

    by_orcid: dict[str, list[FacultyProfile]] = {}
    by_openalex: dict[str, list[FacultyProfile]] = {}
    by_norm_name: dict[str, list[FacultyProfile]] = {}
    profile_norm_names: list[tuple[FacultyProfile, str]] = []

    for profile in profiles:
        if profile.orcid:
            by_orcid.setdefault(profile.orcid.upper(), []).append(profile)
        if profile.openalex_id:
            by_openalex.setdefault(profile.openalex_id.upper(), []).append(profile)
        p_norm = normalize_person_name(profile.full_name)
        if p_norm:
            by_norm_name.setdefault(p_norm, []).append(profile)
        profile_norm_names.append((profile, p_norm))

    results: list[dict[str, Any]] = []
    nlp_calls_used = 0
    for idx, author in enumerate(authors, start=1):
        raw_name = (author.get("name") or author.get("author_name") or "").strip()
        norm_name = normalize_person_name(raw_name)
        pos = author.get("author_position", idx)

        raw_orcid = author.get("author_orcid")
        norm_orcid_val: str | None = None
        if isinstance(raw_orcid, str) and raw_orcid.strip():
            try:
                norm_orcid_val = normalize_orcid(raw_orcid)
            except DrfValidationError:
                norm_orcid_val = None

        raw_oa = author.get("author_openalex_id")
        norm_oa_val: str | None = None
        if isinstance(raw_oa, str) and raw_oa.strip():
            try:
                norm_oa_val = normalize_openalex_id(raw_oa)
            except DrfValidationError:
                norm_oa_val = None

        orcid_matches = by_orcid.get(norm_orcid_val.upper(), []) if norm_orcid_val else []
        oa_matches = by_openalex.get(norm_oa_val.upper(), []) if norm_oa_val else []

        # Conflict check between ORCID and OpenAlex ID signals
        if orcid_matches and oa_matches:
            orcid_ids = {p.id for p in orcid_matches}
            oa_ids = {p.id for p in oa_matches}
            if orcid_ids != oa_ids:
                combined = list({p.id: p for p in (orcid_matches + oa_matches)}.values())
                results.append(
                    {
                        "author_name": raw_name,
                        "normalized_name": norm_name,
                        "author_position": pos,
                        "author_orcid": norm_orcid_val,
                        "author_openalex_id": norm_oa_val,
                        "outcome": "AMBIGUOUS_MATCH",
                        "matched_faculty_profile_id": None,
                        "candidates": [_serialize_faculty_candidate(p) for p in combined],
                        "evidence_type": "CONFLICTING_IDENTIFIERS",
                        "reason": "Author ORCID and OpenAlex ID match different faculty profiles.",
                    }
                )
                continue

        exact_name_matches = by_norm_name.get(norm_name, []) if norm_name else []

        # Level 1: Exact verified ORCID
        if len(orcid_matches) == 1:
            matched = orcid_matches[0]
            if norm_orcid_val and norm_orcid_val.upper() in verified_orcid_set:
                results.append(
                    {
                        "author_name": raw_name,
                        "normalized_name": norm_name,
                        "author_position": pos,
                        "author_orcid": norm_orcid_val,
                        "author_openalex_id": norm_oa_val,
                        "outcome": "CONFIDENT_MATCH",
                        "matched_faculty_profile_id": str(matched.id),
                        "candidates": [_serialize_faculty_candidate(matched)],
                        "evidence_type": "ORCID",
                        "reason": f"Exact verified ORCID match ({norm_orcid_val}).",
                    }
                )
                continue
            if len(exact_name_matches) == 1 and exact_name_matches[0].id == matched.id:
                results.append(
                    {
                        "author_name": raw_name,
                        "normalized_name": norm_name,
                        "author_position": pos,
                        "author_orcid": norm_orcid_val,
                        "author_openalex_id": norm_oa_val,
                        "outcome": "CONFIDENT_MATCH",
                        "matched_faculty_profile_id": str(matched.id),
                        "candidates": [_serialize_faculty_candidate(matched)],
                        "evidence_type": "EXACT_NAME",
                        "reason": f"Unique exact normalized name match for '{matched.full_name}'.",
                    }
                )
                continue
            combined = list({p.id: p for p in ([matched] + exact_name_matches)}.values())
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "AMBIGUOUS_MATCH",
                    "matched_faculty_profile_id": None,
                    "candidates": [_serialize_faculty_candidate(p) for p in combined],
                    "evidence_type": "UNVERIFIED_ORCID",
                    "reason": (
                        "Stored ORCID matches profile, but identifier verification is not "
                        "established; human review required."
                    ),
                }
            )
            continue
        if len(orcid_matches) > 1:
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "AMBIGUOUS_MATCH",
                    "matched_faculty_profile_id": None,
                    "candidates": [_serialize_faculty_candidate(p) for p in orcid_matches],
                    "evidence_type": "ORCID",
                    "reason": "Multiple active faculty profiles share this ORCID.",
                }
            )
            continue

        # Level 2: Exact verified OpenAlex ID
        if len(oa_matches) == 1:
            matched = oa_matches[0]
            if norm_oa_val and norm_oa_val.upper() in verified_oa_set:
                results.append(
                    {
                        "author_name": raw_name,
                        "normalized_name": norm_name,
                        "author_position": pos,
                        "author_orcid": norm_orcid_val,
                        "author_openalex_id": norm_oa_val,
                        "outcome": "CONFIDENT_MATCH",
                        "matched_faculty_profile_id": str(matched.id),
                        "candidates": [_serialize_faculty_candidate(matched)],
                        "evidence_type": "OPENALEX_ID",
                        "reason": f"Exact verified OpenAlex Author ID match ({norm_oa_val}).",
                    }
                )
                continue
            if len(exact_name_matches) == 1 and exact_name_matches[0].id == matched.id:
                results.append(
                    {
                        "author_name": raw_name,
                        "normalized_name": norm_name,
                        "author_position": pos,
                        "author_orcid": norm_orcid_val,
                        "author_openalex_id": norm_oa_val,
                        "outcome": "CONFIDENT_MATCH",
                        "matched_faculty_profile_id": str(matched.id),
                        "candidates": [_serialize_faculty_candidate(matched)],
                        "evidence_type": "EXACT_NAME",
                        "reason": f"Unique exact normalized name match for '{matched.full_name}'.",
                    }
                )
                continue
            combined = list({p.id: p for p in ([matched] + exact_name_matches)}.values())
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "AMBIGUOUS_MATCH",
                    "matched_faculty_profile_id": None,
                    "candidates": [_serialize_faculty_candidate(p) for p in combined],
                    "evidence_type": "UNVERIFIED_OPENALEX_ID",
                    "reason": (
                        "Stored OpenAlex Author ID matches profile, but identifier verification is not "
                        "established; human review required."
                    ),
                }
            )
            continue
        if len(oa_matches) > 1:
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "AMBIGUOUS_MATCH",
                    "matched_faculty_profile_id": None,
                    "candidates": [_serialize_faculty_candidate(p) for p in oa_matches],
                    "evidence_type": "OPENALEX_ID",
                    "reason": "Multiple active faculty profiles share this OpenAlex Author ID.",
                }
            )
            continue

        # Level 3: Exact normalized full name
        if len(exact_name_matches) == 1:
            matched = exact_name_matches[0]
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "CONFIDENT_MATCH",
                    "matched_faculty_profile_id": str(matched.id),
                    "candidates": [_serialize_faculty_candidate(matched)],
                    "evidence_type": "EXACT_NAME",
                    "reason": f"Unique exact normalized name match for '{matched.full_name}'.",
                }
            )
            continue
        if len(exact_name_matches) > 1:
            results.append(
                {
                    "author_name": raw_name,
                    "normalized_name": norm_name,
                    "author_position": pos,
                    "author_orcid": norm_orcid_val,
                    "author_openalex_id": norm_oa_val,
                    "outcome": "AMBIGUOUS_MATCH",
                    "matched_faculty_profile_id": None,
                    "candidates": [_serialize_faculty_candidate(p) for p in exact_name_matches],
                    "evidence_type": "DUPLICATE_EXACT_NAME",
                    "reason": "Multiple active faculty profiles share this normalized full name.",
                }
            )
            continue

        # Level 4: Compatible name variants / high similarity (>= 0.85)
        variant_matches = [
            profile
            for profile, p_norm in profile_norm_names
            if _tokens_compatible_variant(norm_name, p_norm)
        ]
        if variant_matches:
            serialized_variants = [_serialize_faculty_candidate(p) for p in variant_matches]
            entry: dict[str, Any] = {
                "author_name": raw_name,
                "normalized_name": norm_name,
                "author_position": pos,
                "author_orcid": norm_orcid_val,
                "author_openalex_id": norm_oa_val,
                "outcome": "AMBIGUOUS_MATCH",
                "matched_faculty_profile_id": None,
                "candidates": serialized_variants,
                "evidence_type": "NAME_VARIANT",
                "reason": "Compatible name variant or high similarity; human review required.",
            }
            if use_nlp_assistance and nlp_calls_used < 1:
                nlp_calls_used += 1
                nlp_candidates = [
                    {
                        "faculty_profile_id": str(p.id),
                        "full_name": p.full_name,
                        "department_code": p.department.code,
                        "research_interests": p.research_interests,
                    }
                    for p in variant_matches
                ]
                nlp_result = suggest_author_matches(
                    author_name=raw_name,
                    candidates=nlp_candidates,
                )
                if nlp_result.get("available"):
                    entry["nlp_assistance"] = nlp_result
            results.append(entry)
            continue

        # Level 5: No match
        results.append(
            {
                "author_name": raw_name,
                "normalized_name": norm_name,
                "author_position": pos,
                "author_orcid": norm_orcid_val,
                "author_openalex_id": norm_oa_val,
                "outcome": "NO_MATCH",
                "matched_faculty_profile_id": None,
                "candidates": [],
                "evidence_type": "NONE",
                "reason": "No matching active DDU faculty profile found; treated as external author.",
            }
        )

    return results
