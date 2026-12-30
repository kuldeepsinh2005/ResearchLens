"""Permitted Google Scholar BibTeX & structured JSON discovery, matching, and import."""

from __future__ import annotations

import datetime
import hashlib
import html
import json
import logging
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

import bibtexparser
from bibtexparser.bparser import BibTexParser
from django.core import signing
from django.db import IntegrityError, transaction
from django.utils import timezone
from rest_framework.exceptions import APIException, NotFound, ValidationError

from faculty.identifiers import verify_researcher_identifier
from faculty.models import FacultyProfile

from .author_matching import get_active_faculty_profiles, match_authors_to_faculty
from .duplicate_engine import classify_candidate, evaluate_record_pair
from .models import (
    ApprovalStatus,
    EnrichmentRetryState,
    MetadataSource,
    Publication,
    PublicationAuthor,
    VenueType,
)
from .providers import (
    CrossrefClient,
    OpenAlexClient,
    SUPPORTED_ENRICHMENT_PROVIDERS,
    collect_provider_stats,
    compute_provider_retry_cooldown,
    enrichment_http_client,
    search_enrichment_candidates,
)

logger = logging.getLogger(__name__)
from .services import (
    _get_constraint_name,
    _unescape_text_entities,
    normalize_abstract_text,
    normalize_doi,
    normalize_title,
)

MAX_AUTHOR_NAME_LENGTH = 200
MAX_PUBLISHER_LENGTH = 200
MAX_VENUE_NAME_LENGTH = 350
MAX_DOI_LENGTH = 255
MAX_URL_LENGTH = 1000
MAX_NORMALIZED_TITLE_LENGTH = 512

_BIBTEX_VENUE_TYPE_MAP = {
    "article": VenueType.JOURNAL,
    "inproceedings": VenueType.CONFERENCE,
    "conference": VenueType.CONFERENCE,
    "proceedings": VenueType.CONFERENCE,
    "incollection": VenueType.BOOK_CHAPTER,
    "inbook": VenueType.BOOK_CHAPTER,
    "book": VenueType.OTHER,
    "misc": VenueType.OTHER,
}

_WHITESPACE_RE = re.compile(r"\s+")


def _clean_bibtex_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    while len(text) >= 2 and text.startswith("{") and text.endswith("}"):
        depth = 0
        enclosed = True
        for idx, ch in enumerate(text):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and idx < len(text) - 1:
                    enclosed = False
                    break
        if enclosed and depth == 0:
            text = text[1:-1].strip()
        else:
            break
    text = text.replace("{", "").replace("}", "")
    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    return cleaned or None


def _split_bibtex_authors(raw_authors: str) -> list[str]:
    """Split BibTeX author string on 'and' only at brace depth 0."""
    if not isinstance(raw_authors, str) or not raw_authors.strip():
        return []

    parts: list[str] = []
    current: list[str] = []
    depth = 0
    i = 0
    n = len(raw_authors)
    lower = raw_authors.lower()

    while i < n:
        ch = raw_authors[i]
        if ch == "{":
            depth += 1
            current.append(ch)
            i += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
            current.append(ch)
            i += 1
        elif depth == 0 and lower[i : i + 3] == "and":
            prev_ok = i == 0 or raw_authors[i - 1].isspace()
            next_ok = (i + 3 == n) or raw_authors[i + 3].isspace()
            if prev_ok and next_ok:
                part = _clean_bibtex_text("".join(current))
                if part:
                    parts.append(part)
                current = []
                i += 3
                continue
            current.append(ch)
            i += 1
        else:
            current.append(ch)
            i += 1

    tail = _clean_bibtex_text("".join(current))
    if tail:
        parts.append(tail)
    return parts


def _is_valid_url(value: str | None) -> bool:
    if not value:
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _is_valid_uuid(value: Any) -> bool:
    if isinstance(value, uuid.UUID):
        return True
    if not isinstance(value, str):
        return False
    try:
        uuid.UUID(value.strip())
        return True
    except (ValueError, AttributeError):
        return False


def _parse_keywords(raw_keywords: Any) -> list[str]:
    if isinstance(raw_keywords, list):
        return [
            cleaned
            for item in raw_keywords
            if isinstance(item, str) and (cleaned := _WHITESPACE_RE.sub(" ", item).strip())
        ]
    if isinstance(raw_keywords, str):
        tokens = re.split(r"[,;]", raw_keywords)
        return [
            cleaned
            for token in tokens
            if (cleaned := _clean_bibtex_text(token))
        ]
    return []


def _parse_positive_year(raw_year: Any) -> int | None:
    if isinstance(raw_year, bool):
        return None
    if isinstance(raw_year, int):
        return raw_year if raw_year >= 1 else None
    if isinstance(raw_year, str):
        stripped = _clean_bibtex_text(raw_year)
        if stripped and stripped.isdigit():
            val = int(stripped)
            return val if val >= 1 else None
    return None


def _validate_common_field_lengths(
    *,
    title: str | None,
    doi: str | None,
    venue_name: str | None,
    publisher: str | None,
    paper_url: str | None,
    source_url: str,
    authors: list[dict[str, Any]],
    errors: list[str],
) -> None:
    if title and len(normalize_title(title)) > MAX_NORMALIZED_TITLE_LENGTH:
        errors.append(
            f"Normalized title exceeds maximum length of {MAX_NORMALIZED_TITLE_LENGTH} characters."
        )
    if doi and len(doi) > MAX_DOI_LENGTH:
        errors.append(f"doi exceeds maximum length of {MAX_DOI_LENGTH} characters.")
    if venue_name and len(venue_name) > MAX_VENUE_NAME_LENGTH:
        errors.append(
            f"venue_name exceeds maximum length of {MAX_VENUE_NAME_LENGTH} characters."
        )
    if publisher and len(publisher) > MAX_PUBLISHER_LENGTH:
        errors.append(
            f"publisher exceeds maximum length of {MAX_PUBLISHER_LENGTH} characters."
        )
    if paper_url and len(paper_url) > MAX_URL_LENGTH:
        errors.append(
            f"paper_url exceeds maximum length of {MAX_URL_LENGTH} characters."
        )
    if source_url and len(source_url) > MAX_URL_LENGTH:
        errors.append(
            f"source_url exceeds maximum length of {MAX_URL_LENGTH} characters."
        )
    for author in authors:
        if len(author["author_name"]) > MAX_AUTHOR_NAME_LENGTH:
            errors.append(
                f"Author name at position {author['author_position']} exceeds maximum length of {MAX_AUTHOR_NAME_LENGTH} characters."
            )


def parse_bibtex_entries(bibtex_text: str) -> list[dict[str, Any]]:
    """Parse faculty-provided BibTeX into normalized discovery record dicts."""
    if not isinstance(bibtex_text, str) or not bibtex_text.strip():
        return [
            {
                "index": 0,
                "valid": False,
                "errors": ["BibTeX input cannot be empty."],
                "record": None,
            }
        ]

    parser = BibTexParser(common_strings=True, ignore_nonstandard_types=False)
    try:
        db = bibtexparser.loads(bibtex_text, parser=parser)
    except Exception:
        return [
            {
                "index": 0,
                "valid": False,
                "errors": ["Malformed BibTeX input could not be parsed."],
                "record": None,
            }
        ]

    if not db.entries:
        return [
            {
                "index": 0,
                "valid": False,
                "errors": ["No valid BibTeX entries were found in input."],
                "record": None,
            }
        ]

    parsed_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(db.entries):
        errors: list[str] = []
        title = _clean_bibtex_text(entry.get("title"))
        if not title:
            errors.append("Publication title is required.")

        year = _parse_positive_year(entry.get("year"))
        if year is None:
            errors.append("A valid publication_year >= 1 is required.")

        entry_type = str(entry.get("ENTRYTYPE", "misc")).strip().lower()
        venue_type = _BIBTEX_VENUE_TYPE_MAP.get(entry_type, VenueType.OTHER)
        venue_name = _clean_bibtex_text(
            entry.get("journal") or entry.get("booktitle")
        )
        publisher = _clean_bibtex_text(entry.get("publisher"))
        doi = _clean_bibtex_text(entry.get("doi"))
        raw_url = _clean_bibtex_text(entry.get("url"))
        paper_url = raw_url if _is_valid_url(raw_url) else None
        if raw_url and paper_url is None:
            errors.append("Invalid URL format in 'url' field.")

        abstract = normalize_abstract_text(_clean_bibtex_text(entry.get("abstract")))
        keywords = _parse_keywords(entry.get("keywords"))
        author_names = _split_bibtex_authors(entry.get("author", ""))
        authors = [
            {
                "name": name,
                "author_name": name,
                "author_openalex_id": None,
                "author_orcid": None,
                "author_position": pos,
                "faculty_profile_id": None,
            }
            for pos, name in enumerate(author_names, start=1)
        ]
        if not authors:
            errors.append("At least one valid author is required.")

        _validate_common_field_lengths(
            title=title,
            doi=doi,
            venue_name=venue_name,
            publisher=publisher,
            paper_url=paper_url,
            source_url="",
            authors=authors,
            errors=errors,
        )

        record = {
            "title": title,
            "doi": doi,
            "publication_year": year,
            "publication_date": None,
            "venue_name": venue_name,
            "venue_type": venue_type,
            "publisher": publisher,
            "paper_url": paper_url,
            "source_url": "",
            "abstract": abstract,
            "keywords": keywords,
            "metadata_source": MetadataSource.GOOGLE_SCHOLAR,
            "authors": authors,
            "author_position": None,
        }
        parsed_items.append(
            {
                "index": idx,
                "valid": len(errors) == 0,
                "errors": errors,
                "record": record,
            }
        )
    return parsed_items


def parse_structured_records(records: list[Any]) -> list[dict[str, Any]]:
    """Validate and normalize structured JSON discovery records independently."""
    parsed_items: list[dict[str, Any]] = []
    for idx, raw in enumerate(records):
        if not isinstance(raw, dict):
            parsed_items.append(
                {
                    "index": idx,
                    "valid": False,
                    "errors": ["Record must be a JSON object."],
                    "record": None,
                }
            )
            continue

        errors: list[str] = []
        raw_title = raw.get("title")
        title = (
            _WHITESPACE_RE.sub(" ", raw_title).strip()
            if isinstance(raw_title, str)
            else None
        )
        if not title:
            errors.append("Publication title is required.")

        year = _parse_positive_year(raw.get("publication_year"))
        if year is None:
            errors.append("A valid publication_year >= 1 is required.")

        venue_type = raw.get("venue_type")
        if venue_type is not None:
            if not isinstance(venue_type, str) or venue_type not in VenueType.values:
                errors.append(
                    f"venue_type must be one of {list(VenueType.values)}."
                )
                venue_type = None

        venue_name = raw.get("venue_name")
        venue_name = (
            _WHITESPACE_RE.sub(" ", venue_name).strip() or None
            if isinstance(venue_name, str)
            else None
        )
        publisher = raw.get("publisher")
        publisher = (
            _WHITESPACE_RE.sub(" ", publisher).strip() or None
            if isinstance(publisher, str)
            else None
        )
        doi = raw.get("doi")
        doi = doi.strip() or None if isinstance(doi, str) else None

        paper_url = raw.get("paper_url")
        if paper_url is not None and paper_url != "":
            if not isinstance(paper_url, str) or not _is_valid_url(paper_url.strip()):
                errors.append("paper_url must be a valid http(s) URL.")
                paper_url = None
            else:
                paper_url = paper_url.strip()
        else:
            paper_url = None

        source_url = raw.get("source_url")
        if source_url is None or source_url == "":
            source_url = ""
        elif not isinstance(source_url, str) or not _is_valid_url(source_url.strip()):
            errors.append("source_url must be a valid http(s) URL when provided.")
            source_url = ""
        else:
            source_url = source_url.strip()

        abstract = raw.get("abstract")
        abstract = normalize_abstract_text(raw.get("abstract"))
        keywords = _parse_keywords(raw.get("keywords"))

        authors: list[dict[str, Any]] = []
        raw_authors = raw.get("authors")
        if raw_authors is None:
            errors.append("At least one valid author is required.")
        else:
            if not isinstance(raw_authors, list):
                errors.append("authors must be a list.")
            else:
                seen_positions: set[int] = set()
                for pos_idx, author_entry in enumerate(raw_authors, start=1):
                    if isinstance(author_entry, str):
                        name = _WHITESPACE_RE.sub(" ", author_entry).strip()
                        if not name:
                            errors.append(f"Author at index {pos_idx} cannot be blank.")
                        else:
                            authors.append(
                                {
                                    "name": name,
                                    "author_name": name,
                                    "author_openalex_id": None,
                                    "author_orcid": None,
                                    "author_position": pos_idx,
                                    "faculty_profile_id": None,
                                }
                            )
                    elif isinstance(author_entry, dict):
                        a_name = author_entry.get("author_name") or author_entry.get("name")
                        name = (
                            _WHITESPACE_RE.sub(" ", a_name).strip()
                            if isinstance(a_name, str)
                            else ""
                        )
                        a_pos = author_entry.get("author_position", pos_idx)
                        if isinstance(a_pos, bool) or not isinstance(a_pos, int) or a_pos < 1:
                            errors.append("Author author_position must be an integer >= 1.")
                            continue
                        if not name:
                            errors.append(f"Author at position {a_pos} cannot be blank.")
                            continue
                        if a_pos in seen_positions:
                            errors.append("Author positions must not contain duplicates.")
                            continue
                        seen_positions.add(a_pos)
                        fid = author_entry.get("faculty_profile_id")
                        if fid is not None and not _is_valid_uuid(fid):
                            errors.append(
                                f"Invalid UUID syntax for faculty_profile_id at position {a_pos}."
                            )
                        authors.append(
                            {
                                "name": name,
                                "author_name": name,
                                "author_openalex_id": None,
                                "author_orcid": None,
                                "author_position": a_pos,
                                "faculty_profile_id": str(fid).strip() if fid is not None else None,
                            }
                        )
                    else:
                        errors.append("Each author entry must be a string or object.")

                if not authors:
                    errors.append("At least one valid author is required.")
                elif sorted(a["author_position"] for a in authors) != list(
                    range(1, len(authors) + 1)
                ):
                    errors.append("Author positions must be sequential starting from 1.")

        item_author_pos = raw.get("author_position")
        if item_author_pos is not None:
            if (
                isinstance(item_author_pos, bool)
                or not isinstance(item_author_pos, int)
                or item_author_pos < 1
            ):
                errors.append("author_position must be an integer >= 1.")
                item_author_pos = None

        _validate_common_field_lengths(
            title=title,
            doi=doi,
            venue_name=venue_name,
            publisher=publisher,
            paper_url=paper_url,
            source_url=source_url,
            authors=authors,
            errors=errors,
        )

        record = {
            "title": title,
            "doi": doi,
            "publication_year": year,
            "publication_date": None,
            "venue_name": venue_name,
            "venue_type": venue_type,
            "publisher": publisher,
            "paper_url": paper_url,
            "source_url": source_url,
            "abstract": abstract,
            "keywords": keywords,
            "metadata_source": MetadataSource.GOOGLE_SCHOLAR,
            "authors": sorted(authors, key=lambda a: a["author_position"]),
            "author_position": item_author_pos,
        }
        parsed_items.append(
            {
                "index": idx,
                "valid": len(errors) == 0,
                "errors": errors,
                "record": record,
            }
        )
    return parsed_items


def _serialize_candidate(pub: Publication) -> dict[str, Any]:
    return {
        "id": str(pub.id),
        "title": pub.title,
        "doi": pub.doi,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "authors": [
            {
                "author_name": author.author_name,
                "author_position": author.author_position,
            }
            for author in pub.authors.order_by("author_position")
        ],
    }


def _sanitize_scholar_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only Scholar-UI-safe candidate fields and strip internal faculty_profile_id values."""
    sanitized: list[dict[str, Any]] = []
    for cand in candidates or []:
        safe_authors = [
            {
                "author_name": a.get("author_name"),
                "author_position": a.get("author_position"),
            }
            for a in (cand.get("authors") or [])
        ]
        safe_cand: dict[str, Any] = {
            "id": cand.get("id"),
            "title": cand.get("title"),
            "doi": cand.get("doi"),
            "publication_year": cand.get("publication_year"),
            "venue_name": cand.get("venue_name"),
            "authors": safe_authors,
        }
        if "evidence" in cand:
            safe_cand["evidence"] = cand["evidence"]
        sanitized.append(safe_cand)
    return sanitized


def classify_record(parsed_item: dict[str, Any]) -> dict[str, Any]:
    """Classify a parsed discovery item using the centralized duplicate engine (read-only)."""
    if not parsed_item["valid"] or parsed_item["record"] is None:
        return {
            "index": parsed_item["index"],
            "classification": "INVALID",
            "errors": parsed_item["errors"],
            "record": parsed_item["record"],
            "candidate_publication_ids": [],
            "candidates": [],
            "safe_to_reuse": False,
            "requires_review": False,
            "reason": "Invalid discovery record.",
            "evidence": None,
        }

    record = parsed_item["record"]
    dedup = classify_candidate(record)
    return {
        "index": parsed_item["index"],
        "classification": dedup["classification"],
        "errors": [],
        "record": record,
        "candidate_publication_ids": dedup["candidate_publication_ids"],
        "candidates": _sanitize_scholar_candidates(dedup["candidates"]),
        "safe_to_reuse": dedup["safe_to_reuse"],
        "requires_review": dedup["requires_review"],
        "reason": dedup["reason"],
        "evidence": dedup["evidence"],
    }


def preview_discovery_records(parsed_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify all discovery items and compute summary counts without DB writes."""
    active_profiles = get_active_faculty_profiles()
    classified = [classify_record(item) for item in parsed_items]
    for item in classified:
        record = item.get("record")
        if item["classification"] != "INVALID" and isinstance(record, dict):
            item["author_matches"] = match_authors_to_faculty(
                record.get("authors") or [],
                faculty_profiles=active_profiles,
            )
        else:
            item["author_matches"] = []
    summary = {
        "total": len(classified),
        "NEW": sum(1 for item in classified if item["classification"] == "NEW"),
        "EXACT_DOI_MATCH": sum(
            1 for item in classified if item["classification"] == "EXACT_DOI_MATCH"
        ),
        "STRONG_BIBLIOGRAPHIC_MATCH": sum(
            1 for item in classified if item["classification"] == "STRONG_BIBLIOGRAPHIC_MATCH"
        ),
        "FUZZY_DUPLICATE_CANDIDATE": sum(
            1 for item in classified if item["classification"] == "FUZZY_DUPLICATE_CANDIDATE"
        ),
        "INVALID": sum(1 for item in classified if item["classification"] == "INVALID"),
    }
    return {"summary": summary, "items": classified}


def _enrich_candidate_from_crossref(
    candidate: dict[str, Any],
    crossref_client: CrossrefClient,
) -> str | None:
    """Optionally fill missing fields from Crossref by DOI without overwriting OpenAlex values."""
    norm_doi_val = normalize_doi(candidate.get("doi"))
    if not norm_doi_val:
        return None
    needs_enrichment = not all(
        candidate.get(field)
        for field in ("abstract", "venue_name", "publisher", "publication_year")
    )
    if not needs_enrichment:
        return None

    cr_items, cr_warning = crossref_client.search(doi=norm_doi_val)
    if cr_items:
        cr = cr_items[0]
        for field in (
            "abstract",
            "publication_year",
            "publication_date",
            "venue_name",
            "venue_type",
            "publisher",
            "paper_url",
        ):
            if not candidate.get(field) and cr.get(field):
                candidate[field] = cr[field]
        if not candidate.get("keywords") and cr.get("keywords"):
            candidate["keywords"] = list(cr["keywords"])
    return cr_warning


def preview_faculty_works_discovery(
    faculty_profile: FacultyProfile,
    *,
    enrich_incomplete: bool = True,
    current_year_only: bool = False,
) -> dict[str, Any]:
    """Read-only Phase 4/5/6 discovery preview for a faculty member's verified identifiers."""
    from django.utils import timezone

    target_year: int | None = timezone.localdate().year if current_year_only else None

    if not faculty_profile.openalex_id and not faculty_profile.orcid:
        return {
            "status": "IDENTIFIER_REQUIRED",
            "message": (
                "Configure and verify an OpenAlex ID or ORCID on your profile "
                "before running automatic publication discovery."
            ),
            "publication_year_filter": target_year,
            "verified_identifiers": {"openalex_id": None, "orcid": None},
            "summary": {
                "total": 0,
                "NEW": 0,
                "EXACT_DOI_MATCH": 0,
                "STRONG_BIBLIOGRAPHIC_MATCH": 0,
                "FUZZY_DUPLICATE_CANDIDATE": 0,
            },
            "candidates": [],
            "warnings": [],
        }

    verified_oa_id: str | None = None
    verified_orcid: str | None = None
    warnings: list[dict[str, str]] = []

    if faculty_profile.openalex_id:
        oa_check = verify_researcher_identifier(
            faculty_profile=faculty_profile,
            provider="OPENALEX",
            identifier=faculty_profile.openalex_id,
        )
        if oa_check["status"] == "VERIFIED_MATCH":
            verified_oa_id = oa_check["normalized_identifier"]
        elif oa_check["status"] == "LOOKUP_FAILED":
            warnings.append(
                {
                    "provider": MetadataSource.OPENALEX,
                    "message": oa_check.get("warning") or "OpenAlex identifier verification failed.",
                }
            )
        else:
            warnings.append(
                {
                    "provider": MetadataSource.OPENALEX,
                    "message": (
                        f"Configured OpenAlex ID '{oa_check['normalized_identifier']}' "
                        f"is not verified ({oa_check['status']})."
                    ),
                }
            )

    if faculty_profile.orcid:
        orcid_check = verify_researcher_identifier(
            faculty_profile=faculty_profile,
            provider="ORCID",
            identifier=faculty_profile.orcid,
        )
        if orcid_check["status"] == "VERIFIED_MATCH":
            verified_orcid = orcid_check["normalized_identifier"]
        elif orcid_check["status"] == "LOOKUP_FAILED":
            warnings.append(
                {
                    "provider": "ORCID",
                    "message": orcid_check.get("warning") or "ORCID verification failed.",
                }
            )
        else:
            warnings.append(
                {
                    "provider": "ORCID",
                    "message": (
                        f"Configured ORCID '{orcid_check['normalized_identifier']}' "
                        f"is not verified ({orcid_check['status']})."
                    ),
                }
            )

    if not verified_oa_id and not verified_orcid:
        return {
            "status": "UNVERIFIED_IDENTIFIERS",
            "message": (
                "No configured OpenAlex ID or ORCID could be verified as a match for your profile. "
                "Verify your researcher identifiers before running automatic discovery."
            ),
            "verified_identifiers": {"openalex_id": None, "orcid": None},
            "summary": {
                "total": 0,
                "NEW": 0,
                "EXACT_DOI_MATCH": 0,
                "STRONG_BIBLIOGRAPHIC_MATCH": 0,
                "FUZZY_DUPLICATE_CANDIDATE": 0,
            },
            "candidates": [],
            "warnings": warnings,
        }

    oa_client = OpenAlexClient()
    works_result = oa_client.fetch_author_works(
        openalex_id=verified_oa_id,
        orcid=verified_orcid,
        publication_year=target_year,
    )
    for msg in works_result["warnings"]:
        warnings.append({"provider": MetadataSource.OPENALEX, "message": msg})

    candidates = works_result["candidates"]
    if target_year is not None:
        candidates = [
            c for c in candidates if c.get("publication_year") == target_year
        ]
    if enrich_incomplete and candidates:
        crossref_client = CrossrefClient()
        enriched_count = 0
        for candidate in candidates:
            if enriched_count >= 5:
                break
            if normalize_doi(candidate.get("doi")) and not all(
                candidate.get(f) for f in ("abstract", "venue_name", "publisher", "publication_year")
            ):
                cr_warn = _enrich_candidate_from_crossref(candidate, crossref_client)
                enriched_count += 1
                if cr_warn:
                    warnings.append({"provider": MetadataSource.CROSSREF, "message": cr_warn})
        if target_year is not None:
            candidates = [
                c for c in candidates if c.get("publication_year") == target_year
            ]

    active_profiles = get_active_faculty_profiles()

    verified_orcid_set = {verified_orcid.upper()} if verified_orcid else set()
    verified_oa_set = {verified_oa_id.upper()} if verified_oa_id else set()

    review_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        author_matches = match_authors_to_faculty(
            candidate.get("authors") or [],
            faculty_profiles=active_profiles,
            verified_orcids=verified_orcid_set,
            verified_openalex_ids=verified_oa_set,
        )
        dedup = classify_candidate(candidate)
        has_ambiguous_author = any(
            m["outcome"] == "AMBIGUOUS_MATCH" for m in author_matches
        )
        review_candidates.append(
            {
                "candidate": candidate,
                "author_matches": author_matches,
                "deduplication": dedup,
                "requires_confirmation": bool(dedup["requires_review"] or has_ambiguous_author),
            }
        )

    summary = {
        "total": len(review_candidates),
        "NEW": sum(
            1 for c in review_candidates if c["deduplication"]["classification"] == "NEW"
        ),
        "EXACT_DOI_MATCH": sum(
            1
            for c in review_candidates
            if c["deduplication"]["classification"] == "EXACT_DOI_MATCH"
        ),
        "STRONG_BIBLIOGRAPHIC_MATCH": sum(
            1
            for c in review_candidates
            if c["deduplication"]["classification"] == "STRONG_BIBLIOGRAPHIC_MATCH"
        ),
        "FUZZY_DUPLICATE_CANDIDATE": sum(
            1
            for c in review_candidates
            if c["deduplication"]["classification"] == "FUZZY_DUPLICATE_CANDIDATE"
        ),
    }

    return {
        "status": works_result["status"],
        "message": None,
        "publication_year_filter": target_year,
        "verified_identifiers": {
            "openalex_id": verified_oa_id,
            "orcid": verified_orcid,
        },
        "summary": summary,
        "candidates": review_candidates,
        "warnings": warnings,
    }


def _resolve_importer_position(
    *,
    idx_key: str,
    record: dict[str, Any],
    faculty_profile: FacultyProfile,
    author_positions: dict[str, int],
) -> int | None:
    """Resolve explicit author position for the importing faculty member or raise ValidationError."""
    map_pos = author_positions.get(idx_key)
    item_pos = record.get("author_position")
    author_entry_positions = [
        a["author_position"]
        for a in record["authors"]
        if a.get("faculty_profile_id") is not None
        and str(a["faculty_profile_id"]) == str(faculty_profile.id)
    ]

    if len(author_entry_positions) > 1:
        raise ValidationError(
            "Duplicate faculty_profile_id for importing faculty member in author list."
        )

    explicit_positions = [
        pos for pos in (map_pos, item_pos, *author_entry_positions) if pos is not None
    ]
    distinct = set(explicit_positions)
    if len(distinct) > 1:
        raise ValidationError(
            "Conflicting author_position confirmations for importing faculty member."
        )
    if len(distinct) == 1:
        return explicit_positions[0]
    return None


def _prevalidate_import_request(
    *,
    classified_items: list[dict[str, Any]],
    confirmed_matches: dict[str, str],
    confirmed_new_indices: list[int],
    author_positions: dict[str, int],
) -> None:
    """Validate request-wide confirmation maps and UUID syntax before any DB writes."""
    total_items = len(classified_items)

    for idx_key in confirmed_matches:
        idx_int = int(idx_key)
        if idx_int < 0 or idx_int >= total_items:
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Item index {idx_key} is out of range for batch of size {total_items}."
                    )
                }
            )

    confirmed_new_keys: set[str] = set()
    for idx_int in confirmed_new_indices:
        if idx_int < 0 or idx_int >= total_items:
            raise ValidationError(
                {
                    "confirmed_new_indices": (
                        f"Item index {idx_int} is out of range for batch of size {total_items}."
                    )
                }
            )
        confirmed_new_keys.add(str(idx_int))

    overlap = sorted(set(confirmed_matches.keys()) & confirmed_new_keys)
    if overlap:
        raise ValidationError(
            {
                "confirmed_new_indices": (
                    "An item index cannot appear in both confirmed_matches and "
                    f"confirmed_new_indices: {', '.join(overlap)}."
                )
            }
        )

    for idx_int in confirmed_new_indices:
        classified = classified_items[idx_int]
        if (
            classified["classification"] == "EXACT_DOI_MATCH"
            and classified.get("requires_review")
        ):
            raise ValidationError(
                {
                    "confirmed_new_indices": (
                        f"Item {idx_int} matches an existing DOI with metadata discrepancies "
                        "and cannot be imported as a new publication."
                    )
                }
            )
        if classified["classification"] != "FUZZY_DUPLICATE_CANDIDATE":
            raise ValidationError(
                {
                    "confirmed_new_indices": (
                        f"Item {idx_int} is not a FUZZY_DUPLICATE_CANDIDATE and cannot use confirmed_new_indices."
                    )
                }
            )

    for idx_key in author_positions:
        idx_int = int(idx_key)
        if idx_int < 0 or idx_int >= total_items:
            raise ValidationError(
                {
                    "author_positions": (
                        f"Item index {idx_key} is out of range for batch of size {total_items}."
                    )
                }
            )

    for idx_key, selected_candidate_id in confirmed_matches.items():
        classified = classified_items[int(idx_key)]
        if (
            classified["classification"] == "EXACT_DOI_MATCH"
            and classified.get("requires_review")
        ):
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Item {idx_key} matches an existing DOI with metadata discrepancies "
                        "and cannot be reused via confirmed_matches."
                    )
                }
            )
        if classified["classification"] != "FUZZY_DUPLICATE_CANDIDATE":
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Item {idx_key} is not a FUZZY_DUPLICATE_CANDIDATE and cannot use confirmed_matches."
                    )
                }
            )
        if str(selected_candidate_id) not in classified["candidate_publication_ids"]:
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Selected publication {selected_candidate_id} is not a valid matching candidate for item {idx_key}."
                    )
                }
            )

    # Validate UUID syntax and existence of all explicitly supplied faculty_profile_id values request-wide.
    referenced_faculty_ids: set[str] = set()
    for item in classified_items:
        record = item.get("record")
        if not record:
            continue
        for author in record.get("authors", []):
            fid = author.get("faculty_profile_id")
            if fid is not None:
                if not _is_valid_uuid(fid):
                    raise ValidationError(
                        {
                            "records": (
                                f"Invalid UUID syntax for faculty_profile_id '{fid}' in item {item['index']}."
                            )
                        }
                    )
                referenced_faculty_ids.add(str(uuid.UUID(str(fid).strip())))

    if referenced_faculty_ids:
        existing_faculty_ids = {
            str(fid)
            for fid in FacultyProfile.objects.filter(
                id__in=referenced_faculty_ids
            ).values_list("id", flat=True)
        }
        missing_faculty_ids = sorted(referenced_faculty_ids - existing_faculty_ids)
        if missing_faculty_ids:
            raise ValidationError(
                {
                    "records": (
                        "Referenced faculty_profile_id values do not exist: "
                        + ", ".join(missing_faculty_ids)
                    )
                }
            )


def _format_validation_error(exc: ValidationError) -> list[str]:
    detail = exc.detail
    if isinstance(detail, list):
        return [str(item) for item in detail]
    if isinstance(detail, dict):
        messages: list[str] = []
        for val in detail.values():
            if isinstance(val, list):
                messages.extend(str(item) for item in val)
            else:
                messages.append(str(val))
        return messages
    return [str(detail)]


def _reuse_publication_preserving_state(
    *,
    pub: Publication,
    faculty_profile: FacultyProfile,
    confirmed_pos: int | None,
    reused_action: str,
) -> dict[str, Any]:
    """Reuse an existing canonical publication without altering metadata or existing state."""
    from .ingestion import _link_or_preserve_faculty_on_reused_pub

    existing_assoc = (
        PublicationAuthor.objects.select_for_update()
        .filter(publication=pub, faculty=faculty_profile)
        .first()
    )
    if existing_assoc is not None:
        return {
            "action": "PRESERVED_EXISTING_ASSOCIATION",
            "publication_id": str(pub.id),
            "association_id": str(existing_assoc.id),
            "approval_status": existing_assoc.approval_status,
            "is_removed": existing_assoc.is_removed,
            "errors": [],
        }

    if confirmed_pos is None:
        return {
            "action": "SKIPPED",
            "publication_id": str(pub.id),
            "reason": "Author position confirmation is required to create your PENDING association.",
            "errors": [],
        }

    try:
        linked, created = _link_or_preserve_faculty_on_reused_pub(
            publication=pub,
            faculty_profile=faculty_profile,
            author_position=confirmed_pos,
            new_approval_status=ApprovalStatus.PENDING,
        )
    except ValidationError as exc:
        detail = exc.detail
        if isinstance(detail, dict) and "author_position" in detail:
            raise ValidationError({"author_positions": detail["author_position"]}) from exc
        raise

    if not created:
        return {
            "action": "PRESERVED_EXISTING_ASSOCIATION",
            "publication_id": str(pub.id),
            "association_id": str(linked.id),
            "approval_status": linked.approval_status,
            "is_removed": linked.is_removed,
            "errors": [],
        }

    return {
        "action": reused_action,
        "publication_id": str(pub.id),
        "association_id": str(linked.id),
        "approval_status": linked.approval_status,
        "is_removed": linked.is_removed,
        "created_pending_count": 1,
        "errors": [],
    }


def import_discovered_records(
    *,
    parsed_items: list[dict[str, Any]],
    faculty_profile: FacultyProfile,
    user,
    confirmed_matches: dict[str, str] | None = None,
    confirmed_new_indices: list[int] | None = None,
    author_positions: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Import discovery items with request-wide pre-validation and per-record transactions."""
    confirmed_matches = confirmed_matches or {}
    confirmed_new_indices = confirmed_new_indices or []
    author_positions = author_positions or {}

    classified_items = [classify_record(item) for item in parsed_items]
    _prevalidate_import_request(
        classified_items=classified_items,
        confirmed_matches=confirmed_matches,
        confirmed_new_indices=confirmed_new_indices,
        author_positions=author_positions,
    )
    confirmed_new_set = {int(i) for i in confirmed_new_indices}

    results: list[dict[str, Any]] = []
    counts = {
        "created_publications": 0,
        "reused_publications": 0,
        "created_pending_associations": 0,
        "preserved_existing_associations": 0,
        "skipped_unconfirmed_candidates": 0,
        "errors": 0,
    }

    for classified in classified_items:
        idx = classified["index"]
        idx_key = str(idx)
        classification = classified["classification"]

        if classification == "INVALID":
            counts["errors"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": "INVALID",
                    "action": "ERROR",
                    "errors": classified["errors"],
                }
            )
            continue

        record = classified["record"]
        selected_candidate_id = confirmed_matches.get(idx_key)
        is_confirmed_new = idx in confirmed_new_set

        if (
            classification == "EXACT_DOI_MATCH"
            and classified.get("requires_review")
        ):
            counts["skipped_unconfirmed_candidates"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": classification,
                    "action": "CONFIRMATION_REQUIRED",
                    "safe_to_reuse": False,
                    "requires_review": True,
                    "candidate_publication_ids": classified["candidate_publication_ids"],
                    "candidates": classified["candidates"],
                    "evidence": classified.get("evidence"),
                    "warnings": [classified["reason"]],
                    "reason": classified["reason"],
                }
            )
            continue

        if (
            classification == "FUZZY_DUPLICATE_CANDIDATE"
            and selected_candidate_id is None
            and not is_confirmed_new
        ):
            counts["skipped_unconfirmed_candidates"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": classification,
                    "action": "SKIPPED",
                    "safe_to_reuse": False,
                    "requires_review": True,
                    "candidate_publication_ids": classified["candidate_publication_ids"],
                    "candidates": classified["candidates"],
                    "evidence": classified.get("evidence"),
                    "reason": (
                        "Confirmation required: select one candidate in confirmed_matches "
                        "or confirm as a new publication in confirmed_new_indices."
                    ),
                }
            )
            continue

        try:
            confirmed_pos = _resolve_importer_position(
                idx_key=idx_key,
                record=record,
                faculty_profile=faculty_profile,
                author_positions=author_positions,
            )
        except ValidationError as exc:
            counts["errors"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": classification,
                    "action": "ERROR",
                    "errors": _format_validation_error(exc),
                }
            )
            continue

        if classification == "NEW" or (
            classification == "FUZZY_DUPLICATE_CANDIDATE" and is_confirmed_new
        ):
            authors = record["authors"]
            if confirmed_pos is None:
                counts["skipped_unconfirmed_candidates"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "SKIPPED",
                        "reason": "Author position confirmation is required to identify your authorship.",
                    }
                )
                continue

            if confirmed_pos < 1 or confirmed_pos > len(authors):
                counts["errors"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "ERROR",
                        "errors": [
                            f"Selected author_position {confirmed_pos} is out of range for item {idx}."
                        ],
                    }
                )
                continue

            from .ingestion import ingest_publication_candidate

            try:
                outcome = ingest_publication_candidate(
                    candidate=record,
                    actor_faculty=faculty_profile,
                    actor_user=user,
                    ingestion_mode="DISCOVERY_IMPORT",
                    allow_fuzzy_as_new=is_confirmed_new,
                    actor_author_position=confirmed_pos,
                    fill_missing_metadata_on_reuse=True,
                    use_centralized_dedup=True,
                )
            except ValidationError as exc:
                counts["errors"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "ERROR",
                        "errors": _format_validation_error(exc),
                    }
                )
                continue

            if outcome["action"] == "CONFIRMATION_REQUIRED":
                counts["skipped_unconfirmed_candidates"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": outcome.get("classification") or classification,
                        "action": "CONFIRMATION_REQUIRED",
                        "safe_to_reuse": False,
                        "requires_review": True,
                        "candidates": _sanitize_scholar_candidates(outcome.get("candidates") or []),
                        "evidence": outcome.get("evidence"),
                        "warnings": outcome.get("warnings") or [],
                        "reason": (outcome.get("warnings") or ["Review required before import."])[0],
                    }
                )
            elif outcome["action"] == "CREATED":
                counts["created_publications"] += 1
                counts["created_pending_associations"] += len(
                    outcome.get("created_associations") or []
                )
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "CREATED",
                        "publication_id": outcome["publication_id"],
                    }
                )
            else:
                counts["reused_publications"] += 1
                counts["created_pending_associations"] += len(
                    outcome.get("created_associations") or []
                )
                counts["preserved_existing_associations"] += len(
                    outcome.get("preserved_associations") or []
                )
                outcome_class = outcome.get("classification")
                if outcome_class == "EXACT_DOI_MATCH":
                    item_class = "EXACT_DOI_MATCH"
                    item_action = "REUSED_EXACT_DOI"
                elif outcome_class == "STRONG_BIBLIOGRAPHIC_MATCH":
                    item_class = "STRONG_BIBLIOGRAPHIC_MATCH"
                    item_action = "REUSED_STRONG_MATCH"
                else:
                    item_class = outcome_class or classification
                    item_action = outcome.get("action") or "REUSED"
                results.append(
                    {
                        "index": idx,
                        "classification": item_class,
                        "action": item_action,
                        "publication_id": outcome["publication_id"],
                    }
                )
            continue

        # Clean EXACT_DOI_MATCH, STRONG_BIBLIOGRAPHIC_MATCH, or confirmed FUZZY_DUPLICATE_CANDIDATE
        target_pub_id = (
            classified["candidate_publication_ids"][0]
            if classification in ("EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH")
            else str(selected_candidate_id)
        )
        reused_action = (
            "REUSED_EXACT_DOI"
            if classification == "EXACT_DOI_MATCH"
            else (
                "REUSED_STRONG_MATCH"
                if classification == "STRONG_BIBLIOGRAPHIC_MATCH"
                else "REUSED_CONFIRMED_FUZZY"
            )
        )
        if confirmed_pos is None:
            existing_assoc = PublicationAuthor.objects.filter(
                publication_id=target_pub_id,
                faculty=faculty_profile,
            ).first()
            if existing_assoc is not None:
                counts["reused_publications"] += 1
                counts["preserved_existing_associations"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "PRESERVED_EXISTING_ASSOCIATION",
                        "publication_id": str(target_pub_id),
                        "association_id": str(existing_assoc.id),
                        "approval_status": existing_assoc.approval_status,
                        "is_removed": existing_assoc.is_removed,
                        "errors": [],
                    }
                )
            else:
                counts["skipped_unconfirmed_candidates"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "SKIPPED",
                        "publication_id": str(target_pub_id),
                        "reason": "Author position confirmation is required to create your PENDING association.",
                        "errors": [],
                    }
                )
            continue

        from .ingestion import ingest_publication_candidate

        try:
            existing_before = PublicationAuthor.objects.filter(
                publication_id=target_pub_id,
                faculty=faculty_profile,
            ).first()
            outcome = ingest_publication_candidate(
                candidate=record,
                actor_faculty=faculty_profile,
                actor_user=user,
                ingestion_mode="DISCOVERY_IMPORT",
                confirmed_publication_id=(
                    target_pub_id if classification == "FUZZY_DUPLICATE_CANDIDATE" else None
                ),
                actor_author_position=confirmed_pos,
                fill_missing_metadata_on_reuse=True,
                validate_position_against_canonical=True,
                use_centralized_dedup=True,
            )
            if outcome["action"] == "CONFIRMATION_REQUIRED":
                counts["skipped_unconfirmed_candidates"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": outcome.get("classification") or classification,
                        "action": "CONFIRMATION_REQUIRED",
                        "safe_to_reuse": False,
                        "requires_review": True,
                        "candidates": _sanitize_scholar_candidates(outcome.get("candidates") or []),
                        "evidence": outcome.get("evidence"),
                        "warnings": outcome.get("warnings") or [],
                        "reason": (outcome.get("warnings") or ["Review required before reuse."])[0],
                        "errors": [],
                    }
                )
                continue
            actor_link = PublicationAuthor.objects.filter(
                publication_id=outcome["publication_id"],
                faculty=faculty_profile,
            ).first()
            if existing_before is not None:
                counts["reused_publications"] += 1
                counts["preserved_existing_associations"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "PRESERVED_EXISTING_ASSOCIATION",
                        "publication_id": str(outcome["publication_id"]),
                        "association_id": str(actor_link.id) if actor_link else None,
                        "approval_status": actor_link.approval_status if actor_link else None,
                        "is_removed": actor_link.is_removed if actor_link else None,
                        "errors": [],
                    }
                )
            else:
                counts["reused_publications"] += 1
                counts["created_pending_associations"] += len(
                    outcome.get("created_associations") or []
                )
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": reused_action,
                        "publication_id": str(outcome["publication_id"]),
                        "association_id": str(actor_link.id) if actor_link else None,
                        "approval_status": actor_link.approval_status if actor_link else None,
                        "is_removed": actor_link.is_removed if actor_link else None,
                        "created_pending_count": len(outcome.get("created_associations") or []),
                        "errors": [],
                    }
                )
        except ValidationError as exc:
            detail = exc.detail
            if isinstance(detail, dict) and "author_position" in detail:
                err_list = [str(detail["author_position"])]
            else:
                err_list = _format_validation_error(exc)
            counts["errors"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": classification,
                    "action": "ERROR",
                    "errors": err_list,
                }
            )

    return {**counts, "items": results}


def _sanitize_works_candidate(raw_cand: dict[str, Any]) -> dict[str, Any]:
    """Validate candidate schema/lengths and strip any client-supplied faculty_profile_id."""
    if not isinstance(raw_cand, dict):
        raise ValidationError({"candidates": "Each candidate must be an object."})

    raw_title = raw_cand.get("title")
    title = _WHITESPACE_RE.sub(" ", raw_title).strip() if isinstance(raw_title, str) else ""
    if not title:
        raise ValidationError({"title": "title is required."})

    pub_year = raw_cand.get("publication_year")
    if isinstance(pub_year, bool) or not isinstance(pub_year, int) or pub_year < 1:
        raise ValidationError({"publication_year": "publication_year must be an integer >= 1."})

    doi = raw_cand.get("doi")
    if doi is not None:
        if not isinstance(doi, str):
            raise ValidationError({"doi": "doi must be a string."})
        doi = doi.strip() or None

    venue_name = raw_cand.get("venue_name")
    if venue_name is not None:
        if not isinstance(venue_name, str):
            raise ValidationError({"venue_name": "venue_name must be a string."})
        venue_name = _WHITESPACE_RE.sub(" ", venue_name).strip() or None

    venue_type = raw_cand.get("venue_type")
    if venue_type is not None and venue_type not in VenueType.values:
        raise ValidationError({"venue_type": f"Invalid venue_type '{venue_type}'."})

    publisher = raw_cand.get("publisher")
    if publisher is not None:
        if not isinstance(publisher, str):
            raise ValidationError({"publisher": "publisher must be a string."})
        publisher = _WHITESPACE_RE.sub(" ", publisher).strip() or None

    paper_url = raw_cand.get("paper_url")
    if paper_url is not None:
        if not isinstance(paper_url, str):
            raise ValidationError({"paper_url": "paper_url must be a string."})
        paper_url = paper_url.strip() or None
        if paper_url and not _is_valid_url(paper_url):
            raise ValidationError({"paper_url": "Invalid URL format for paper_url."})

    source_url = raw_cand.get("source_url") or ""
    if not isinstance(source_url, str):
        raise ValidationError({"source_url": "source_url must be a string."})
    source_url = source_url.strip()
    if source_url and not _is_valid_url(source_url):
        raise ValidationError({"source_url": "Invalid URL format for source_url."})

    metadata_source = raw_cand.get("metadata_source") or MetadataSource.OPENALEX
    if metadata_source not in MetadataSource.values:
        raise ValidationError({"metadata_source": f"Invalid metadata_source '{metadata_source}'."})

    raw_authors = raw_cand.get("authors")
    if not isinstance(raw_authors, list) or not raw_authors:
        raise ValidationError({"authors": "At least one author is required."})

    sanitized_authors: list[dict[str, Any]] = []
    for idx_a, a in enumerate(raw_authors, start=1):
        if isinstance(a, str):
            a_name = _WHITESPACE_RE.sub(" ", a).strip()
            a_pos = idx_a
            a_oa = None
            a_orcid = None
        elif isinstance(a, dict):
            raw_name = a.get("author_name") or a.get("name")
            a_name = _WHITESPACE_RE.sub(" ", raw_name).strip() if isinstance(raw_name, str) else ""
            a_pos = a.get("author_position", idx_a)
            if isinstance(a_pos, bool) or not isinstance(a_pos, int) or a_pos < 1:
                raise ValidationError({"authors": f"Invalid author_position at index {idx_a}."})
            a_oa = a.get("author_openalex_id")
            a_orcid = a.get("author_orcid")
        else:
            raise ValidationError({"authors": "Each author must be an object or string."})
        if not a_name:
            raise ValidationError({"authors": f"Author name at position {a_pos} cannot be blank."})
        sanitized_authors.append(
            {
                "name": a_name,
                "author_name": a_name,
                "author_position": a_pos,
                "author_openalex_id": a_oa,
                "author_orcid": a_orcid,
                # Never trust client-supplied faculty_profile_id on discovery import
                "faculty_profile_id": None,
            }
        )

    length_errors: list[str] = []
    _validate_common_field_lengths(
        title=title,
        doi=doi,
        venue_name=venue_name,
        publisher=publisher,
        paper_url=paper_url,
        source_url=source_url,
        authors=sanitized_authors,
        errors=length_errors,
    )
    if length_errors:
        raise ValidationError({"candidates": length_errors})

    raw_pub_date = raw_cand.get("publication_date")
    parsed_pub_date: datetime.date | None = None
    if raw_pub_date is not None:
        if isinstance(raw_pub_date, datetime.datetime) or isinstance(raw_pub_date, bool):
            raise ValidationError({"publication_date": "publication_date must be a valid YYYY-MM-DD date."})
        if isinstance(raw_pub_date, datetime.date):
            parsed_pub_date = raw_pub_date
        elif isinstance(raw_pub_date, str):
            cleaned_date = raw_pub_date.strip()
            if cleaned_date:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned_date):
                    raise ValidationError({"publication_date": "publication_date must use YYYY-MM-DD format."})
                try:
                    parsed_pub_date = datetime.date.fromisoformat(cleaned_date)
                except ValueError as exc:
                    raise ValidationError({"publication_date": "publication_date is not a valid calendar date."}) from exc
        else:
            raise ValidationError({"publication_date": "publication_date must be a valid YYYY-MM-DD date."})

    return {
        "title": title,
        "doi": doi,
        "abstract": raw_cand.get("abstract") if isinstance(raw_cand.get("abstract"), str) else None,
        "publication_year": pub_year,
        "publication_date": parsed_pub_date,
        "venue_name": venue_name,
        "venue_type": venue_type,
        "publisher": publisher,
        "keywords": _parse_keywords(raw_cand.get("keywords")),
        "paper_url": paper_url,
        "source_url": source_url,
        "metadata_source": metadata_source,
        "authors": sanitized_authors,
    }


def import_faculty_works_candidates(
    *,
    candidates: list[dict[str, Any]],
    faculty_profile: FacultyProfile,
    user,
    confirmed_matches: dict[str, str] | None = None,
    confirmed_new_indices: list[int] | None = None,
    author_positions: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Import selected Phase 4/9 discovered publication candidates via Phase 7 unified ingestion."""
    from .ingestion import ingest_publication_candidate

    confirmed_matches = confirmed_matches or {}
    confirmed_new_set = set(confirmed_new_indices or [])
    author_positions = author_positions or {}

    # Pre-validate confirmed_matches against server-side deduplication before any DB writes.
    sanitized_by_idx: dict[int, dict[str, Any]] = {}
    pre_errors_by_idx: dict[int, list[str]] = {}
    for idx, raw_cand in enumerate(candidates):
        try:
            sanitized = _sanitize_works_candidate(raw_cand)
            sanitized_by_idx[idx] = sanitized
        except ValidationError as exc:
            pre_errors_by_idx[idx] = _format_validation_error(exc)

    for idx_key, selected_pub_id in confirmed_matches.items():
        idx_int = int(idx_key)
        if idx_int in pre_errors_by_idx:
            raise ValidationError(
                {"confirmed_matches": f"Item {idx_key} has invalid candidate metadata."}
            )
        cand = sanitized_by_idx[idx_int]
        dedup = classify_candidate(cand)
        if dedup["classification"] == "EXACT_DOI_MATCH" and dedup.get("requires_review"):
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Item {idx_key} matches an existing DOI with metadata discrepancies "
                        "and cannot be reused via confirmed_matches."
                    )
                }
            )
        if str(selected_pub_id) not in dedup["candidate_publication_ids"]:
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Selected publication {selected_pub_id} is not a valid matching candidate for item {idx_key}."
                    )
                }
            )
        if not Publication.objects.filter(pk=selected_pub_id).exists():
            raise ValidationError(
                {
                    "confirmed_matches": (
                        f"Selected publication {selected_pub_id} does not exist."
                    )
                }
            )

    results: list[dict[str, Any]] = []
    counts = {
        "created_publications": 0,
        "reused_publications": 0,
        "created_associations": 0,
        "preserved_existing_associations": 0,
        "confirmation_required": 0,
        "errors": 0,
    }

    for idx in range(len(candidates)):
        if idx in pre_errors_by_idx:
            counts["errors"] += 1
            results.append(
                {
                    "index": idx,
                    "action": "ERROR",
                    "errors": pre_errors_by_idx[idx],
                }
            )
            continue

        idx_key = str(idx)
        cand = sanitized_by_idx[idx]
        confirmed_pub_id = confirmed_matches.get(idx_key)
        actor_pos = author_positions.get(idx_key)

        # Revalidate confirmed_matches against current DB state right before write.
        if confirmed_pub_id is not None:
            current_dedup = classify_candidate(cand)
            is_discrepant_doi = (
                current_dedup["classification"] == "EXACT_DOI_MATCH"
                and bool(current_dedup.get("requires_review"))
            )
            if is_discrepant_doi or str(confirmed_pub_id) not in current_dedup["candidate_publication_ids"]:
                counts["confirmation_required"] += 1
                warning_msg = (
                    current_dedup["reason"]
                    if is_discrepant_doi
                    else "Repository state changed since preview; confirmed publication no longer matches this candidate."
                )
                results.append(
                    {
                        "index": idx,
                        "action": "CONFIRMATION_REQUIRED",
                        "classification": current_dedup["classification"],
                        "publication_id": None,
                        "safe_to_reuse": False,
                        "requires_review": True,
                        "requires_confirmation": True,
                        "candidates": current_dedup["candidates"],
                        "evidence": current_dedup.get("evidence"),
                        "created_associations": [],
                        "preserved_associations": [],
                        "ambiguous_authors": [],
                        "external_authors": [],
                        "warnings": [warning_msg],
                    }
                )
                continue

        try:
            outcome = ingest_publication_candidate(
                candidate=cand,
                actor_faculty=faculty_profile,
                actor_user=user,
                ingestion_mode="DISCOVERY_IMPORT",
                confirmed_publication_id=confirmed_pub_id,
                allow_fuzzy_as_new=(idx in confirmed_new_set),
                actor_author_position=actor_pos,
                fill_missing_metadata_on_reuse=True,
                use_centralized_dedup=True,
            )
            action = outcome["action"]
            if action == "CREATED":
                counts["created_publications"] += 1
            elif action == "REUSED":
                counts["reused_publications"] += 1
            elif action == "CONFIRMATION_REQUIRED":
                counts["confirmation_required"] += 1
            counts["created_associations"] += len(outcome.get("created_associations") or [])
            counts["preserved_existing_associations"] += len(
                outcome.get("preserved_associations") or []
            )
            results.append({"index": idx, **outcome})
        except (ValidationError, NotFound) as exc:
            counts["errors"] += 1
            err_msgs = (
                _format_validation_error(exc)
                if isinstance(exc, ValidationError)
                else [str(exc)]
            )
            results.append(
                {
                    "index": idx,
                    "action": "ERROR",
                    "errors": err_msgs,
                }
            )

    return {"summary": counts, "results": results}


_RL_PRESENT_CLASSES = frozenset({"EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH"})
_RL_REVIEW_CLASSES = frozenset({"TITLE_YEAR_CANDIDATE", "FUZZY_DUPLICATE_CANDIDATE"})
_OA_UNAVAILABLE_STATUSES = frozenset({"FAILED", "ERROR", "IDENTIFIER_REQUIRED", "UNVERIFIED_IDENTIFIERS"})
_MISSING_YEAR_ERROR = "A valid publication_year >= 1 is required."


def _is_missing_year_only_for_coverage(item: dict[str, Any]) -> bool:
    """Return True if a Scholar preview item is structurally valid except for missing publication_year."""
    if item.get("classification") != "INVALID":
        return False
    rec = item.get("record")
    if not isinstance(rec, dict):
        return False
    if rec.get("publication_year") is not None:
        return False
    errors = item.get("errors") or []
    if not errors or set(errors) != {_MISSING_YEAR_ERROR}:
        return False
    return bool(normalize_title(rec.get("title")) and rec.get("authors"))


def _single_researchlens_status(classification: str | None) -> str:
    if classification in _RL_PRESENT_CLASSES:
        return "PRESENT"
    if classification in _RL_REVIEW_CLASSES:
        return "NEEDS_REVIEW"
    return "MISSING"


def _combine_researchlens_status(
    scholar_item: dict[str, Any] | None,
    openalex_item: dict[str, Any] | None,
    *,
    scholar_missing_year: bool = False,
    scholar_doi_rl_status: str | None = None,
) -> str:
    statuses: list[str] = []
    if scholar_item is not None:
        if scholar_missing_year:
            statuses.append(scholar_doi_rl_status or "NEEDS_REVIEW")
        else:
            statuses.append(_single_researchlens_status(scholar_item.get("classification")))
    if openalex_item is not None:
        dedup = openalex_item.get("deduplication") or {}
        statuses.append(_single_researchlens_status(dedup.get("classification")))
    if "PRESENT" in statuses:
        return "PRESENT"
    if "NEEDS_REVIEW" in statuses:
        return "NEEDS_REVIEW"
    return "MISSING"


def _extract_title_year_key(record: dict[str, Any] | None) -> tuple[str, int] | None:
    if not isinstance(record, dict):
        return None
    norm_title = normalize_title(record.get("title"))
    year = record.get("publication_year")
    if not norm_title or not isinstance(year, int) or isinstance(year, bool) or year < 1:
        return None
    return (norm_title, year)


def compare_scholar_and_openalex_coverage(
    scholar_preview: dict[str, Any],
    openalex_preview: dict[str, Any],
) -> dict[str, Any]:
    """Read-only one-to-one coverage comparison across Scholar export, OpenAlex, and ResearchLens.

    Matching priority:
      1. Exact normalized DOI (one-to-one; works even if publication_year is missing; duplicate DOI
         keys on either side are flagged ambiguous and kept unmatched).
      2. Exact normalized title + publication year (one-to-one; duplicate keys or conflicting DOIs
         are flagged ambiguous and left unmatched for manual review; never matches on title alone).

    Coverage eligibility vs canonical import eligibility:
      - Scholar records whose ONLY error is a missing publication_year remain eligible for
        coverage comparison (with `missing_year=True` and `year_required_for_import=True`).
      - Existing preview/import validation stays strict so missing-year records cannot be
        silently imported as new canonical publications.

    OpenAlex availability:
      - When OpenAlex status is `ERROR`, `IDENTIFIER_REQUIRED`, or `UNVERIFIED_IDENTIFIERS`,
        coverage is reported as `OPENALEX_UNAVAILABLE` rather than misleading `SCHOLAR_ONLY`.
        Independent ResearchLens status for each Scholar record is preserved.

    ResearchLens status (`PRESENT` / `NEEDS_REVIEW` / `MISSING`) is independent of source coverage
    and counted over unique valid comparison entries (structurally invalid Scholar items are
    excluded from valid coverage and ResearchLens totals).
    """
    scholar_items = list(scholar_preview.get("items") or [])
    openalex_status = openalex_preview.get("status", "OK")
    openalex_available = openalex_status not in _OA_UNAVAILABLE_STATUSES
    openalex_items = list(openalex_preview.get("candidates") or []) if openalex_available else []

    valid_scholar_indices: list[int] = []
    missing_year_scholar_indices: set[int] = set()
    invalid_scholar_indices: list[int] = []
    for s_idx, item in enumerate(scholar_items):
        if _is_missing_year_only_for_coverage(item):
            valid_scholar_indices.append(s_idx)
            missing_year_scholar_indices.add(s_idx)
        elif item.get("classification") == "INVALID" or not isinstance(item.get("record"), dict):
            invalid_scholar_indices.append(s_idx)
        else:
            valid_scholar_indices.append(s_idx)

    s_doi_map: dict[str, list[int]] = {}
    s_dois: dict[int, str | None] = {}
    s_tys: dict[int, tuple[str, int] | None] = {}
    for s_idx in valid_scholar_indices:
        rec = scholar_items[s_idx]["record"]
        d_key = normalize_doi(rec.get("doi"))
        s_dois[s_idx] = d_key
        s_tys[s_idx] = _extract_title_year_key(rec)
        if d_key:
            s_doi_map.setdefault(d_key, []).append(s_idx)

    # For missing-year Scholar records with a DOI, check canonical Publication by exact DOI only.
    missing_year_dois = sorted(
        {
            s_dois[s_idx]
            for s_idx in missing_year_scholar_indices
            if s_dois.get(s_idx)
        }
    )
    existing_rl_dois: set[str] = set()
    if missing_year_dois:
        existing_rl_dois = set(
            Publication.objects.filter(normalized_doi__in=missing_year_dois).values_list(
                "normalized_doi", flat=True
            )
        )

    def _scholar_doi_rl_status(s_idx: int) -> str | None:
        if s_idx not in missing_year_scholar_indices:
            return None
        d_key = s_dois.get(s_idx)
        if not d_key:
            return "NEEDS_REVIEW"
        return "PRESENT" if d_key in existing_rl_dois else "MISSING"

    entries: list[dict[str, Any]] = []

    if not openalex_available:
        # OpenAlex coverage could not be established; never label Scholar items as SCHOLAR_ONLY.
        for s_idx in valid_scholar_indices:
            s_item = scholar_items[s_idx]
            is_missing_year = s_idx in missing_year_scholar_indices
            rl_status = _combine_researchlens_status(
                s_item,
                None,
                scholar_missing_year=is_missing_year,
                scholar_doi_rl_status=_scholar_doi_rl_status(s_idx),
            )
            entries.append(
                {
                    "coverage": "OPENALEX_UNAVAILABLE",
                    "match_classification": None,
                    "match_basis": "NONE",
                    "is_ambiguous": False,
                    "missing_year": is_missing_year,
                    "year_required_for_import": is_missing_year,
                    "researchlens_status": rl_status,
                    "needs_review": bool(is_missing_year or rl_status == "NEEDS_REVIEW"),
                    "match_evidence": None,
                    "scholar_item": s_item,
                    "openalex_item": None,
                }
            )
    else:
        oa_doi_map: dict[str, list[int]] = {}
        oa_dois: dict[int, str | None] = {}
        oa_tys: dict[int, tuple[str, int] | None] = {}
        oa_missing_year: set[int] = set()
        for o_idx, item in enumerate(openalex_items):
            cand = item.get("candidate") or {}
            d_key = normalize_doi(cand.get("doi"))
            oa_dois[o_idx] = d_key
            ty_key = _extract_title_year_key(cand)
            oa_tys[o_idx] = ty_key
            if cand.get("publication_year") is None:
                oa_missing_year.add(o_idx)
            if d_key:
                oa_doi_map.setdefault(d_key, []).append(o_idx)

        matched_s: set[int] = set()
        matched_oa: set[int] = set()
        s_flags: dict[int, tuple[str, bool, dict[str, Any] | None]] = {}
        oa_flags: dict[int, tuple[str, bool, dict[str, Any] | None]] = {}

        # Pass 1: EXACT_DOI_MATCH (strictly one-to-one; works even when year is missing)
        all_dois = sorted(set(s_doi_map.keys()) | set(oa_doi_map.keys()))
        for d_key in all_dois:
            s_list = s_doi_map.get(d_key, [])
            o_list = oa_doi_map.get(d_key, [])
            if len(s_list) == 1 and len(o_list) == 1:
                s_idx = s_list[0]
                o_idx = o_list[0]
                s_item = scholar_items[s_idx]
                o_item = openalex_items[o_idx]
                pair_eval = evaluate_record_pair(
                    s_item["record"], o_item.get("candidate") or {}
                )
                matched_s.add(s_idx)
                matched_oa.add(o_idx)
                s_my = s_idx in missing_year_scholar_indices
                o_my = o_idx in oa_missing_year
                is_missing_year = s_my or o_my
                rl_status = _combine_researchlens_status(
                    s_item,
                    o_item,
                    scholar_missing_year=s_my,
                    scholar_doi_rl_status=_scholar_doi_rl_status(s_idx),
                )
                needs_review = bool(
                    pair_eval["requires_review"]
                    or (s_my and o_my)
                    or rl_status == "NEEDS_REVIEW"
                    or o_item.get("requires_confirmation")
                )
                entries.append(
                    {
                        "coverage": "IN_BOTH",
                        "match_classification": "EXACT_DOI_MATCH",
                        "match_basis": "DOI_EXACT",
                        "is_ambiguous": False,
                        "missing_year": is_missing_year,
                        "year_required_for_import": s_my and o_my,
                        "researchlens_status": rl_status,
                        "needs_review": needs_review,
                        "match_evidence": pair_eval["evidence"],
                        "scholar_item": s_item,
                        "openalex_item": o_item,
                    }
                )
            elif len(s_list) > 1 or len(o_list) > 1:
                for s_idx in s_list:
                    s_flags[s_idx] = ("AMBIGUOUS_DOI", True, None)
                for o_idx in o_list:
                    oa_flags[o_idx] = ("AMBIGUOUS_DOI", True, None)

        # Pre-check duplicate exact (normalized_title, publication_year) keys and DOI conflicts
        s_ty_map: dict[tuple[str, int], list[int]] = {}
        for s_idx in valid_scholar_indices:
            if s_idx in matched_s or s_flags.get(s_idx, ("", False, None))[1]:
                continue
            ty_key = s_tys[s_idx]
            if ty_key is not None:
                s_ty_map.setdefault(ty_key, []).append(s_idx)

        oa_ty_map: dict[tuple[str, int], list[int]] = {}
        for o_idx in range(len(openalex_items)):
            if o_idx in matched_oa or oa_flags.get(o_idx, ("", False, None))[1]:
                continue
            ty_key = oa_tys[o_idx]
            if ty_key is not None:
                oa_ty_map.setdefault(ty_key, []).append(o_idx)

        for ty_key in sorted(set(s_ty_map.keys()) | set(oa_ty_map.keys())):
            s_list = s_ty_map.get(ty_key, [])
            o_list = oa_ty_map.get(ty_key, [])
            if s_list and o_list and (len(s_list) > 1 or len(o_list) > 1):
                for s_idx in s_list:
                    s_flags[s_idx] = ("AMBIGUOUS_TITLE_YEAR", True, None)
                for o_idx in o_list:
                    oa_flags[o_idx] = ("AMBIGUOUS_TITLE_YEAR", True, None)
            elif len(s_list) == 1 and len(o_list) == 1:
                s_idx, o_idx = s_list[0], o_list[0]
                if s_dois[s_idx] and oa_dois[o_idx] and s_dois[s_idx] != oa_dois[o_idx]:
                    conflict_eval = evaluate_record_pair(
                        scholar_items[s_idx]["record"],
                        openalex_items[o_idx].get("candidate") or {},
                    )
                    s_flags[s_idx] = ("AMBIGUOUS_TITLE_YEAR", True, conflict_eval["evidence"])
                    oa_flags[o_idx] = ("AMBIGUOUS_TITLE_YEAR", True, conflict_eval["evidence"])

        # Pass 2: STRONG_BIBLIOGRAPHIC_MATCH via centralized evaluate_record_pair()
        strong_s_hits: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        strong_o_hits: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for s_idx in valid_scholar_indices:
            if s_idx in matched_s or s_flags.get(s_idx, ("", False, None))[1]:
                continue
            s_rec = scholar_items[s_idx]["record"]
            for o_idx in range(len(openalex_items)):
                if o_idx in matched_oa or oa_flags.get(o_idx, ("", False, None))[1]:
                    continue
                pair_eval = evaluate_record_pair(
                    s_rec, openalex_items[o_idx].get("candidate") or {}
                )
                if pair_eval["tier"] == "STRONG_BIBLIOGRAPHIC_MATCH":
                    strong_s_hits.setdefault(s_idx, []).append((o_idx, pair_eval))
                    strong_o_hits.setdefault(o_idx, []).append((s_idx, pair_eval))

        for s_idx, hits in strong_s_hits.items():
            if len(hits) == 1:
                o_idx, pair_eval = hits[0]
                if len(strong_o_hits.get(o_idx, [])) == 1:
                    matched_s.add(s_idx)
                    matched_oa.add(o_idx)
                    s_item = scholar_items[s_idx]
                    o_item = openalex_items[o_idx]
                    rl_status = _combine_researchlens_status(s_item, o_item)
                    needs_review = bool(
                        rl_status == "NEEDS_REVIEW" or o_item.get("requires_confirmation")
                    )
                    entries.append(
                        {
                            "coverage": "IN_BOTH",
                            "match_classification": "STRONG_BIBLIOGRAPHIC_MATCH",
                            "match_basis": "STRONG_BIBLIOGRAPHIC",
                            "is_ambiguous": False,
                            "missing_year": False,
                            "year_required_for_import": False,
                            "researchlens_status": rl_status,
                            "needs_review": needs_review,
                            "match_evidence": pair_eval["evidence"],
                            "scholar_item": s_item,
                            "openalex_item": o_item,
                        }
                    )
                else:
                    s_flags[s_idx] = ("AMBIGUOUS_STRONG_MATCH", True, pair_eval["evidence"])
            else:
                s_flags[s_idx] = ("AMBIGUOUS_STRONG_MATCH", True, hits[0][1]["evidence"])
        for o_idx, hits in strong_o_hits.items():
            if o_idx not in matched_oa and len(hits) >= 1 and o_idx not in oa_flags:
                oa_flags[o_idx] = ("AMBIGUOUS_STRONG_MATCH", True, hits[0][1]["evidence"])

        # Pass 3: Unique unambiguous FUZZY_DUPLICATE_CANDIDATE (kept distinct from IN_BOTH)
        fuzzy_s_hits: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        fuzzy_o_hits: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for s_idx in valid_scholar_indices:
            if s_idx in matched_s or s_flags.get(s_idx, ("", False, None))[1]:
                continue
            s_rec = scholar_items[s_idx]["record"]
            for o_idx in range(len(openalex_items)):
                if o_idx in matched_oa or oa_flags.get(o_idx, ("", False, None))[1]:
                    continue
                pair_eval = evaluate_record_pair(
                    s_rec, openalex_items[o_idx].get("candidate") or {}
                )
                if pair_eval["tier"] == "FUZZY_DUPLICATE_CANDIDATE":
                    fuzzy_s_hits.setdefault(s_idx, []).append((o_idx, pair_eval))
                    fuzzy_o_hits.setdefault(o_idx, []).append((s_idx, pair_eval))

        for s_idx, hits in fuzzy_s_hits.items():
            if len(hits) == 1:
                o_idx, pair_eval = hits[0]
                if len(fuzzy_o_hits.get(o_idx, [])) == 1:
                    matched_s.add(s_idx)
                    matched_oa.add(o_idx)
                    s_item = scholar_items[s_idx]
                    o_item = openalex_items[o_idx]
                    s_my = s_idx in missing_year_scholar_indices
                    o_my = o_idx in oa_missing_year
                    is_missing_year = s_my or o_my
                    rl_status = _combine_researchlens_status(
                        s_item,
                        o_item,
                        scholar_missing_year=s_my,
                        scholar_doi_rl_status=_scholar_doi_rl_status(s_idx),
                    )
                    entries.append(
                        {
                            "coverage": "POSSIBLE_MATCH",
                            "match_classification": "FUZZY_DUPLICATE_CANDIDATE",
                            "match_basis": "FUZZY_CANDIDATE",
                            "is_ambiguous": False,
                            "missing_year": is_missing_year,
                            "year_required_for_import": s_my and o_my,
                            "researchlens_status": rl_status,
                            "needs_review": True,
                            "match_evidence": pair_eval["evidence"],
                            "scholar_item": s_item,
                            "openalex_item": o_item,
                        }
                    )
                else:
                    s_flags[s_idx] = ("AMBIGUOUS_FUZZY_MATCH", True, pair_eval["evidence"])
            else:
                s_flags[s_idx] = ("AMBIGUOUS_FUZZY_MATCH", True, hits[0][1]["evidence"])
        for o_idx, hits in fuzzy_o_hits.items():
            if o_idx not in matched_oa and len(hits) >= 1 and o_idx not in oa_flags:
                oa_flags[o_idx] = ("AMBIGUOUS_FUZZY_MATCH", True, hits[0][1]["evidence"])

        # Diagnostic-only cross-priority conflict check:
        # Inspect remaining unmatched records against already-matched records on the opposite
        # source without altering matched_s, matched_oa, or existing higher-priority matches.
        for s_idx in valid_scholar_indices:
            if s_idx in matched_s or s_flags.get(s_idx, ("", False, None))[1]:
                continue
            s_rec = scholar_items[s_idx]["record"]
            strong_ev = None
            fuzzy_ev = None
            for o_idx in sorted(matched_oa):
                pair_eval = evaluate_record_pair(
                    s_rec, openalex_items[o_idx].get("candidate") or {}
                )
                if pair_eval["tier"] in ("STRONG_BIBLIOGRAPHIC_MATCH", "EXACT_DOI_MATCH"):
                    if strong_ev is None:
                        strong_ev = pair_eval["evidence"]
                elif pair_eval["tier"] == "FUZZY_DUPLICATE_CANDIDATE":
                    if fuzzy_ev is None:
                        fuzzy_ev = pair_eval["evidence"]
            if strong_ev is not None:
                s_flags[s_idx] = ("AMBIGUOUS_STRONG_MATCH", True, strong_ev)
            elif fuzzy_ev is not None:
                s_flags[s_idx] = ("AMBIGUOUS_FUZZY_MATCH", True, fuzzy_ev)

        for o_idx in range(len(openalex_items)):
            if o_idx in matched_oa or oa_flags.get(o_idx, ("", False, None))[1]:
                continue
            oa_cand = openalex_items[o_idx].get("candidate") or {}
            strong_ev = None
            fuzzy_ev = None
            for s_idx in sorted(matched_s):
                pair_eval = evaluate_record_pair(scholar_items[s_idx]["record"], oa_cand)
                if pair_eval["tier"] in ("STRONG_BIBLIOGRAPHIC_MATCH", "EXACT_DOI_MATCH"):
                    if strong_ev is None:
                        strong_ev = pair_eval["evidence"]
                elif pair_eval["tier"] == "FUZZY_DUPLICATE_CANDIDATE":
                    if fuzzy_ev is None:
                        fuzzy_ev = pair_eval["evidence"]
            if strong_ev is not None:
                oa_flags[o_idx] = ("AMBIGUOUS_STRONG_MATCH", True, strong_ev)
            elif fuzzy_ev is not None:
                oa_flags[o_idx] = ("AMBIGUOUS_FUZZY_MATCH", True, fuzzy_ev)

        # Remaining unmatched valid Scholar items
        for s_idx in valid_scholar_indices:
            if s_idx in matched_s:
                continue
            s_item = scholar_items[s_idx]
            match_basis, is_ambiguous, match_ev = s_flags.get(s_idx, ("NONE", False, None))
            is_missing_year = s_idx in missing_year_scholar_indices
            rl_status = _combine_researchlens_status(
                s_item,
                None,
                scholar_missing_year=is_missing_year,
                scholar_doi_rl_status=_scholar_doi_rl_status(s_idx),
            )
            entries.append(
                {
                    "coverage": "SCHOLAR_ONLY",
                    "match_classification": "NEW" if not is_ambiguous else None,
                    "match_basis": match_basis,
                    "is_ambiguous": is_ambiguous,
                    "missing_year": is_missing_year,
                    "year_required_for_import": is_missing_year,
                    "researchlens_status": rl_status,
                    "needs_review": bool(
                        is_ambiguous or is_missing_year or rl_status == "NEEDS_REVIEW"
                    ),
                    "match_evidence": match_ev,
                    "scholar_item": s_item,
                    "openalex_item": None,
                }
            )

        # Remaining unmatched OpenAlex items
        for o_idx, o_item in enumerate(openalex_items):
            if o_idx in matched_oa:
                continue
            match_basis, is_ambiguous, match_ev = oa_flags.get(o_idx, ("NONE", False, None))
            is_missing_year = o_idx in oa_missing_year
            rl_status = _combine_researchlens_status(None, o_item)
            entries.append(
                {
                    "coverage": "OPENALEX_ONLY",
                    "match_classification": "NEW" if not is_ambiguous else None,
                    "match_basis": match_basis,
                    "is_ambiguous": is_ambiguous,
                    "missing_year": is_missing_year,
                    "year_required_for_import": is_missing_year,
                    "researchlens_status": rl_status,
                    "needs_review": bool(
                        is_ambiguous
                        or is_missing_year
                        or rl_status == "NEEDS_REVIEW"
                        or o_item.get("requires_confirmation")
                    ),
                    "match_evidence": match_ev,
                    "scholar_item": None,
                    "openalex_item": o_item,
                }
            )

    # Structurally invalid Scholar entries (reported separately, excluded from valid counts)
    for s_idx in invalid_scholar_indices:
        entries.append(
            {
                "coverage": "INVALID",
                "match_classification": None,
                "match_basis": "NONE",
                "is_ambiguous": False,
                "missing_year": False,
                "year_required_for_import": False,
                "researchlens_status": None,
                "needs_review": False,
                "match_evidence": None,
                "scholar_item": scholar_items[s_idx],
                "openalex_item": None,
            }
        )

    valid_entries = [e for e in entries if e["coverage"] != "INVALID"]
    summary = {
        "scholar_total": len(scholar_items),
        "scholar_valid": len(valid_scholar_indices),
        "scholar_invalid": len(invalid_scholar_indices),
        "openalex_total": len(openalex_items),
        "openalex_available": openalex_available,
        "total_entries": len(valid_entries),
        "in_both": sum(1 for e in valid_entries if e["coverage"] == "IN_BOTH"),
        "possible_matches": sum(
            1 for e in valid_entries if e["coverage"] == "POSSIBLE_MATCH"
        ),
        "ambiguous": sum(1 for e in valid_entries if e["is_ambiguous"]),
        "exact_doi_matches": sum(
            1
            for e in valid_entries
            if e["coverage"] == "IN_BOTH"
            and e["match_classification"] == "EXACT_DOI_MATCH"
        ),
        "strong_matches": sum(
            1
            for e in valid_entries
            if e["coverage"] == "IN_BOTH"
            and e["match_classification"] == "STRONG_BIBLIOGRAPHIC_MATCH"
        ),
        "fuzzy_matches": sum(
            1 for e in valid_entries if e["coverage"] == "POSSIBLE_MATCH"
        ),
        "scholar_only": sum(1 for e in valid_entries if e["coverage"] == "SCHOLAR_ONLY"),
        "openalex_only": sum(1 for e in valid_entries if e["coverage"] == "OPENALEX_ONLY"),
        "openalex_unavailable": sum(
            1 for e in valid_entries if e["coverage"] == "OPENALEX_UNAVAILABLE"
        ),
        "missing_year": sum(1 for e in valid_entries if e["missing_year"]),
        "present_in_researchlens": sum(
            1 for e in valid_entries if e["researchlens_status"] == "PRESENT"
        ),
        "missing_from_researchlens": sum(
            1 for e in valid_entries if e["researchlens_status"] == "MISSING"
        ),
        "researchlens_needs_review": sum(
            1 for e in valid_entries if e["researchlens_status"] == "NEEDS_REVIEW"
        ),
        "needs_review": sum(1 for e in valid_entries if e["needs_review"]),
    }

    return {
        "openalex_status": openalex_status,
        "openalex_available": openalex_available,
        "openalex_message": openalex_preview.get("message"),
        "verified_identifiers": openalex_preview.get(
            "verified_identifiers", {"openalex_id": None, "orcid": None}
        ),
        "warnings": list(openalex_preview.get("warnings") or []),
        "summary": summary,
        "items": entries,
        "scholar_preview": scholar_preview,
        "openalex_preview": openalex_preview,
    }


ENRICHABLE_METADATA_FIELDS = (
    "doi",
    "publication_year",
    "venue_name",
    "publisher",
    "paper_url",
    "source_url",
)

_PLAUSIBLE_ENRICHMENT_TIERS = frozenset(
    {"EXACT_DOI_MATCH", "STRONG_BIBLIOGRAPHIC_MATCH", "FUZZY_DUPLICATE_CANDIDATE"}
)


def _parse_iso_date_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        return datetime.date.fromisoformat(raw[:10]).isoformat()
    except ValueError:
        return None


def _clean_keywords_list(raw_keywords: Any) -> list[str]:
    if not isinstance(raw_keywords, (list, tuple)):
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_keywords:
        if not isinstance(item, str):
            continue
        token = _WHITESPACE_RE.sub(" ", item).strip()
        if not token:
            continue
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(token)
    return cleaned


def _get_missing_enrichment_fields(record: dict[str, Any] | None) -> list[str]:
    """Return genuinely missing or invalid enrichable bibliographic field names."""
    if not isinstance(record, dict):
        return []
    missing: list[str] = []
    if not normalize_abstract_text(record.get("abstract")):
        missing.append("abstract")
    if not normalize_doi(record.get("doi")):
        missing.append("doi")
    if _parse_positive_year(record.get("publication_year")) is None:
        missing.append("publication_year")
    if not _parse_iso_date_str(record.get("publication_date")):
        missing.append("publication_date")
    if not (isinstance(record.get("venue_name"), str) and record["venue_name"].strip()):
        missing.append("venue_name")
    raw_vt = record.get("venue_type")
    if not (isinstance(raw_vt, str) and raw_vt in VenueType.values):
        missing.append("venue_type")
    if not (isinstance(record.get("publisher"), str) and record["publisher"].strip()):
        missing.append("publisher")
    if not _clean_keywords_list(record.get("keywords")):
        missing.append("keywords")
    if not (isinstance(record.get("paper_url"), str) and _is_valid_url(record["paper_url"].strip())):
        missing.append("paper_url")
    if not (isinstance(record.get("source_url"), str) and _is_valid_url(record["source_url"].strip())):
        missing.append("source_url")
    return missing


_MAX_ENRICHMENT_QUERY_AUTHORS = 2
_MAX_ENRICHMENT_QUERY_VENUE_CHARS = 80


def _clean_query_fragment(value: Any) -> str:
    """Decode HTML entities (incl. double-encoded), strip BibTeX braces/escapes, and normalize spaces."""
    if not isinstance(value, str):
        return ""
    text = _unescape_text_entities(value)
    text = text.replace("{", "").replace("}", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text.rstrip(".,;:").strip()


def _truncate_at_word_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped or text[:max_chars].strip()


def _extract_query_authors(record: dict[str, Any], limit: int) -> list[str]:
    authors = record.get("authors") or []
    author_names: list[str] = []
    for entry in authors:
        if isinstance(entry, dict):
            name = _clean_query_fragment(entry.get("author_name") or entry.get("name"))
        elif isinstance(entry, str):
            name = _clean_query_fragment(entry)
        else:
            name = ""
        if name:
            author_names.append(name)
        if len(author_names) >= limit:
            break
    return author_names


def _build_enrichment_query(record: dict[str, Any]) -> str | None:
    """Build a concise title-focused primary bibliographic query without verbose venue text.

    Preserves the title, up to two author names, and optional publication year.
    Long conference/proceedings venue strings are omitted from the primary query so
    title relevance is not diluted in Crossref or OpenAlex full-text search.
    """
    parts: list[str] = []
    title = _clean_query_fragment(record.get("title"))
    if title:
        parts.append(title)
    author_names = _extract_query_authors(record, _MAX_ENRICHMENT_QUERY_AUTHORS)
    if author_names:
        parts.append(" ".join(author_names))
    year = _parse_positive_year(record.get("publication_year"))
    if year is not None:
        parts.append(str(year))
    cleaned = _WHITESPACE_RE.sub(" ", " ".join(parts)).strip()
    return cleaned or None


def _build_provider_queries(record: dict[str, Any]) -> dict[str, str | None]:
    """Build provider-specific primary queries prioritizing title relevance.

    - Crossref (`query.bibliographic`): title + up to 2 authors + optional year.
    - OpenAlex (`search`): concise title + optional year (or 1st author if no year),
      avoiding verbose author/venue strings that dilute full-text ranking.
    """
    title = _clean_query_fragment(record.get("title"))
    year = _parse_positive_year(record.get("publication_year"))
    crossref_query = _build_enrichment_query(record)

    oa_parts: list[str] = []
    if title:
        oa_parts.append(title)
    if year is not None:
        oa_parts.append(str(year))
    else:
        first_author = _extract_query_authors(record, 1)
        if first_author:
            oa_parts.append(first_author[0])
    openalex_query = _WHITESPACE_RE.sub(" ", " ".join(oa_parts)).strip() or None

    return {
        MetadataSource.CROSSREF: crossref_query,
        MetadataSource.OPENALEX: openalex_query,
    }


def _build_fallback_title_query(record: dict[str, Any]) -> str | None:
    """Build a pure title-only fallback query without author, venue, or year constraints."""
    title = _clean_query_fragment(record.get("title"))
    return title or None


def _extract_fillable_fields(
    missing_fields: list[str], candidate: dict[str, Any]
) -> dict[str, Any]:
    """Extract only valid provider values for fields that are missing on the original record."""
    fillable: dict[str, Any] = {}
    for field in missing_fields:
        raw_val = candidate.get(field)
        if field == "abstract":
            cleaned_abs = normalize_abstract_text(raw_val)
            if cleaned_abs:
                fillable["abstract"] = cleaned_abs
        elif field == "doi":
            norm_doi_val = normalize_doi(raw_val)
            if norm_doi_val:
                fillable["doi"] = norm_doi_val
        elif field == "publication_year":
            yr = _parse_positive_year(raw_val)
            if yr is not None:
                fillable["publication_year"] = yr
        elif field == "publication_date":
            iso_date = _parse_iso_date_str(raw_val)
            if iso_date:
                fillable["publication_date"] = iso_date
        elif field == "venue_type":
            if isinstance(raw_val, str) and raw_val in VenueType.values:
                fillable["venue_type"] = raw_val
        elif field == "keywords":
            cleaned_kw = _clean_keywords_list(raw_val)
            if cleaned_kw:
                fillable["keywords"] = cleaned_kw
        elif field in ("venue_name", "publisher"):
            if isinstance(raw_val, str) and raw_val.strip():
                fillable[field] = _WHITESPACE_RE.sub(" ", raw_val).strip()
        elif field in ("paper_url", "source_url"):
            if isinstance(raw_val, str) and _is_valid_url(raw_val.strip()):
                fillable[field] = raw_val.strip()
    return fillable


def _candidate_sort_key(suggestion: dict[str, Any]) -> tuple[int, int, str]:
    tier_rank = {
        "EXACT_DOI_MATCH": 0,
        "STRONG_BIBLIOGRAPHIC_MATCH": 1,
        "FUZZY_DUPLICATE_CANDIDATE": 2,
    }.get(suggestion.get("match_tier"), 3)
    fillable_count = -len(suggestion.get("fillable_fields") or {})
    return (tier_rank, fillable_count, suggestion.get("provider") or "")


def _evaluate_candidates_with_diagnostics(
    record: dict[str, Any],
    missing_fields: list[str],
    raw_candidates: list[dict[str, Any]],
    *,
    search_stage: str = "primary",
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Evaluate provider candidates with existing duplicate-engine rules and safe diagnostics.

    Returns (suggestions, matched_no_fillable_count, diagnostics_by_provider).
    Never logs or returns titles, author names, raw queries, headers, or tokens.
    """
    scholar_year = _parse_positive_year(record.get("publication_year"))
    suggestions: list[dict[str, Any]] = []
    matched_no_fillable = 0
    diag_map: dict[str, dict[str, Any]] = {}

    for cand in raw_candidates:
        prov = cand.get("metadata_source") or "UNKNOWN"
        diag = diag_map.setdefault(
            prov,
            {
                "provider": prov,
                "search_mode": search_stage,
                "returned": 0,
                "evaluated": 0,
                "accepted": 0,
                "rejected": 0,
                "with_fillable_fields": 0,
                "rejection_reasons": {},
            },
        )
        diag["returned"] += 1
        diag["evaluated"] += 1

        pair_eval = evaluate_record_pair(record, cand)
        tier = pair_eval.get("tier")
        evidence = pair_eval.get("evidence") or {}
        if tier not in _PLAUSIBLE_ENRICHMENT_TIERS:
            diag["rejected"] += 1
            reason = (
                "DOI_CONFLICT"
                if evidence.get("doi_match") == "CONFLICT"
                else "TIER_NEW"
            )
            diag["rejection_reasons"][reason] = (
                diag["rejection_reasons"].get(reason, 0) + 1
            )
            continue

        fillable = _extract_fillable_fields(missing_fields, cand)
        if not fillable:
            diag["rejected"] += 1
            matched_no_fillable += 1
            diag["rejection_reasons"]["NO_FILLABLE_FIELDS"] = (
                diag["rejection_reasons"].get("NO_FILLABLE_FIELDS", 0) + 1
            )
            continue

        diag["accepted"] += 1
        diag["with_fillable_fields"] += 1
        cand_year = _parse_positive_year(cand.get("publication_year"))
        has_year_discrepancy = (
            scholar_year is not None
            and cand_year is not None
            and scholar_year != cand_year
        )
        venue_match = evidence.get("venue_match")
        has_venue_conflict = venue_match == "CONFLICT"

        suggestions.append(
            {
                "provider": prov,
                "match_tier": tier,
                "requires_review": bool(pair_eval.get("requires_review")),
                "summary": pair_eval.get("summary") or "",
                "search_stage": search_stage,
                "scholar_year": scholar_year,
                "candidate_year": cand_year,
                "year_diff": evidence.get("year_diff"),
                "has_year_discrepancy": has_year_discrepancy,
                "venue_match": venue_match,
                "has_venue_conflict": has_venue_conflict,
                "candidate": {
                    "title": cand.get("title"),
                    "doi": cand.get("doi"),
                    "abstract": normalize_abstract_text(cand.get("abstract")),
                    "publication_year": cand.get("publication_year"),
                    "publication_date": _parse_iso_date_str(cand.get("publication_date")),
                    "venue_name": cand.get("venue_name"),
                    "venue_type": cand.get("venue_type"),
                    "publisher": cand.get("publisher"),
                    "keywords": _clean_keywords_list(cand.get("keywords")),
                    "paper_url": cand.get("paper_url"),
                    "source_url": cand.get("source_url"),
                    "metadata_source": prov,
                },
                "fillable_fields": fillable,
                "fields_to_fill": sorted(fillable.keys()),
            }
        )

    suggestions.sort(key=_candidate_sort_key)
    return suggestions, matched_no_fillable, list(diag_map.values())


def _build_suggestions_for_record(
    record: dict[str, Any],
    missing_fields: list[str],
    raw_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    suggestions, _matched_no_fillable, _diagnostics = (
        _evaluate_candidates_with_diagnostics(record, missing_fields, raw_candidates)
    )
    return suggestions


def _derive_provider_results_fallback(
    *,
    providers: list[str] | tuple[str, ...],
    warnings: list[dict[str, Any]],
    raw_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Derive structured provider_results when provider_res comes from a legacy mock."""
    warnings_by_provider = {
        w.get("provider"): w.get("message") for w in warnings if isinstance(w, dict)
    }
    has_cand_by_provider = {
        c.get("metadata_source") for c in raw_candidates if isinstance(c, dict)
    }
    derived: list[dict[str, Any]] = []
    for prov in providers:
        if prov in warnings_by_provider:
            msg = str(warnings_by_provider[prov] or "")
            msg_lower = msg.lower()
            if "429" in msg_lower or "rate limit" in msg_lower:
                outcome, retryable = "RATE_LIMITED", True
            elif "timed out" in msg_lower or "timeout" in msg_lower:
                outcome, retryable = "TIMEOUT", True
            elif "http 4" in msg_lower:
                outcome, retryable = "PERMANENT_ERROR", False
            else:
                outcome, retryable = "TRANSIENT_ERROR", True
            derived.append(
                {
                    "provider": prov,
                    "outcome": outcome,
                    "retryable": retryable,
                    "message": msg or None,
                    "status_code": 429 if outcome == "RATE_LIMITED" else None,
                    "retry_after_seconds": None,
                    "retry_deferred": outcome == "RATE_LIMITED",
                    "duration_ms": None,
                }
            )
        elif prov in has_cand_by_provider:
            derived.append(
                {
                    "provider": prov,
                    "outcome": "SUCCESS",
                    "retryable": False,
                    "message": None,
                    "status_code": 200,
                    "retry_after_seconds": None,
                    "retry_deferred": False,
                    "duration_ms": None,
                }
            )
        else:
            derived.append(
                {
                    "provider": prov,
                    "outcome": "EMPTY",
                    "retryable": False,
                    "message": None,
                    "status_code": 200,
                    "retry_after_seconds": None,
                    "retry_deferred": False,
                    "duration_ms": None,
                }
            )
    return derived


_MAX_RETRY_ATTEMPTS = EnrichmentRetryState.MAX_RETRY_ATTEMPTS
_RETRY_TOKEN_SALT = "publications.enrichment_retry.v1"
_RETRY_TOKEN_MAX_AGE_SECONDS = 3600
_STALE_IN_PROGRESS_SECONDS = 30.0
_RETRYABLE_PROVIDER_OUTCOMES = frozenset(
    {"RATE_LIMITED", "TIMEOUT", "TRANSIENT_ERROR"}
)


class RetryInProgressError(APIException):
    status_code = 409
    default_code = "retry_in_progress"

    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        super().__init__(detail=payload.get("detail", "Retry already in progress."))


class RetryCooldownError(APIException):
    status_code = 429
    default_code = "retry_cooldown_active"

    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        super().__init__(detail=payload.get("detail", "Retry cooldown active."))


def _serialize_retry_state(
    state: EnrichmentRetryState | None,
    *,
    now: datetime.datetime | None = None,
) -> dict[str, Any]:
    ref_now = now or timezone.now()
    if state is None:
        return {
            "retry_count": 0,
            "max_retries": _MAX_RETRY_ATTEMPTS,
            "retries_remaining": _MAX_RETRY_ATTEMPTS,
            "next_retry_at": None,
            "cooldown_remaining_seconds": 0.0,
            "cooldown_reason": "",
            "in_progress": False,
        }
    remaining = 0.0
    if state.next_retry_at and state.next_retry_at > ref_now:
        remaining = round((state.next_retry_at - ref_now).total_seconds(), 1)
    retries_used = min(_MAX_RETRY_ATTEMPTS, int(state.retry_count))
    return {
        "retry_count": retries_used,
        "max_retries": _MAX_RETRY_ATTEMPTS,
        "retries_remaining": max(0, _MAX_RETRY_ATTEMPTS - retries_used),
        "next_retry_at": state.next_retry_at.isoformat() if state.next_retry_at else None,
        "cooldown_remaining_seconds": remaining,
        "cooldown_reason": state.cooldown_reason or "",
        "in_progress": bool(state.in_progress),
    }


def _sync_initial_retry_states(
    provider_results: list[dict[str, Any]],
    *,
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Persist initial eligibility/outcome without consuming retry budget or shortening cooldowns."""
    fp = _record_retry_fingerprint(record)
    now = timezone.now()
    synced: list[dict[str, Any]] = []

    for pr in provider_results:
        item = dict(pr)
        prov = item.get("provider")
        if prov not in SUPPORTED_ENRICHMENT_PROVIDERS:
            synced.append(item)
            continue

        outcome = item.get("outcome") or ""
        outcome_retryable = bool(item.get("retryable")) and outcome in _RETRYABLE_PROVIDER_OUTCOMES

        with transaction.atomic():
            state, created = EnrichmentRetryState.objects.select_for_update().get_or_create(
                record_fingerprint=fp,
                provider=prov,
                defaults={
                    "retry_count": 0,
                    "last_outcome": outcome,
                    "is_retryable": outcome_retryable,
                    "in_progress": False,
                    "cooldown_reason": item.get("cooldown_reason") or "",
                },
            )
            if not created:
                # Never clear an active in_progress lock or shorten an active cooldown
                if not state.in_progress:
                    state.last_outcome = outcome
                    unknown_daily = (
                        item.get("cooldown_reason") == "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
                    )
                    state.is_retryable = (
                        outcome_retryable
                        and not unknown_daily
                        and state.retry_count < _MAX_RETRY_ATTEMPTS
                    )
                    if unknown_daily:
                        state.next_retry_at = None
                        state.cooldown_reason = "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
                    elif outcome_retryable:
                        provider_wait, reason = compute_provider_retry_cooldown(
                            provider=prov,
                            attempt=max(1, state.retry_count),
                            outcome=outcome,
                            retry_after_seconds=item.get("retry_after_seconds"),
                            cooldown_reason=item.get("cooldown_reason") or "",
                        )
                        if provider_wait is None:
                            state.is_retryable = False
                            state.next_retry_at = None
                            state.cooldown_reason = reason
                        elif outcome == "RATE_LIMITED" and (
                            item.get("retry_after_seconds") is not None
                            or item.get("cooldown_reason") == "DAILY_BUDGET_EXHAUSTED"
                        ):
                            candidate_next = now + datetime.timedelta(seconds=provider_wait)
                            if state.next_retry_at is None or candidate_next > state.next_retry_at:
                                state.next_retry_at = candidate_next
                                state.cooldown_reason = reason
                    else:
                        state.is_retryable = False
                        state.cooldown_reason = ""
                        state.next_retry_at = None
                    state.save()
            elif outcome_retryable and (
                item.get("cooldown_reason") == "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
            ):
                state.is_retryable = False
                state.next_retry_at = None
                state.cooldown_reason = "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
                state.save()
            elif outcome_retryable and outcome == "RATE_LIMITED" and (
                item.get("retry_after_seconds") is not None
                or item.get("cooldown_reason") == "DAILY_BUDGET_EXHAUSTED"
            ):
                provider_wait, reason = compute_provider_retry_cooldown(
                    provider=prov,
                    attempt=1,
                    outcome=outcome,
                    retry_after_seconds=item.get("retry_after_seconds"),
                    cooldown_reason=item.get("cooldown_reason") or "",
                )
                if provider_wait is None:
                    state.is_retryable = False
                    state.next_retry_at = None
                    state.cooldown_reason = reason
                else:
                    state.next_retry_at = now + datetime.timedelta(seconds=provider_wait)
                    state.cooldown_reason = reason
                state.save()

            meta = _serialize_retry_state(state, now=now)

        item.update(meta)
        item["retryable"] = bool(
            outcome_retryable
            and meta["cooldown_reason"] != "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
            and meta["retry_count"] < _MAX_RETRY_ATTEMPTS
        )
        synced.append(item)

    return synced


def _record_retry_fingerprint(record: dict[str, Any]) -> str:
    """Compute a deterministic fingerprint binding retry eligibility to record identity."""
    authors = record.get("authors") or []
    norm_authors: list[str] = []
    for entry in authors:
        if isinstance(entry, dict):
            name = (entry.get("author_name") or entry.get("name") or "").strip().lower()
        elif isinstance(entry, str):
            name = entry.strip().lower()
        else:
            name = ""
        if name:
            norm_authors.append(_WHITESPACE_RE.sub(" ", name))
    payload = {
        "doi": normalize_doi(record.get("doi")) or "",
        "title": normalize_title(record.get("title") or "") or "",
        "authors": norm_authors,
        "venue_name": _WHITESPACE_RE.sub(
            " ", (record.get("venue_name") or "").strip().lower()
        ),
        "publication_year": _parse_positive_year(record.get("publication_year")),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _attach_retry_tokens(
    provider_results: list[dict[str, Any]],
    *,
    record: dict[str, Any],
    next_attempt: int,
) -> list[dict[str, Any]]:
    """Attach stateless signed retry tokens only to retryable outcomes within attempt limit."""
    fp = _record_retry_fingerprint(record)
    enriched: list[dict[str, Any]] = []
    for pr in provider_results:
        item = dict(pr)
        outcome = item.get("outcome")
        is_eligible = (
            bool(item.get("retryable"))
            and outcome in _RETRYABLE_PROVIDER_OUTCOMES
            and 1 <= next_attempt <= _MAX_RETRY_ATTEMPTS
        )
        if is_eligible:
            item["retry_token"] = signing.dumps(
                {
                    "fp": fp,
                    "provider": item.get("provider"),
                    "outcome": outcome,
                    "next_attempt": next_attempt,
                },
                salt=_RETRY_TOKEN_SALT,
            )
            item["retryable"] = True
        else:
            item["retry_token"] = None
            if next_attempt > _MAX_RETRY_ATTEMPTS:
                item["retryable"] = False
        enriched.append(item)
    return enriched


def _verify_retry_token(
    retry_token: str,
    *,
    record: dict[str, Any],
    provider: str,
) -> int:
    """Validate signed retry token and return authoritative next attempt number."""
    try:
        payload = signing.loads(
            retry_token,
            salt=_RETRY_TOKEN_SALT,
            max_age=_RETRY_TOKEN_MAX_AGE_SECONDS,
        )
    except signing.SignatureExpired as exc:
        raise ValidationError(
            {"retry_token": "Retry token has expired. Please re-run enrichment."}
        ) from exc
    except signing.BadSignature as exc:
        raise ValidationError({"retry_token": "Invalid retry token."}) from exc

    if not isinstance(payload, dict):
        raise ValidationError({"retry_token": "Invalid retry token payload."})
    if payload.get("provider") != provider:
        raise ValidationError(
            {"retry_token": "Retry token does not match the requested provider."}
        )
    if payload.get("outcome") not in _RETRYABLE_PROVIDER_OUTCOMES:
        raise ValidationError(
            {"retry_token": "Previous provider outcome is not eligible for retry."}
        )
    next_attempt = payload.get("next_attempt")
    if (
        isinstance(next_attempt, bool)
        or not isinstance(next_attempt, int)
        or not (1 <= next_attempt <= _MAX_RETRY_ATTEMPTS)
    ):
        raise ValidationError(
            {"retry_token": "Retry attempt limit reached or invalid."}
        )
    if payload.get("fp") != _record_retry_fingerprint(record):
        raise ValidationError(
            {"retry_token": "Retry token does not match the provided record."}
        )
    return next_attempt


def retry_scholar_record_providers(
    *,
    record: dict[str, Any],
    providers: list[str],
    index: int = 0,
    attempt: int | None = None,
    retry_token: str,
) -> dict[str, Any]:
    """Read-only retry of a single eligible failed provider with atomic reservation & cooldown."""
    if len(providers) != 1:
        raise ValidationError(
            {"providers": "Retry exactly one provider per request."}
        )
    provider = providers[0]
    verified_attempt = _verify_retry_token(
        retry_token,
        record=record,
        provider=provider,
    )
    if attempt is not None and attempt != verified_attempt:
        raise ValidationError(
            {"attempt": "Requested attempt does not match retry token."}
        )

    missing_fields = _get_missing_enrichment_fields(record)
    missing_required_year = "publication_year" in missing_fields
    lookup_doi = normalize_doi(record.get("doi"))
    lookup_query = None if lookup_doi else _build_enrichment_query(record)

    if not missing_fields or (not lookup_doi and not lookup_query):
        return {
            "index": index,
            "search_mode": None,
            "missing_fields": missing_fields,
            "missing_required_year": missing_required_year,
            "providers_retried": providers,
            "provider_results": [],
            "suggestions": [],
            "warnings": [],
        }

    # Step 1: Atomically reserve the retry attempt and start mandatory cooldown BEFORE network I/O.
    fp = _record_retry_fingerprint(record)
    now = timezone.now()
    with transaction.atomic():
        state, created = EnrichmentRetryState.objects.select_for_update().get_or_create(
            record_fingerprint=fp,
            provider=provider,
            defaults={
                "retry_count": 0,
                "last_outcome": "TRANSIENT_ERROR",
                "is_retryable": True,
                "in_progress": False,
            },
        )
        # Safely recover stale in_progress lock from crashed processes
        if state.in_progress and state.last_initiated_at is not None:
            age_seconds = (now - state.last_initiated_at).total_seconds()
            if age_seconds > _STALE_IN_PROGRESS_SECONDS:
                state.in_progress = False
                state.save(update_fields=["in_progress", "updated_at"])

        if state.in_progress:
            meta = _serialize_retry_state(state, now=now)
            raise RetryInProgressError(
                {
                    "detail": f"A retry for {provider} is already in progress. Please wait.",
                    "code": "RETRY_IN_PROGRESS",
                    "provider": provider,
                    **meta,
                }
            )

        if state.retry_count >= _MAX_RETRY_ATTEMPTS:
            meta = _serialize_retry_state(state, now=now)
            raise ValidationError(
                {
                    "detail": f"Maximum retry limit ({_MAX_RETRY_ATTEMPTS}/{_MAX_RETRY_ATTEMPTS}) reached for {provider}.",
                    "code": "RETRY_LIMIT_REACHED",
                    "provider": provider,
                    **meta,
                }
            )

        if not created and not state.is_retryable:
            raise ValidationError(
                {
                    "providers": (
                        f"{provider} last returned {state.last_outcome or 'a non-retryable outcome'} "
                        "and is not eligible for retry."
                    )
                }
            )

        if state.next_retry_at is not None and now < state.next_retry_at:
            meta = _serialize_retry_state(state, now=now)
            raise RetryCooldownError(
                {
                    "detail": (
                        f"Retry cooldown active for {provider}. "
                        f"Please wait {meta['cooldown_remaining_seconds']:.1f}s before retrying."
                    ),
                    "code": "COOLDOWN_ACTIVE",
                    "provider": provider,
                    **meta,
                }
            )

        expected_next_attempt = state.retry_count + 1
        if verified_attempt != expected_next_attempt:
            meta = _serialize_retry_state(state, now=now)
            raise ValidationError(
                {
                    "detail": (
                        f"Stale or out-of-order retry token for {provider}. "
                        f"Expected attempt {expected_next_attempt}, got {verified_attempt}."
                    ),
                    "code": "STALE_RETRY_TOKEN",
                    "provider": provider,
                    **meta,
                }
            )

        reserved_attempt = expected_next_attempt
        base_cooldown, _ = compute_provider_retry_cooldown(
            provider=provider,
            attempt=reserved_attempt,
            outcome=state.last_outcome or "TRANSIENT_ERROR",
        )
        state.retry_count = reserved_attempt
        state.in_progress = True
        state.last_initiated_at = now
        state.next_retry_at = now + datetime.timedelta(seconds=base_cooldown or 3.0)
        state.cooldown_reason = "IN_PROGRESS"
        state.save()

    # Step 2: External provider request (outside DB transaction lock)
    start = time.monotonic()
    provider_res: dict[str, Any] | None = None
    try:
        with collect_provider_stats(), enrichment_http_client():
            provider_res = search_enrichment_candidates(
                doi=lookup_doi,
                query=lookup_query,
                providers=providers,
                retry_attempt=reserved_attempt,
            )
    finally:
        # Step 3: Release in_progress lock reliably and extend (never shorten) cooldown if required.
        done_now = timezone.now()
        with transaction.atomic():
            state = EnrichmentRetryState.objects.select_for_update().get(
                record_fingerprint=fp,
                provider=provider,
            )
            state.in_progress = False
            if provider_res is None:
                state.last_outcome = "TRANSIENT_ERROR"
                state.is_retryable = state.retry_count < _MAX_RETRY_ATTEMPTS
                state.cooldown_reason = "TRANSIENT_BACKOFF"
            else:
                raw_pr = next(
                    (
                        r
                        for r in (provider_res.get("provider_results") or [])
                        if isinstance(r, dict) and r.get("provider") == provider
                    ),
                    None,
                )
                if raw_pr is None:
                    raw_warnings = list(provider_res.get("warnings") or [])
                    raw_cands = list(provider_res.get("candidates") or [])
                    raw_pr = _derive_provider_results_fallback(
                        providers=providers,
                        warnings=raw_warnings,
                        raw_candidates=raw_cands,
                    )[0]
                outcome = raw_pr.get("outcome") or "TRANSIENT_ERROR"
                state.last_outcome = outcome
                outcome_retryable = outcome in _RETRYABLE_PROVIDER_OUTCOMES
                if outcome_retryable and state.retry_count < _MAX_RETRY_ATTEMPTS:
                    provider_wait, reason = compute_provider_retry_cooldown(
                        provider=provider,
                        attempt=reserved_attempt,
                        outcome=outcome,
                        retry_after_seconds=raw_pr.get("retry_after_seconds"),
                        cooldown_reason=raw_pr.get("cooldown_reason") or "",
                    )
                    if provider_wait is None:
                        state.is_retryable = False
                        state.next_retry_at = None
                        state.cooldown_reason = reason
                    else:
                        state.is_retryable = True
                        candidate_next = done_now + datetime.timedelta(seconds=provider_wait)
                        if state.next_retry_at is None or candidate_next > state.next_retry_at:
                            state.next_retry_at = candidate_next
                        state.cooldown_reason = reason
                else:
                    state.is_retryable = False
                    state.cooldown_reason = ""
                    state.next_retry_at = None
            state.save()
            final_meta = _serialize_retry_state(state, now=done_now)

    assert provider_res is not None
    warnings = list(provider_res.get("warnings") or [])
    raw_candidates = list(provider_res.get("candidates") or [])
    provider_results = provider_res.get("provider_results")
    if not isinstance(provider_results, list) or not provider_results:
        provider_results = _derive_provider_results_fallback(
            providers=providers,
            warnings=warnings,
            raw_candidates=raw_candidates,
        )
    provider_results = [
        {
            **pr,
            **final_meta,
            **(
                {"retryable": False}
                if pr.get("cooldown_reason") == "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
                or final_meta["retry_count"] >= _MAX_RETRY_ATTEMPTS
                else {}
            ),
        }
        if pr.get("provider") == provider
        else dict(pr)
        for pr in provider_results
    ]
    provider_results = _attach_retry_tokens(
        provider_results,
        record=record,
        next_attempt=final_meta["retry_count"] + 1,
    )
    suggestions = _build_suggestions_for_record(record, missing_fields, raw_candidates)
    total_ms = (time.monotonic() - start) * 1000
    logger.info(
        "enrichment_retry index=%s providers=%s attempt=%d suggestions=%d total_ms=%.1f",
        index,
        ",".join(providers),
        reserved_attempt,
        len(suggestions),
        total_ms,
    )
    return {
        "index": index,
        "search_mode": provider_res.get("search_mode"),
        "missing_fields": missing_fields,
        "missing_required_year": missing_required_year,
        "providers_retried": providers,
        "provider_results": provider_results,
        "suggestions": suggestions,
        "warnings": warnings,
    }


def enrich_scholar_records(
    parsed_items: list[dict[str, Any]],
    *,
    indices: list[int] | None = None,
) -> dict[str, Any]:
    """Read-only Crossref + OpenAlex enrichment preview for parsed Scholar records.

    Never writes to PostgreSQL, never overwrites existing valid metadata, preserves
    GOOGLE_SCHOLAR provenance, caches repeated provider queries within one call,
    and flags multiple plausible candidates as AMBIGUOUS without auto-selecting.
    """
    target_set = set(indices) if indices is not None else None
    provider_cache: dict[
        tuple[str | None, str | None] | tuple[str, str, str],
        dict[str, Any],
    ] = {}

    results: list[dict[str, Any]] = []
    summary = {
        "total_requested": 0,
        "suggestions_found": 0,
        "ambiguous": 0,
        "no_match": 0,
        "match_no_fillable_fields": 0,
        "partial_error": 0,
        "no_missing_fields": 0,
        "provider_error": 0,
        "skipped_invalid": 0,
        "missing_required_year": 0,
    }
    cache_hits = 0
    cache_misses = 0
    batch_start = time.monotonic()

    with collect_provider_stats() as provider_stats, enrichment_http_client():
        for item in parsed_items:
            idx = item.get("index")
            if target_set is not None and idx not in target_set:
                continue
            item_start = time.monotonic()
            summary["total_requested"] += 1

            record = item.get("record")
            if not isinstance(record, dict):
                summary["skipped_invalid"] += 1
                results.append(
                    {
                        "index": idx,
                        "status": "SKIPPED_INVALID",
                        "original": None,
                        "missing_fields": [],
                        "missing_required_year": False,
                        "search_mode": None,
                        "requires_manual_selection": False,
                        "suggestions": [],
                        "warnings": [],
                    }
                )
                logger.info(
                    "enrichment_item index=%s status=SKIPPED_INVALID total_ms=%.1f provider_search_ms=0.0 matching_ms=0.0 cache_hit=false",
                    idx,
                    (time.monotonic() - item_start) * 1000,
                )
                continue

            missing_fields = _get_missing_enrichment_fields(record)
            missing_required_year = "publication_year" in missing_fields
            if missing_required_year:
                summary["missing_required_year"] += 1

            if not missing_fields:
                summary["no_missing_fields"] += 1
                results.append(
                    {
                        "index": idx,
                        "status": "NO_MISSING_FIELDS",
                        "original": record,
                        "missing_fields": [],
                        "missing_required_year": False,
                        "search_mode": None,
                        "requires_manual_selection": False,
                        "suggestions": [],
                        "warnings": [],
                    }
                )
                logger.info(
                    "enrichment_item index=%s status=NO_MISSING_FIELDS total_ms=%.1f provider_search_ms=0.0 matching_ms=0.0 cache_hit=false",
                    idx,
                    (time.monotonic() - item_start) * 1000,
                )
                continue

            lookup_doi = normalize_doi(record.get("doi"))
            lookup_query = None if lookup_doi else _build_enrichment_query(record)
            if not lookup_doi and not lookup_query:
                summary["skipped_invalid"] += 1
                results.append(
                    {
                        "index": idx,
                        "status": "SKIPPED_INVALID",
                        "original": record,
                        "missing_fields": missing_fields,
                        "missing_required_year": missing_required_year,
                        "search_mode": None,
                        "requires_manual_selection": False,
                        "suggestions": [],
                        "warnings": [],
                    }
                )
                logger.info(
                    "enrichment_item index=%s status=SKIPPED_INVALID total_ms=%.1f provider_search_ms=0.0 matching_ms=0.0 cache_hit=false",
                    idx,
                    (time.monotonic() - item_start) * 1000,
                )
                continue

            provider_start = time.monotonic()
            cache_key = (lookup_doi, lookup_query)
            is_cache_hit = cache_key in provider_cache
            if is_cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1
                provider_queries = (
                    None if lookup_doi else _build_provider_queries(record)
                )
                if provider_queries:
                    provider_cache[cache_key] = search_enrichment_candidates(
                        doi=lookup_doi,
                        query=lookup_query,
                        provider_queries=provider_queries,
                    )
                else:
                    provider_cache[cache_key] = search_enrichment_candidates(
                        doi=lookup_doi,
                        query=lookup_query,
                    )
            provider_search_ms = (time.monotonic() - provider_start) * 1000

            provider_res = provider_cache[cache_key]
            warnings = list(provider_res.get("warnings") or [])
            raw_candidates = list(provider_res.get("candidates") or [])
            provider_results = provider_res.get("provider_results")
            if not isinstance(provider_results, list) or not provider_results:
                provider_results = _derive_provider_results_fallback(
                    providers=SUPPORTED_ENRICHMENT_PROVIDERS,
                    warnings=warnings,
                    raw_candidates=raw_candidates,
                )

            matching_ms = 0.0
            primary_stage = "doi" if lookup_doi else "primary"
            eval_start = time.monotonic()
            suggestions, matched_no_fillable, diagnostics = (
                _evaluate_candidates_with_diagnostics(
                    record, missing_fields, raw_candidates, search_stage=primary_stage
                )
            )
            matching_ms += (time.monotonic() - eval_start) * 1000
            fallback_used = False

            # Per-provider bounded title-only fallback:
            # Evaluate eligibility independently for Crossref and OpenAlex so a match
            # (or no-fillable match) from one provider never blocks the other's fallback.
            if not lookup_doi:
                fallback_query = _build_fallback_title_query(record)
                primary_queries = _build_provider_queries(record)
                providers_with_suggestion = {s.get("provider") for s in suggestions}
                providers_with_no_fillable = {
                    d.get("provider")
                    for d in diagnostics
                    if (d.get("rejection_reasons") or {}).get("NO_FILLABLE_FIELDS", 0) > 0
                }
                eligible_fallback_providers = [
                    pr["provider"]
                    for pr in provider_results
                    if pr.get("outcome") in {"SUCCESS", "EMPTY"}
                    and pr.get("provider") not in providers_with_suggestion
                    and pr.get("provider") not in providers_with_no_fillable
                    and fallback_query
                    and fallback_query.lower()
                    != (primary_queries.get(pr.get("provider")) or "").lower()
                ]
                if fallback_query and eligible_fallback_providers:
                    fallback_used = True
                    for fb_prov in eligible_fallback_providers:
                        fb_cache_key = ("fallback", fb_prov, fallback_query)
                        if fb_cache_key in provider_cache:
                            cache_hits += 1
                            fb_res = provider_cache[fb_cache_key]
                        else:
                            cache_misses += 1
                            fb_start = time.monotonic()
                            fb_res = search_enrichment_candidates(
                                doi=None,
                                query=fallback_query,
                                providers=[fb_prov],
                            )
                            provider_search_ms += (time.monotonic() - fb_start) * 1000
                            fb_outcomes = [
                                r.get("outcome")
                                for r in (fb_res.get("provider_results") or [])
                                if isinstance(r, dict)
                            ]
                            # Cache only healthy SUCCESS/EMPTY fallback responses; never cache failures/429s
                            if fb_outcomes and all(
                                out in {"SUCCESS", "EMPTY"} for out in fb_outcomes
                            ):
                                provider_cache[fb_cache_key] = fb_res

                        fb_candidates = list(fb_res.get("candidates") or [])
                        fb_eval_start = time.monotonic()
                        fb_suggestions, fb_no_fillable, fb_diagnostics = (
                            _evaluate_candidates_with_diagnostics(
                                record,
                                missing_fields,
                                fb_candidates,
                                search_stage="fallback",
                            )
                        )
                        matching_ms += (time.monotonic() - fb_eval_start) * 1000

                        if fb_suggestions:
                            suggestions.extend(fb_suggestions)
                        matched_no_fillable += fb_no_fillable
                        diagnostics.extend(fb_diagnostics)

                        # Preserve healthy primary outcomes: never overwrite primary SUCCESS/EMPTY
                        # with a fallback failure (RATE_LIMITED, TIMEOUT, TRANSIENT_ERROR, PERMANENT_ERROR).
                        fb_pr_list = [
                            pr
                            for pr in (fb_res.get("provider_results") or [])
                            if isinstance(pr, dict) and pr.get("provider") == fb_prov
                        ]
                        if fb_pr_list:
                            fb_pr = fb_pr_list[0]
                            if fb_pr.get("outcome") in {"SUCCESS", "EMPTY"}:
                                provider_results = [
                                    fb_pr if pr.get("provider") == fb_prov else pr
                                    for pr in provider_results
                                ]
                            else:
                                # Keep primary result intact; record fallback failure in warnings only
                                warnings.append(
                                    {
                                        "provider": fb_prov,
                                        "message": fb_pr.get("message")
                                        or f"{fb_prov} fallback failed ({fb_pr.get('outcome')}).",
                                    }
                                )
                        for fb_w in (fb_res.get("warnings") or []):
                            if isinstance(fb_w, dict) and fb_w not in warnings:
                                warnings.append(fb_w)

                    if suggestions:
                        suggestions.sort(key=_candidate_sort_key)

            provider_results = _sync_initial_retry_states(
                provider_results,
                record=record,
            )
            enriched_pr: list[dict[str, Any]] = []
            for pr in provider_results:
                next_att = int(pr.get("retry_count", 0)) + 1
                enriched_pr.extend(
                    _attach_retry_tokens([pr], record=record, next_attempt=next_att)
                )
            provider_results = enriched_pr

            for d in diagnostics:
                logger.info(
                    "enrichment_diagnostics index=%s provider=%s search_mode=%s "
                    "returned=%d evaluated=%d accepted=%d rejected=%d with_fillable=%d",
                    idx,
                    d["provider"],
                    d["search_mode"],
                    d["returned"],
                    d["evaluated"],
                    d["accepted"],
                    d["rejected"],
                    d["with_fillable_fields"],
                )

            # Determine item-level provider failure status from authoritative provider_results
            # so an optional fallback failure does not turn a healthy primary into PARTIAL_ERROR.
            failed_providers = {
                pr.get("provider")
                for pr in provider_results
                if isinstance(pr, dict)
                and pr.get("outcome") not in {"SUCCESS", "EMPTY", None}
            }
            both_failed = (
                MetadataSource.CROSSREF in failed_providers
                and MetadataSource.OPENALEX in failed_providers
            )
            partial_failed = bool(failed_providers) and not both_failed

            if not suggestions:
                if both_failed:
                    item_status = "PROVIDER_ERROR"
                    summary["provider_error"] += 1
                elif partial_failed:
                    item_status = "PARTIAL_ERROR"
                    summary["partial_error"] += 1
                elif matched_no_fillable > 0:
                    item_status = "MATCH_NO_FILLABLE_FIELDS"
                    summary["match_no_fillable_fields"] += 1
                else:
                    item_status = "NO_MATCH"
                    summary["no_match"] += 1
                requires_manual = False
            elif len(suggestions) == 1:
                item_status = "SUGGESTIONS_FOUND"
                summary["suggestions_found"] += 1
                requires_manual = bool(suggestions[0]["requires_review"])
            else:
                # Multiple plausible candidates: never auto-select an uncertain candidate
                distinct_work_keys = {
                    (
                        normalize_doi(s["candidate"].get("doi")) or "",
                        normalize_title(s["candidate"].get("title")) or "",
                        s["candidate"].get("publication_year"),
                    )
                    for s in suggestions
                }
                if len(distinct_work_keys) > 1 or all(
                    s["match_tier"] == "FUZZY_DUPLICATE_CANDIDATE" for s in suggestions
                ):
                    item_status = "AMBIGUOUS"
                    summary["ambiguous"] += 1
                    requires_manual = True
                else:
                    item_status = "SUGGESTIONS_FOUND"
                    summary["suggestions_found"] += 1
                    requires_manual = bool(suggestions[0]["requires_review"])

            total_ms = (time.monotonic() - item_start) * 1000
            logger.info(
                "enrichment_item index=%s status=%s total_ms=%.1f provider_search_ms=%.1f matching_ms=%.1f cache_hit=%s",
                idx,
                item_status,
                total_ms,
                provider_search_ms,
                matching_ms,
                str(is_cache_hit).lower(),
            )

            results.append(
                {
                    "index": idx,
                    "status": item_status,
                    "original": record,
                    "missing_fields": missing_fields,
                    "missing_required_year": missing_required_year,
                    "search_mode": provider_res.get("search_mode"),
                    "requires_manual_selection": requires_manual,
                    "suggestions": suggestions,
                    "warnings": warnings,
                    "provider_results": provider_results,
                    "fallback_used": fallback_used,
                    "diagnostics": diagnostics,
                }
            )

    batch_duration_ms = (time.monotonic() - batch_start) * 1000
    batch_log_fn = logger.warning if provider_stats["failures"] > 0 else logger.info
    batch_log_fn(
        "enrichment_batch duration_ms=%.1f requested_records=%d provider_requests=%d "
        "provider_success=%d provider_empty=%d provider_failures=%d http_429=%d "
        "timeouts=%d cache_hits=%d cache_misses=%d",
        batch_duration_ms,
        summary["total_requested"],
        provider_stats["requests"],
        provider_stats["success"],
        provider_stats["empty"],
        provider_stats["failures"],
        provider_stats["http_429"],
        provider_stats["timeouts"],
        cache_hits,
        cache_misses,
    )

    return {
        "summary": summary,
        "items": results,
    }
