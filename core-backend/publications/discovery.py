"""Permitted Google Scholar BibTeX & structured JSON discovery, matching, and import."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import bibtexparser
from bibtexparser.bparser import BibTexParser
from django.db import IntegrityError, transaction
from rest_framework.exceptions import ValidationError

from faculty.models import FacultyProfile

from .models import ApprovalStatus, MetadataSource, Publication, PublicationAuthor, VenueType
from .services import _get_constraint_name, normalize_doi, normalize_title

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
        # Only strip matching outer braces if they enclose the whole string.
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

        abstract = _clean_bibtex_text(entry.get("abstract"))
        keywords = _parse_keywords(entry.get("keywords"))
        author_names = _split_bibtex_authors(entry.get("author", ""))
        authors = [
            {
                "author_name": name,
                "author_position": pos,
                "faculty_profile_id": None,
            }
            for pos, name in enumerate(author_names, start=1)
        ]

        record = {
            "title": title,
            "doi": doi,
            "publication_year": year,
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
        abstract = (
            _WHITESPACE_RE.sub(" ", abstract).strip() or None
            if isinstance(abstract, str)
            else None
        )
        keywords = _parse_keywords(raw.get("keywords"))

        authors: list[dict[str, Any]] = []
        raw_authors = raw.get("authors")
        if raw_authors is not None:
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
                                    "author_name": name,
                                    "author_position": pos_idx,
                                    "faculty_profile_id": None,
                                }
                            )
                    elif isinstance(author_entry, dict):
                        a_name = author_entry.get("author_name")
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
                        authors.append(
                            {
                                "author_name": name,
                                "author_position": a_pos,
                                "faculty_profile_id": author_entry.get("faculty_profile_id"),
                            }
                        )
                    else:
                        errors.append("Each author entry must be a string or object.")

                if authors and sorted(a["author_position"] for a in authors) != list(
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

        record = {
            "title": title,
            "doi": doi,
            "publication_year": year,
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


def classify_record(parsed_item: dict[str, Any]) -> dict[str, Any]:
    """Classify a parsed discovery item against canonical publications (read-only)."""
    if not parsed_item["valid"] or parsed_item["record"] is None:
        return {
            "index": parsed_item["index"],
            "classification": "INVALID",
            "errors": parsed_item["errors"],
            "record": parsed_item["record"],
            "candidate_publication_ids": [],
            "candidates": [],
        }

    record = parsed_item["record"]
    norm_doi = normalize_doi(record.get("doi"))
    norm_title = normalize_title(record.get("title"))
    pub_year = record["publication_year"]

    if norm_doi:
        exact_pub = (
            Publication.objects.prefetch_related("authors")
            .filter(normalized_doi=norm_doi)
            .first()
        )
        if exact_pub is not None:
            return {
                "index": parsed_item["index"],
                "classification": "EXACT_DOI_MATCH",
                "errors": [],
                "record": record,
                "candidate_publication_ids": [str(exact_pub.id)],
                "candidates": [_serialize_candidate(exact_pub)],
            }

    title_year_pubs = list(
        Publication.objects.prefetch_related("authors")
        .filter(normalized_title=norm_title, publication_year=pub_year)
        .order_by("created_at", "id")
    )
    if title_year_pubs:
        return {
            "index": parsed_item["index"],
            "classification": "TITLE_YEAR_CANDIDATE",
            "errors": [],
            "record": record,
            "candidate_publication_ids": [str(pub.id) for pub in title_year_pubs],
            "candidates": [_serialize_candidate(pub) for pub in title_year_pubs],
        }

    return {
        "index": parsed_item["index"],
        "classification": "NEW",
        "errors": [],
        "record": record,
        "candidate_publication_ids": [],
        "candidates": [],
    }


def preview_discovery_records(parsed_items: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify all discovery items and compute summary counts without DB writes."""
    classified = [classify_record(item) for item in parsed_items]
    summary = {
        "total": len(classified),
        "NEW": sum(1 for item in classified if item["classification"] == "NEW"),
        "EXACT_DOI_MATCH": sum(
            1 for item in classified if item["classification"] == "EXACT_DOI_MATCH"
        ),
        "TITLE_YEAR_CANDIDATE": sum(
            1 for item in classified if item["classification"] == "TITLE_YEAR_CANDIDATE"
        ),
        "INVALID": sum(1 for item in classified if item["classification"] == "INVALID"),
    }
    return {"summary": summary, "items": classified}


def _reuse_publication_preserving_state(
    *,
    pub: Publication,
    faculty_profile: FacultyProfile,
    confirmed_pos: int | None,
    reused_action: str,
) -> dict[str, Any]:
    """Reuse an existing canonical publication without altering metadata or existing state."""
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

    pos_row = (
        PublicationAuthor.objects.select_for_update()
        .filter(publication=pub, author_position=confirmed_pos)
        .first()
    )
    if pos_row is None:
        raise ValidationError(
            {
                "author_positions": (
                    f"Selected author_position {confirmed_pos} does not exist on publication {pub.id}."
                )
            }
        )
    if pos_row.faculty_id == faculty_profile.id:
        return {
            "action": "PRESERVED_EXISTING_ASSOCIATION",
            "publication_id": str(pub.id),
            "association_id": str(pos_row.id),
            "approval_status": pos_row.approval_status,
            "is_removed": pos_row.is_removed,
            "errors": [],
        }
    if pos_row.faculty_id is not None:
        raise ValidationError(
            {
                "author_positions": (
                    f"Author position {confirmed_pos} on publication {pub.id} is already linked to another faculty member."
                )
            }
        )

    pos_row.faculty = faculty_profile
    pos_row.approval_status = ApprovalStatus.PENDING
    pos_row.is_removed = False
    pos_row.save(
        update_fields=["faculty", "approval_status", "is_removed", "updated_at"]
    )
    return {
        "action": reused_action,
        "publication_id": str(pub.id),
        "association_id": str(pos_row.id),
        "approval_status": pos_row.approval_status,
        "is_removed": pos_row.is_removed,
        "created_pending_count": 1,
        "errors": [],
    }


def import_discovered_records(
    *,
    parsed_items: list[dict[str, Any]],
    faculty_profile: FacultyProfile,
    user,
    confirmed_matches: dict[str, str] | None = None,
    author_positions: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Import discovery items with per-record transactions and strict state preservation."""
    confirmed_matches = confirmed_matches or {}
    author_positions = author_positions or {}

    results: list[dict[str, Any]] = []
    counts = {
        "created_publications": 0,
        "reused_publications": 0,
        "created_pending_associations": 0,
        "preserved_existing_associations": 0,
        "skipped_unconfirmed_candidates": 0,
        "errors": 0,
    }

    for parsed_item in parsed_items:
        idx = parsed_item["index"]
        idx_key = str(idx)
        classified = classify_record(parsed_item)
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
        confirmed_pos = author_positions.get(idx_key)
        if confirmed_pos is None:
            confirmed_pos = record.get("author_position")

        # Validate explicit confirmed_matches candidate selection before writes.
        selected_candidate_id = confirmed_matches.get(idx_key)
        if selected_candidate_id is not None:
            if classification != "TITLE_YEAR_CANDIDATE":
                raise ValidationError(
                    {
                        "confirmed_matches": (
                            f"Item {idx} is not a TITLE_YEAR_CANDIDATE and cannot use confirmed_matches."
                        )
                    }
                )
            if str(selected_candidate_id) not in classified["candidate_publication_ids"]:
                raise ValidationError(
                    {
                        "confirmed_matches": (
                            f"Selected publication {selected_candidate_id} is not a valid matching candidate for item {idx}."
                        )
                    }
                )

        if classification == "TITLE_YEAR_CANDIDATE" and selected_candidate_id is None:
            counts["skipped_unconfirmed_candidates"] += 1
            results.append(
                {
                    "index": idx,
                    "classification": classification,
                    "action": "SKIPPED",
                    "candidate_publication_ids": classified["candidate_publication_ids"],
                    "reason": "Confirmation required: select one candidate in confirmed_matches.",
                }
            )
            continue

        if classification == "NEW":
            authors = record["authors"]
            if confirmed_pos is None:
                # Check if structured record explicitly linked caller on one author entry.
                caller_positions = [
                    a["author_position"]
                    for a in authors
                    if str(a.get("faculty_profile_id")) == str(faculty_profile.id)
                ]
                if len(caller_positions) == 1:
                    confirmed_pos = caller_positions[0]
                elif len(caller_positions) > 1:
                    raise ValidationError(
                        {"authors": f"Item {idx} links your faculty profile more than once."}
                    )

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
                raise ValidationError(
                    {
                        "author_positions": (
                            f"Selected author_position {confirmed_pos} is out of range for item {idx}."
                        )
                    }
                )

            # Validate any explicitly supplied co-author FacultyProfile IDs.
            explicit_fac_ids: list[str] = []
            for a in authors:
                fid = a.get("faculty_profile_id")
                if fid is not None:
                    explicit_fac_ids.append(str(fid))
            if str(faculty_profile.id) in explicit_fac_ids:
                # Ensure caller's explicit ID matches confirmed_pos.
                for a in authors:
                    if (
                        str(a.get("faculty_profile_id")) == str(faculty_profile.id)
                        and a["author_position"] != confirmed_pos
                    ):
                        raise ValidationError(
                            {
                                "author_positions": (
                                    f"Conflicting author_position for caller on item {idx}."
                                )
                            }
                        )
            if len(set(explicit_fac_ids)) != len(explicit_fac_ids):
                raise ValidationError(
                    {"authors": f"Duplicate faculty_profile_id in item {idx}."}
                )

            faculty_map = {
                str(fp.id): fp
                for fp in FacultyProfile.objects.filter(id__in=explicit_fac_ids)
            }
            if len(faculty_map) != len(set(explicit_fac_ids)):
                raise ValidationError(
                    {
                        "authors": (
                            f"One or more faculty_profile_id values in item {idx} do not exist."
                        )
                    }
                )

            try:
                with transaction.atomic():
                    pub = Publication.objects.create(
                        title=record["title"],
                        doi=record["doi"],
                        abstract=record["abstract"],
                        publication_year=record["publication_year"],
                        venue_name=record["venue_name"],
                        venue_type=record["venue_type"],
                        publisher=record["publisher"],
                        keywords=record["keywords"],
                        paper_url=record["paper_url"],
                        source_url=record["source_url"],
                        metadata_source=MetadataSource.GOOGLE_SCHOLAR,
                        last_updated_by=user,
                    )
                    pending_created = 0
                    for a in authors:
                        pos = a["author_position"]
                        fid = a.get("faculty_profile_id")
                        if pos == confirmed_pos:
                            fac_obj = faculty_profile
                            status = ApprovalStatus.PENDING
                            pending_created += 1
                        elif fid is not None:
                            fac_obj = faculty_map[str(fid)]
                            status = ApprovalStatus.PENDING
                            pending_created += 1
                        else:
                            fac_obj = None
                            status = None

                        PublicationAuthor.objects.create(
                            publication=pub,
                            faculty=fac_obj,
                            author_name=a["author_name"],
                            author_position=pos,
                            approval_status=status,
                            is_removed=False,
                        )
                counts["created_publications"] += 1
                counts["created_pending_associations"] += pending_created
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "CREATED",
                        "publication_id": str(pub.id),
                    }
                )
            except IntegrityError as exc:
                constraint = _get_constraint_name(exc)
                if constraint == "uq_publication_normalized_doi":
                    norm_doi = normalize_doi(record.get("doi"))
                    existing_pub = (
                        Publication.objects.filter(normalized_doi=norm_doi).first()
                        if norm_doi
                        else None
                    )
                    if existing_pub is not None:
                        try:
                            with transaction.atomic():
                                locked_pub = Publication.objects.select_for_update().get(
                                    pk=existing_pub.id
                                )
                                outcome = _reuse_publication_preserving_state(
                                    pub=locked_pub,
                                    faculty_profile=faculty_profile,
                                    confirmed_pos=confirmed_pos,
                                    reused_action="REUSED_EXACT_DOI",
                                )
                        except IntegrityError as reuse_exc:
                            reuse_constraint = _get_constraint_name(reuse_exc)
                            if reuse_constraint in (
                                "uq_pub_author_faculty",
                                "uq_pub_author_position",
                            ):
                                counts["errors"] += 1
                                results.append(
                                    {
                                        "index": idx,
                                        "classification": "EXACT_DOI_MATCH",
                                        "action": "ERROR",
                                        "errors": ["Concurrent author association conflict."],
                                    }
                                )
                                continue
                            raise
                        if outcome["action"] == "PRESERVED_EXISTING_ASSOCIATION":
                            counts["reused_publications"] += 1
                            counts["preserved_existing_associations"] += 1
                        elif outcome["action"] == "SKIPPED":
                            counts["skipped_unconfirmed_candidates"] += 1
                        else:
                            counts["reused_publications"] += 1
                            counts["created_pending_associations"] += outcome.get(
                                "created_pending_count", 0
                            )
                        results.append(
                            {
                                "index": idx,
                                "classification": "EXACT_DOI_MATCH",
                                **outcome,
                            }
                        )
                        continue
                    counts["errors"] += 1
                    results.append(
                        {
                            "index": idx,
                            "classification": classification,
                            "action": "ERROR",
                            "errors": ["DOI uniqueness constraint collision."],
                        }
                    )
                elif constraint in ("uq_pub_author_faculty", "uq_pub_author_position"):
                    counts["errors"] += 1
                    results.append(
                        {
                            "index": idx,
                            "classification": classification,
                            "action": "ERROR",
                            "errors": ["Author association uniqueness constraint collision."],
                        }
                    )
                else:
                    raise
            continue

        # EXACT_DOI_MATCH or confirmed TITLE_YEAR_CANDIDATE
        target_pub_id = (
            classified["candidate_publication_ids"][0]
            if classification == "EXACT_DOI_MATCH"
            else str(selected_candidate_id)
        )
        reused_action = (
            "REUSED_EXACT_DOI"
            if classification == "EXACT_DOI_MATCH"
            else "REUSED_CONFIRMED_TITLE_YEAR"
        )
        try:
            with transaction.atomic():
                pub = Publication.objects.select_for_update().get(pk=target_pub_id)
                outcome = _reuse_publication_preserving_state(
                    pub=pub,
                    faculty_profile=faculty_profile,
                    confirmed_pos=confirmed_pos,
                    reused_action=reused_action,
                )
        except IntegrityError as exc:
            constraint = _get_constraint_name(exc)
            if constraint == "uq_pub_author_faculty":
                existing = PublicationAuthor.objects.filter(
                    publication_id=target_pub_id,
                    faculty=faculty_profile,
                ).first()
                if existing is not None:
                    counts["reused_publications"] += 1
                    counts["preserved_existing_associations"] += 1
                    results.append(
                        {
                            "index": idx,
                            "classification": classification,
                            "action": "PRESERVED_EXISTING_ASSOCIATION",
                            "publication_id": str(target_pub_id),
                            "association_id": str(existing.id),
                            "approval_status": existing.approval_status,
                            "is_removed": existing.is_removed,
                            "errors": [],
                        }
                    )
                    continue
                counts["errors"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "ERROR",
                        "errors": ["Faculty association already exists."],
                    }
                )
                continue
            if constraint == "uq_pub_author_position":
                counts["errors"] += 1
                results.append(
                    {
                        "index": idx,
                        "classification": classification,
                        "action": "ERROR",
                        "errors": ["Author position concurrently claimed."],
                    }
                )
                continue
            raise

        if outcome["action"] == "PRESERVED_EXISTING_ASSOCIATION":
            counts["reused_publications"] += 1
            counts["preserved_existing_associations"] += 1
        elif outcome["action"] == "SKIPPED":
            counts["skipped_unconfirmed_candidates"] += 1
        else:
            counts["reused_publications"] += 1
            counts["created_pending_associations"] += outcome.get(
                "created_pending_count", 0
            )
        results.append(
            {
                "index": idx,
                "classification": classification,
                **outcome,
            }
        )

    return {**counts, "items": results}
