"""Deterministic text builders and content hashing for publication and faculty embeddings."""

from __future__ import annotations

import hashlib
from typing import Any


def _clean_text(value: Any) -> str:
    """Normalize whitespace while preserving Unicode and special characters."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).strip()


def _clean_keywords(raw_keywords: Any) -> str:
    """Format a list/tuple of keyword strings without exposing raw JSON or Python reprs."""
    if not isinstance(raw_keywords, (list, tuple)):
        return ""
    cleaned_items: list[str] = []
    seen: set[str] = set()
    for item in raw_keywords:
        if not isinstance(item, str):
            continue
        cleaned = _clean_text(item)
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned_items.append(cleaned)
    return ", ".join(cleaned_items)


def build_publication_embedding_text(publication: Any) -> str:
    """Build deterministic labeled text for a Publication record.

    Uses only Title, Abstract, Keywords, and Venue name.
    Skips NULL/empty fields and never invents missing values.
    """
    sections: list[str] = []

    title = _clean_text(getattr(publication, "title", None))
    if title:
        sections.append(f"Title: {title}")

    abstract = _clean_text(getattr(publication, "abstract", None))
    if abstract:
        sections.append(f"Abstract: {abstract}")

    keywords = _clean_keywords(getattr(publication, "keywords", None))
    if keywords:
        sections.append(f"Keywords: {keywords}")

    venue_name = _clean_text(getattr(publication, "venue_name", None))
    if venue_name:
        sections.append(f"Venue: {venue_name}")

    return "\n\n".join(sections)


def build_faculty_embedding_text(faculty_profile: Any) -> str:
    """Build deterministic labeled text for a FacultyProfile record.

    Uses only Full name, Designation, Qualifications, and Research interests.
    Explicitly excludes login/institutional emails, IDs, and administrative metadata.
    """
    sections: list[str] = []

    full_name = _clean_text(getattr(faculty_profile, "full_name", None))
    if full_name:
        sections.append(f"Name: {full_name}")

    designation = _clean_text(getattr(faculty_profile, "designation", None))
    if designation:
        sections.append(f"Designation: {designation}")

    qualifications = _clean_text(getattr(faculty_profile, "qualifications", None))
    if qualifications:
        sections.append(f"Qualifications: {qualifications}")

    research_interests = _clean_text(getattr(faculty_profile, "research_interests", None))
    if research_interests:
        sections.append(f"Research Interests: {research_interests}")

    return "\n\n".join(sections)


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 encoded embedding input text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()
