"""Normalization helpers for scraped DDU faculty directory records."""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

_WHITESPACE_RE = re.compile(r"\s+")

_DEPARTMENT_MAP = {
    "ce": "CE",
    "computer engineering": "CE",
    "department of computer engineering": "CE",
    "it": "IT",
    "information technology": "IT",
    "department of information technology": "IT",
    "ec": "EC",
    "electronics & communication": "EC",
    "electronics and communication": "EC",
    "mech": "MECH",
    "mechanical engineering": "MECH",
    "civil": "CIVIL",
    "civil engineering": "CIVIL",
    "chem": "CHEM",
    "chemical engineering": "CHEM",
}


def clean_whitespace(value: str | None) -> str | None:
    """Collapse internal whitespace and strip outer whitespace; return None if empty."""
    if not isinstance(value, str):
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    return cleaned or None


def normalize_empty(value: str | None) -> str | None:
    """Convert blank/whitespace-only strings to None."""
    return clean_whitespace(value)


def normalize_name(value: str | None) -> str | None:
    """Clean whitespace in faculty names without altering name meaning."""
    return clean_whitespace(value)


def normalize_designation(value: str | None) -> str | None:
    """Clean whitespace in academic designations."""
    return clean_whitespace(value)


def normalize_email(value: str | None) -> str | None:
    """Trim whitespace, strip mailto: prefix, and lowercase an email address."""
    cleaned = clean_whitespace(value)
    if not cleaned:
        return None
    if cleaned.lower().startswith("mailto:"):
        cleaned = cleaned[7:].strip()
    cleaned = cleaned.lower()
    return cleaned or None


def normalize_url(value: str | None) -> str | None:
    """Normalize HTTP/HTTPS URL whitespace and scheme/host casing."""
    cleaned = clean_whitespace(value)
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        return cleaned
    normalized = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
    )
    return urlunparse(normalized)


def normalize_department(value: str | None) -> str | None:
    """Map known DDU department names/codes to canonical department codes."""
    cleaned = clean_whitespace(value)
    if not cleaned:
        return None
    mapped = _DEPARTMENT_MAP.get(cleaned.lower())
    return mapped or cleaned.upper()
