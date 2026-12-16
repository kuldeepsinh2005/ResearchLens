"""HTML fetching and extraction for public DDU faculty directory pages."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

from bs4 import BeautifulSoup

try:
    import requests as _http_requests
except ImportError:  # pragma: no cover - fallback when only httpx is installed
    _http_requests = None

import httpx

from .normalizers import (
    clean_whitespace,
    normalize_department,
    normalize_designation,
    normalize_email,
    normalize_name,
    normalize_url,
)

DEFAULT_USER_AGENT = (
    "ResearchLensFacultySeedBot/1.0 (+https://www.ddu.ac.in; academic-repository-seeding)"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])([A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,6})(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
_ORCID_RE = re.compile(r"(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])\b", re.I)
_AICTE_ID_RE = re.compile(r"^\d{1,4}-\d{6,14}$")
_SPLIT_PROFESSOR_RE = re.compile(r"^professor\b[\s,;:-]*(.*)$", re.IGNORECASE)
_IGNORED_EXTENSIONS = (
    ".pdf",
    ".doc",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".zip",
)
_SCHOLAR_HOST_RE = re.compile(
    r"^scholar\.google\.(?:com(?:\.[a-z]{2})?|co\.[a-z]{2}|[a-z]{2,3})$"
)

_LAST_FETCH_TS = 0.0


def _is_google_scholar_host(hostname: str | None) -> bool:
    host = (hostname or "").strip().lower().rstrip(".")
    return bool(_SCHOLAR_HOST_RE.match(host))


def _normalize_institutional_host(hostname: str | None) -> str:
    host = (hostname or "").strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_valid_orcid_checksum(orcid_hyphenated: str) -> bool:
    """Validate 16-digit ORCID (with hyphens) via ISO 7064 MOD 11-2."""
    compact = orcid_hyphenated.replace("-", "")
    if len(compact) != 16 or not compact[:15].isdigit():
        return False
    total = 0
    for ch in compact[:15]:
        total = (total + int(ch)) * 2
    remainder = total % 11
    result = (12 - remainder) % 11
    expected = "X" if result == 10 else str(result)
    return compact[15].upper() == expected


class ScraperFetchError(Exception):
    """Raised when an HTTP fetch fails or returns a non-success status."""


def fetch_html(
    url: str,
    *,
    timeout: float = 15.0,
    min_delay: float = 1.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> str:
    """Fetch HTML from a public URL with polite rate limiting and timeout."""
    global _LAST_FETCH_TS
    elapsed = time.monotonic() - _LAST_FETCH_TS
    if _LAST_FETCH_TS > 0 and elapsed < min_delay:
        time.sleep(min_delay - elapsed)

    headers = {"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml"}
    try:
        if _http_requests is not None:
            resp = _http_requests.get(url, headers=headers, timeout=timeout)
            _LAST_FETCH_TS = time.monotonic()
            if resp.status_code >= 400:
                raise ScraperFetchError(f"HTTP {resp.status_code} while fetching {url}")
            return resp.text
        with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
            resp = client.get(url)
            _LAST_FETCH_TS = time.monotonic()
            if resp.status_code >= 400:
                raise ScraperFetchError(f"HTTP {resp.status_code} while fetching {url}")
            return resp.text
    except ScraperFetchError:
        raise
    except Exception as exc:
        raise ScraperFetchError(f"Failed to fetch {url}: {exc}") from exc


def _extract_scholar_id(scholar_url: str | None) -> str | None:
    if not scholar_url:
        return None
    parsed = urlparse(scholar_url)
    qs = parse_qs(parsed.query)
    user_vals = qs.get("user")
    if user_vals and user_vals[0].strip():
        return user_vals[0].strip()
    return None


def _extract_from_container(
    container,
    *,
    department_code: str,
    source_url: str | None,
) -> dict[str, Any] | None:
    name_el = container.select_one(
        ".faculty-member-name, .faculty-name, .name, h2, h3, h4, strong, [data-field='name'], td.name"
    )
    full_name = normalize_name(name_el.get_text(" ", strip=True) if name_el else None)
    if not full_name:
        return None

    desig_el = container.select_one(
        ".faculty-member-designation, .designation, .faculty-designation, .role, [data-field='designation'], td.designation"
    )
    designation = normalize_designation(
        desig_el.get_text(" ", strip=True) if desig_el else None
    )

    dept_el = container.select_one(
        ".faculty-member-meta-item--dept span, .faculty-member-meta-item--dept, .department, [data-field='department']"
    )
    extracted_dept = normalize_department(
        dept_el.get_text(" ", strip=True) if dept_el else None
    )
    department = extracted_dept or department_code

    edu_el = container.select_one(".faculty-member-meta-item--edu span, .faculty-member-meta-item--edu")
    qualifications = clean_whitespace(edu_el.get_text(" ", strip=True)) if edu_el else None

    if designation and designation.lower() in {"assistant", "associate"} and qualifications:
        split_match = _SPLIT_PROFESSOR_RE.match(qualifications)
        if split_match:
            designation = normalize_designation(f"{designation} Professor")
            qualifications = clean_whitespace(split_match.group(1))

    exp_el = container.select_one(".faculty-member-meta-item--exp span, .faculty-member-meta-item--exp")
    experience = clean_whitespace(exp_el.get_text(" ", strip=True)) if exp_el else None

    aicte_el = container.select_one(".faculty-member-meta-item--aicte span, .faculty-member-meta-item--aicte")
    raw_aicte = clean_whitespace(aicte_el.get_text(" ", strip=True)) if aicte_el else None
    aicte_candidate = (
        clean_whitespace(re.sub(r"^aicte\s*id\s*:?\s*", "", raw_aicte, flags=re.IGNORECASE))
        if raw_aicte
        else None
    )
    aicte_id = aicte_candidate if (aicte_candidate and _AICTE_ID_RE.match(aicte_candidate)) else None

    ftype_el = container.select_one(".faculty-type-badge")
    faculty_type = clean_whitespace(ftype_el.get_text(" ", strip=True)) if ftype_el else None

    photo_url = None
    photo_el = container.select_one(
        "img.faculty-member-photo[src], .faculty-member-photo img[src], img.faculty-member-photo[data-src]"
    )
    if photo_el:
        raw_src = clean_whitespace(photo_el.get("src") or photo_el.get("data-src"))
        if raw_src and not raw_src.lower().startswith("data:"):
            abs_photo = urljoin(source_url, raw_src) if source_url else raw_src
            parsed_photo = urlparse(abs_photo)
            if parsed_photo.scheme.lower() in ("http", "https") and parsed_photo.netloc:
                photo_url = normalize_url(abs_photo)

    institutional_email = None
    mailto_el = container.select_one("a.faculty-member-email[href^='mailto:'], a[href^='mailto:']")
    if mailto_el:
        institutional_email = normalize_email(mailto_el.get("href"))
    if not institutional_email:
        email_el = container.select_one(".faculty-member-email, .email, [data-field='email']")
        if email_el:
            match = _EMAIL_RE.search(email_el.get_text(" ", strip=True))
            if match:
                institutional_email = normalize_email(match.group(0))
    if not institutional_email:
        match = _EMAIL_RE.search(container.get_text(" ", strip=True))
        if match:
            institutional_email = normalize_email(match.group(0))

    official_profile_url = None
    scholar_profile_url = None
    orcid = None
    expected_institutional_host = (
        _normalize_institutional_host(urlparse(source_url).hostname) if source_url else ""
    )
    normalized_source_url = (
        urlparse(source_url)._replace(fragment="").geturl().rstrip("/") if source_url else ""
    )

    for link in container.select("a[href]"):
        href = clean_whitespace(link.get("href"))
        if not href or href.startswith("#"):
            continue
        lower_href = href.lower()
        if lower_href.startswith(("mailto:", "javascript:", "tel:", "data:")):
            continue

        abs_url = urljoin(source_url, href) if source_url else href
        parsed_abs = urlparse(abs_url)
        if parsed_abs.scheme.lower() not in ("http", "https") or not parsed_abs.netloc:
            continue

        path_lower = parsed_abs.path.lower()
        if path_lower.endswith(_IGNORED_EXTENSIONS):
            continue

        host_lower = (parsed_abs.hostname or "").strip().lower().rstrip(".")
        if _is_google_scholar_host(host_lower):
            if not scholar_profile_url:
                scholar_profile_url = normalize_url(abs_url)
            continue
        if host_lower == "orcid.org" or host_lower.endswith(".orcid.org"):
            if not orcid:
                m = _ORCID_RE.search(abs_url)
                if m and _is_valid_orcid_checksum(m.group(1)):
                    orcid = m.group(1).upper()
            continue

        if not official_profile_url and expected_institutional_host:
            if _normalize_institutional_host(host_lower) != expected_institutional_host:
                continue
            comparable_abs = parsed_abs._replace(fragment="").geturl().rstrip("/")
            if comparable_abs == normalized_source_url:
                continue
            link_classes = " ".join(link.get("class", [])).lower()
            if "breadcrumb" in link_classes or link.find_parent("nav") is not None:
                continue
            link_text = link.get_text(" ", strip=True).lower()
            is_profile_hint = (
                "profile" in link_classes
                or "profile" in link_text
                or "faculty" in path_lower
                or "profile" in path_lower
            )
            if is_profile_hint:
                official_profile_url = normalize_url(abs_url)

    if not orcid:
        for m in _ORCID_RE.finditer(container.get_text(" ", strip=True)):
            if _is_valid_orcid_checksum(m.group(1)):
                orcid = m.group(1).upper()
                break

    scholar_id = _extract_scholar_id(scholar_profile_url)

    return {
        "full_name": full_name,
        "designation": designation,
        "department": department,
        "qualifications": qualifications,
        "experience": experience,
        "aicte_id": aicte_id,
        "faculty_type": faculty_type,
        "institutional_email": institutional_email,
        "official_profile_url": official_profile_url,
        "photo_url": photo_url,
        "scholar_profile_url": scholar_profile_url,
        "scholar_id": scholar_id,
        "orcid": orcid,
        "source_url": source_url,
    }


def extract_faculty_from_html(
    html: str,
    *,
    department: str,
    source_url: str | None = None,
) -> list[dict[str, Any]]:
    """Parse faculty records from a DDU department directory HTML document."""
    if not isinstance(html, str) or not html.strip():
        return []

    dept_code = normalize_department(department) or department.strip().upper()
    soup = BeautifulSoup(html, "html.parser")

    containers = soup.select(".faculty-member-card")
    if not containers:
        containers = soup.select(
            ".faculty-card, .faculty-member, article.faculty, tr.faculty-row, [data-faculty]"
        )
    if not containers:
        # Generic fallback: table body rows or list items containing at least a heading/email
        containers = soup.select("table tbody tr")

    records: list[dict[str, Any]] = []
    for container in containers:
        extracted = _extract_from_container(
            container,
            department_code=dept_code,
            source_url=source_url,
        )
        if extracted is not None:
            records.append(extracted)
    return records
