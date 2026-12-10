"""External metadata enrichment provider clients (Crossref and OpenAlex)."""

from __future__ import annotations

import datetime
import re
from typing import Any
from urllib.parse import quote

import httpx
from django.conf import settings

from .models import MetadataSource, VenueType
from .services import normalize_doi

PROVIDER_TIMEOUT_SECONDS = 8.0
MAX_QUERY_RESULTS = 5

_JATS_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

_CROSSREF_TYPE_MAP = {
    "journal-article": VenueType.JOURNAL,
    "proceedings-article": VenueType.CONFERENCE,
    "book-chapter": VenueType.BOOK_CHAPTER,
    "patent": VenueType.PATENT,
}

_OPENALEX_TYPE_MAP = {
    "article": VenueType.JOURNAL,
    "journal-article": VenueType.JOURNAL,
    "proceedings-article": VenueType.CONFERENCE,
    "conference": VenueType.CONFERENCE,
    "book-chapter": VenueType.BOOK_CHAPTER,
    "patent": VenueType.PATENT,
}


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    return cleaned or None


def _parse_iso_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        parsed = datetime.date.fromisoformat(raw[:10])
    except ValueError:
        return None
    return parsed.isoformat()


def _clean_abstract_jats(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = _JATS_TAG_RE.sub(" ", value)
    cleaned = _WHITESPACE_RE.sub(" ", stripped).strip()
    return cleaned or None


def _reconstruct_openalex_abstract(inverted_index: Any) -> str | None:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    for token, indices in inverted_index.items():
        if not isinstance(token, str) or not isinstance(indices, list):
            continue
        for idx in indices:
            if isinstance(idx, int) and idx >= 0:
                positions.append((idx, token))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    text = _WHITESPACE_RE.sub(" ", " ".join(word for _, word in positions)).strip()
    return text or None


def _extract_crossref_date(item: dict[str, Any]) -> tuple[int | None, str | None]:
    for key in ("published-print", "published-online", "issued", "created"):
        part_container = item.get(key)
        if not isinstance(part_container, dict):
            continue
        date_parts = part_container.get("date-parts")
        if not isinstance(date_parts, list) or not date_parts:
            continue
        first = date_parts[0]
        if not isinstance(first, list) or not first:
            continue
        year = first[0] if isinstance(first[0], int) and first[0] >= 1 else None
        if year is None:
            continue
        pub_date = None
        if len(first) >= 3 and all(isinstance(v, int) for v in first[:3]):
            try:
                pub_date = datetime.date(first[0], first[1], first[2]).isoformat()
            except ValueError:
                pub_date = None
        return year, pub_date
    return None, None


class CrossrefClient:
    """Thin, fault-tolerant Crossref REST API client."""

    BASE_URL = "https://api.crossref.org/works"

    def __init__(self, timeout: float = PROVIDER_TIMEOUT_SECONDS) -> None:
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        mailto = getattr(settings, "CROSSREF_MAILTO", "") or ""
        ua = f"ResearchLens/1.0 (mailto:{mailto})" if mailto else "ResearchLens/1.0"
        return {"User-Agent": ua, "Accept": "application/json"}

    def search(
        self,
        *,
        doi: str | None = None,
        query: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        mailto = getattr(settings, "CROSSREF_MAILTO", "") or ""
        params: dict[str, Any] = {}
        if mailto:
            params["mailto"] = mailto

        if doi:
            url = f"{self.BASE_URL}/{quote(doi, safe='')}"
        elif query:
            url = self.BASE_URL
            params["query.bibliographic"] = query
            params["rows"] = MAX_QUERY_RESULTS
        else:
            return [], None

        try:
            with httpx.Client(timeout=self.timeout, headers=self._headers()) as client:
                response = client.get(url, params=params)
        except httpx.TimeoutException:
            return [], "Crossref request timed out."
        except httpx.HTTPError:
            return [], "Crossref request failed due to a network error."

        if response.status_code == 404:
            return [], None
        if response.status_code >= 400:
            return [], f"Crossref returned HTTP {response.status_code}."

        try:
            payload = response.json()
        except ValueError:
            return [], "Crossref returned malformed JSON."

        if not isinstance(payload, dict):
            return [], "Crossref returned an unexpected response structure."

        message = payload.get("message")
        if not isinstance(message, dict):
            return [], "Crossref returned an unexpected response structure."

        if doi:
            raw_items = [message] if message else []
        else:
            items = message.get("items")
            if not isinstance(items, list):
                return [], "Crossref returned an unexpected response structure."
            raw_items = [item for item in items if isinstance(item, dict)]

        candidates = [self._normalize_item(item) for item in raw_items]
        return [c for c in candidates if c.get("title")], None

    def _normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        titles = item.get("title")
        title = _clean_str(titles[0]) if isinstance(titles, list) and titles else None
        raw_doi = _clean_str(item.get("DOI"))
        normalized_doi_val = normalize_doi(raw_doi)
        year, pub_date = _extract_crossref_date(item)

        containers = item.get("container-title")
        venue_name = (
            _clean_str(containers[0])
            if isinstance(containers, list) and containers
            else None
        )

        raw_type = _clean_str(item.get("type"))
        venue_type = (
            _CROSSREF_TYPE_MAP.get(raw_type.lower(), VenueType.OTHER)
            if raw_type
            else None
        )

        subjects = item.get("subject")
        keywords = (
            [k for s in subjects if (k := _clean_str(s))]
            if isinstance(subjects, list)
            else []
        )

        resource_url = None
        resource = item.get("resource")
        if isinstance(resource, dict):
            primary = resource.get("primary")
            if isinstance(primary, dict):
                resource_url = _clean_str(primary.get("URL"))
        paper_url = _clean_str(item.get("URL")) or resource_url

        if normalized_doi_val:
            source_url = f"https://api.crossref.org/works/{quote(normalized_doi_val, safe='')}"
        else:
            source_url = paper_url or ""

        authors: list[dict[str, Any]] = []
        raw_authors = item.get("author")
        if isinstance(raw_authors, list):
            for entry in raw_authors:
                if not isinstance(entry, dict):
                    continue
                given = _clean_str(entry.get("given"))
                family = _clean_str(entry.get("family"))
                name = _clean_str(entry.get("name"))
                full_name = " ".join(part for part in (given, family) if part) or name
                if full_name:
                    authors.append(
                        {
                            "author_name": full_name,
                            "author_position": len(authors) + 1,
                        }
                    )

        return {
            "title": title,
            "doi": normalized_doi_val or raw_doi,
            "abstract": _clean_abstract_jats(item.get("abstract")),
            "publication_year": year,
            "publication_date": pub_date,
            "venue_name": venue_name,
            "venue_type": venue_type,
            "publisher": _clean_str(item.get("publisher")),
            "keywords": keywords,
            "paper_url": paper_url,
            "source_url": source_url,
            "metadata_source": MetadataSource.CROSSREF,
            "authors": authors,
        }


class OpenAlexClient:
    """Thin, fault-tolerant OpenAlex REST API client."""

    BASE_URL = "https://api.openalex.org/works"

    def __init__(self, timeout: float = PROVIDER_TIMEOUT_SECONDS) -> None:
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
        ua = f"ResearchLens/1.0 (mailto:{mailto})" if mailto else "ResearchLens/1.0"
        return {"User-Agent": ua, "Accept": "application/json"}

    def search(
        self,
        *,
        doi: str | None = None,
        query: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
        params: dict[str, Any] = {}
        if mailto:
            params["mailto"] = mailto

        if doi:
            url = f"{self.BASE_URL}/https://doi.org/{quote(doi, safe='/')}"
        elif query:
            url = self.BASE_URL
            params["search"] = query
            params["per-page"] = MAX_QUERY_RESULTS
        else:
            return [], None

        try:
            with httpx.Client(timeout=self.timeout, headers=self._headers()) as client:
                response = client.get(url, params=params)
        except httpx.TimeoutException:
            return [], "OpenAlex request timed out."
        except httpx.HTTPError:
            return [], "OpenAlex request failed due to a network error."

        if response.status_code == 404:
            return [], None
        if response.status_code >= 400:
            return [], f"OpenAlex returned HTTP {response.status_code}."

        try:
            payload = response.json()
        except ValueError:
            return [], "OpenAlex returned malformed JSON."

        if not isinstance(payload, dict):
            return [], "OpenAlex returned an unexpected response structure."

        if doi:
            raw_items = [payload] if payload.get("id") or payload.get("title") else []
        else:
            results = payload.get("results")
            if not isinstance(results, list):
                return [], "OpenAlex returned an unexpected response structure."
            raw_items = [item for item in results if isinstance(item, dict)]

        candidates = [self._normalize_item(item) for item in raw_items]
        return [c for c in candidates if c.get("title")], None

    def _normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        title = _clean_str(item.get("title")) or _clean_str(item.get("display_name"))
        raw_doi = _clean_str(item.get("doi"))
        normalized_doi_val = normalize_doi(raw_doi)

        raw_year = item.get("publication_year")
        year = raw_year if isinstance(raw_year, int) and raw_year >= 1 else None
        pub_date = _parse_iso_date(item.get("publication_date"))

        primary_location = item.get("primary_location")
        source = (
            primary_location.get("source")
            if isinstance(primary_location, dict)
            else None
        )
        source_dict = source if isinstance(source, dict) else {}

        venue_name = _clean_str(source_dict.get("display_name"))
        publisher = _clean_str(source_dict.get("host_organization_name"))

        raw_type = _clean_str(item.get("type"))
        venue_type = (
            _OPENALEX_TYPE_MAP.get(raw_type.lower(), VenueType.OTHER)
            if raw_type
            else None
        )

        keywords: list[str] = []
        for field_name in ("topics", "concepts", "keywords"):
            entries = item.get(field_name)
            if isinstance(entries, list) and entries:
                for entry in entries[:10]:
                    if isinstance(entry, dict):
                        label = _clean_str(entry.get("display_name"))
                        if label and label not in keywords:
                            keywords.append(label)
                if keywords:
                    break

        landing_url = (
            _clean_str(primary_location.get("landing_page_url"))
            if isinstance(primary_location, dict)
            else None
        )
        paper_url = landing_url or (
            f"https://doi.org/{normalized_doi_val}" if normalized_doi_val else None
        )
        source_url = _clean_str(item.get("id")) or ""

        authors: list[dict[str, Any]] = []
        raw_authorships = item.get("authorships")
        if isinstance(raw_authorships, list):
            for entry in raw_authorships:
                if not isinstance(entry, dict):
                    continue
                author_obj = entry.get("author")
                display_name = (
                    _clean_str(author_obj.get("display_name"))
                    if isinstance(author_obj, dict)
                    else None
                )
                if not display_name:
                    display_name = _clean_str(entry.get("raw_author_name"))
                if display_name:
                    authors.append(
                        {
                            "author_name": display_name,
                            "author_position": len(authors) + 1,
                        }
                    )

        return {
            "title": title,
            "doi": normalized_doi_val or raw_doi,
            "abstract": _reconstruct_openalex_abstract(
                item.get("abstract_inverted_index")
            ),
            "publication_year": year,
            "publication_date": pub_date,
            "venue_name": venue_name,
            "venue_type": venue_type,
            "publisher": publisher,
            "keywords": keywords,
            "paper_url": paper_url,
            "source_url": source_url,
            "metadata_source": MetadataSource.OPENALEX,
            "authors": authors,
        }


def search_enrichment_candidates(
    *,
    doi: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    """Query Crossref and OpenAlex without writing to the database.

    When both `doi` and `query` are provided and `doi` normalizes to a
    non-empty value, DOI lookup is preferred for deterministic matching.
    """
    normalized_doi_val = normalize_doi(doi)
    cleaned_query = _clean_str(query)

    lookup_doi = normalized_doi_val
    lookup_query = None if lookup_doi else cleaned_query

    crossref_candidates, crossref_warning = CrossrefClient().search(
        doi=lookup_doi,
        query=lookup_query,
    )
    openalex_candidates, openalex_warning = OpenAlexClient().search(
        doi=lookup_doi,
        query=lookup_query,
    )

    warnings: list[dict[str, str]] = []
    if crossref_warning:
        warnings.append({"provider": MetadataSource.CROSSREF, "message": crossref_warning})
    if openalex_warning:
        warnings.append({"provider": MetadataSource.OPENALEX, "message": openalex_warning})

    return {
        "search_mode": "doi" if lookup_doi else "query",
        "candidates": crossref_candidates + openalex_candidates,
        "warnings": warnings,
    }
