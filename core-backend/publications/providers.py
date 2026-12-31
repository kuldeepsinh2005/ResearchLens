"""External metadata enrichment provider clients (Crossref and OpenAlex)."""

from __future__ import annotations

import contextlib
import contextvars
import datetime
from email.utils import parsedate_to_datetime
import logging
import math
import re
import time
from typing import Any
from urllib.parse import quote

import httpx
from django.conf import settings
from rest_framework.exceptions import ValidationError as DrfValidationError

from faculty.identifiers import normalize_openalex_id, normalize_orcid

from .models import MetadataSource, VenueType
from .services import _unescape_text_entities, normalize_abstract_text, normalize_doi, normalize_title

PROVIDER_CONNECT_TIMEOUT_SECONDS = 3.0
PROVIDER_TIMEOUT_SECONDS = 8.0
MAX_QUERY_RESULTS = 10
MAX_RETRY_AFTER_WAIT_SECONDS = 3.0
SUPPORTED_ENRICHMENT_PROVIDERS = (MetadataSource.CROSSREF, MetadataSource.OPENALEX)


def _build_provider_timeout(timeout: float | httpx.Timeout) -> httpx.Timeout:
    if isinstance(timeout, httpx.Timeout):
        return timeout
    read_s = max(0.5, float(timeout))
    connect_s = min(PROVIDER_CONNECT_TIMEOUT_SECONDS, read_s)
    return httpx.Timeout(connect=connect_s, read=read_s, write=connect_s, pool=connect_s)

logger = logging.getLogger(__name__)

_active_provider_stats: contextvars.ContextVar[dict[str, int] | None] = (
    contextvars.ContextVar("active_provider_stats", default=None)
)

_active_provider_results: contextvars.ContextVar[list[dict[str, Any]] | None] = (
    contextvars.ContextVar("active_provider_results", default=None)
)

_active_http_clients: contextvars.ContextVar[dict[str, httpx.Client] | None] = (
    contextvars.ContextVar("active_http_clients", default=None)
)


@contextlib.contextmanager
def enrichment_http_client(timeout: float = PROVIDER_TIMEOUT_SECONDS):
    """Provide request-scoped httpx.Client instances reused per provider and always closed."""
    client_timeout = _build_provider_timeout(timeout)
    with contextlib.ExitStack() as stack:
        clients = {
            MetadataSource.CROSSREF: stack.enter_context(
                httpx.Client(timeout=client_timeout, headers=CrossrefClient(timeout=timeout)._headers())
            ),
            MetadataSource.OPENALEX: stack.enter_context(
                httpx.Client(timeout=client_timeout, headers=OpenAlexClient(timeout=timeout)._headers())
            ),
        }
        token = _active_http_clients.set(clients)
        try:
            yield clients
        finally:
            _active_http_clients.reset(token)


@contextlib.contextmanager
def collect_provider_stats():
    """Collect per-request provider metrics within the current context."""
    stats = {
        "requests": 0,
        "success": 0,
        "empty": 0,
        "failures": 0,
        "http_429": 0,
        "timeouts": 0,
    }
    token = _active_provider_stats.set(stats)
    try:
        yield stats
    finally:
        _active_provider_stats.reset(token)


def _parse_retry_after_seconds(raw_value: str | None) -> float | None:
    """Parse HTTP Retry-After header supporting delta-seconds and HTTP-date formats."""
    if not raw_value:
        return None
    stripped = raw_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError, IndexError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        return max(0.0, (dt - now_utc).total_seconds())
    if seconds < 0 or math.isnan(seconds) or math.isinf(seconds):
        return None
    return seconds


def _classify_provider_outcome(
    *,
    outcome: str,
    status_code: int | None,
    exception_type: str | None,
) -> tuple[str, bool]:
    """Map internal request outcome to structured stage 2.2 outcome and retryable flag."""
    if outcome == "success":
        return "SUCCESS", False
    if outcome == "empty":
        return "EMPTY", False
    if status_code == 429:
        return "RATE_LIMITED", True
    if exception_type and "Timeout" in exception_type:
        return "TIMEOUT", True
    if status_code is not None and 400 <= status_code < 500:
        return "PERMANENT_ERROR", False
    return "TRANSIENT_ERROR", True


def _parse_crossref_interval_seconds(raw_value: str | None) -> float | None:
    """Parse Crossref X-Rate-Limit-Interval header (e.g. '1s', '2s', '500ms')."""
    if not raw_value:
        return None
    val = raw_value.strip().lower()
    if val.endswith("ms"):
        try:
            ms = float(val[:-2])
            return ms / 1000.0 if ms >= 0 else None
        except ValueError:
            return None
    if val.endswith("s"):
        try:
            secs = float(val[:-1])
            return secs if secs >= 0 else None
        except ValueError:
            return None
    return _parse_retry_after_seconds(val)


def _extract_openalex_429_info(response: Any) -> dict[str, Any]:
    """Inspect OpenAlex HTTP 429 headers and JSON body to distinguish per-second vs daily budget."""
    headers = getattr(response, "headers", None) or {}
    retry_after_secs = _parse_retry_after_seconds(headers.get("Retry-After"))
    reset_secs = _parse_retry_after_seconds(headers.get("X-RateLimit-Reset"))
    reason = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            reason = str(body.get("reason") or body.get("error") or "").strip().lower()
    except (ValueError, TypeError, AttributeError):
        reason = ""

    is_daily_budget = "daily_budget" in reason or "daily" in reason
    if is_daily_budget:
        wait_secs = reset_secs if reset_secs is not None else retry_after_secs
        if wait_secs is not None and wait_secs > 0:
            cooldown_reason = "DAILY_BUDGET_EXHAUSTED"
            msg = "OpenAlex daily API budget exhausted (HTTP 429). Retry after daily reset."
        else:
            wait_secs = None
            cooldown_reason = "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
            msg = (
                "OpenAlex daily API budget exhausted (HTTP 429). "
                "The provider did not return a reset time; retry is disabled."
            )
    else:
        wait_secs = retry_after_secs
        cooldown_reason = "RATE_LIMITED_PER_SECOND"
        msg = "OpenAlex rate limit exceeded (HTTP 429). Please wait before retrying."

    return {
        "cooldown_reason": cooldown_reason,
        "retry_after_seconds": wait_secs,
        "rate_limit_reset_seconds": reset_secs,
        "rate_limit_remaining": headers.get("X-RateLimit-Remaining"),
        "is_daily_budget": is_daily_budget,
        "message": msg,
    }


def _extract_crossref_429_info(response: Any) -> dict[str, Any]:
    """Inspect Crossref HTTP 429 headers (polite/public pool, interval, concurrency, Retry-After)."""
    headers = getattr(response, "headers", None) or {}
    retry_after_secs = _parse_retry_after_seconds(headers.get("Retry-After"))
    interval_secs = _parse_crossref_interval_seconds(headers.get("X-Rate-Limit-Interval"))
    pool = (headers.get("x-api-pool") or headers.get("X-Api-Pool") or "").strip().lower() or None
    wait_secs = retry_after_secs if retry_after_secs is not None else interval_secs
    msg = "Crossref rate limit exceeded (HTTP 429)."
    if pool:
        msg = f"Crossref rate limit exceeded in {pool} pool (HTTP 429)."
    return {
        "cooldown_reason": "RATE_LIMITED",
        "retry_after_seconds": wait_secs,
        "api_pool": pool,
        "rate_limit_limit": headers.get("X-Rate-Limit-Limit"),
        "rate_limit_interval": headers.get("X-Rate-Limit-Interval"),
        "concurrency_limit": headers.get("X-Concurrency-Limit"),
        "is_daily_budget": False,
        "message": msg,
    }


def compute_provider_retry_cooldown(
    *,
    provider: str,
    attempt: int,
    outcome: str,
    retry_after_seconds: float | None = None,
    cooldown_reason: str = "",
) -> tuple[float | None, str]:
    """Return (cooldown_seconds, reason) for a provider using bounded exponential backoff.

    - Crossref: base 3s, capped 30s (`3, 6, 12, 24, 30`), or Retry-After if larger.
    - OpenAlex: base 4s, capped 60s (`4, 8, 16, 32, 60`), or Retry-After / daily reset.
    - OpenAlex daily_budget without a valid reset time returns (None, "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET")
      rather than inventing a fixed reset duration.
    """
    safe_attempt = max(1, int(attempt))
    if provider == MetadataSource.OPENALEX:
        base_backoff = min(60.0, 4.0 * (2 ** (safe_attempt - 1)))
    else:
        base_backoff = min(30.0, 3.0 * (2 ** (safe_attempt - 1)))

    if outcome == "RATE_LIMITED":
        if cooldown_reason == "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET":
            return None, "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
        if cooldown_reason == "DAILY_BUDGET_EXHAUSTED":
            if retry_after_seconds is not None and retry_after_seconds > 0:
                return max(base_backoff, retry_after_seconds), "DAILY_BUDGET_EXHAUSTED"
            return None, "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET"
        wait = (
            retry_after_seconds
            if retry_after_seconds is not None and retry_after_seconds > 0
            else base_backoff
        )
        reason = cooldown_reason or "RATE_LIMITED_PER_SECOND"
        return max(base_backoff, wait), reason

    if outcome == "TIMEOUT":
        return base_backoff, "TIMEOUT_BACKOFF"
    if outcome == "TRANSIENT_ERROR":
        return base_backoff, "TRANSIENT_BACKOFF"
    return base_backoff, "COOLDOWN"


def _record_provider_event(
    *,
    provider: str,
    search_mode: str,
    duration_ms: float,
    status_code: int | None,
    exception_type: str | None,
    outcome: str,
    retry_after: str | None = None,
    retry_count: int = 0,
    retry_attempt: int = 0,
    retry_deferred: bool = False,
    retry_after_action: str = "none",
    message: str | None = None,
    cooldown_reason: str = "",
    retry_after_seconds_override: float | None = None,
    auth_enabled: bool | None = None,
    rate_limit_remaining: Any = None,
    rate_limit_reset_seconds: float | None = None,
) -> None:
    structured_outcome, retryable = _classify_provider_outcome(
        outcome=outcome,
        status_code=status_code,
        exception_type=exception_type,
    )
    retry_after_seconds = (
        retry_after_seconds_override
        if retry_after_seconds_override is not None
        else (_parse_retry_after_seconds(retry_after) if status_code == 429 else None)
    )

    stats = _active_provider_stats.get()
    if stats is not None:
        stats["requests"] += 1
        if outcome == "success":
            stats["success"] += 1
        elif outcome == "empty":
            stats["empty"] += 1
        else:
            stats["failures"] += 1
        if status_code == 429:
            stats["http_429"] += 1
        if exception_type and "Timeout" in exception_type:
            stats["timeouts"] += 1

    collector = _active_provider_results.get()
    if collector is not None:
        collector.append(
            {
                "provider": provider,
                "outcome": structured_outcome,
                "retryable": retryable,
                "message": message,
                "status_code": status_code,
                "retry_after_seconds": retry_after_seconds,
                "retry_deferred": retry_deferred,
                "cooldown_reason": cooldown_reason,
                "duration_ms": round(duration_ms, 1),
            }
        )

    parts = [
        "enrichment_provider_request",
        f"provider={provider}",
        f"search_mode={search_mode}",
        f"outcome={structured_outcome.lower()}",
        f"duration_ms={duration_ms:.1f}",
        f"status_code={status_code if status_code is not None else 'none'}",
        f"exception_type={exception_type or 'none'}",
        f"retry_count={retry_count}",
        f"retry_attempt={retry_attempt}",
        f"retry_deferred={str(retry_deferred).lower()}",
    ]
    if auth_enabled is not None:
        parts.append(f"auth_enabled={str(auth_enabled).lower()}")
    if status_code == 429:
        parts.append(f"retry_after={retry_after or 'none'}")
        parts.append(f"retry_after_action={retry_after_action}")
        parts.append(f"rate_limit_reason={cooldown_reason or 'unknown'}")
        parts.append(
            f"rate_limit_remaining={rate_limit_remaining if rate_limit_remaining is not None else 'none'}"
        )
        parts.append(
            f"reset_seconds={rate_limit_reset_seconds if rate_limit_reset_seconds is not None else 'none'}"
        )

    log_fn = logger.warning if outcome == "failed" else logger.info
    log_fn(" ".join(parts))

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


def _clean_bibliographic_str(value: Any) -> str | None:
    """Decode HTML entities (including double-encoded) and LaTeX \\& for bibliographic fields."""
    if not isinstance(value, str):
        return None
    decoded = _unescape_text_entities(value)
    cleaned = _WHITESPACE_RE.sub(" ", decoded).strip()
    return cleaned or None


def _normalize_search_query(value: Any) -> str | None:
    """Decode HTML entities, LaTeX \\&, and collapse whitespace for bibliographic search queries."""
    return _clean_bibliographic_str(value)


def _dedupe_provider_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate repeated candidates from the same provider while preserving order.

    Includes `metadata_source` in the key so Crossref and OpenAlex evidence stay distinct.
    """
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for cand in candidates:
        provider_key = cand.get("metadata_source") or ""
        norm_doi_val = normalize_doi(cand.get("doi"))
        if norm_doi_val:
            key: tuple[Any, ...] = (provider_key, "doi", norm_doi_val)
        else:
            first_author = ""
            authors = cand.get("authors") or []
            if authors and isinstance(authors[0], dict):
                first_author = (authors[0].get("author_name") or authors[0].get("name") or "").strip().lower()
            key = (
                provider_key,
                "bib",
                normalize_title(cand.get("title")),
                cand.get("publication_year"),
                first_author,
            )
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(cand)
    return deduped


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
    return normalize_abstract_text(value)


def _reconstruct_openalex_abstract(inverted_index: Any) -> str | None:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    positions: list[tuple[int, str]] = []
    seen_pos: set[int] = set()
    for token, indices in inverted_index.items():
        if not isinstance(token, str) or not isinstance(indices, list):
            continue
        cleaned_token = token.strip()
        if not cleaned_token:
            continue
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                continue
            if idx in seen_pos:
                continue
            seen_pos.add(idx)
            positions.append((idx, cleaned_token))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return normalize_abstract_text(" ".join(word for _, word in positions))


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

    def __init__(
        self,
        timeout: float = PROVIDER_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.timeout = timeout
        self._http_client = http_client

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

        cleaned_query = _normalize_search_query(query)
        if doi:
            url = f"{self.BASE_URL}/{quote(doi, safe='')}"
        elif cleaned_query:
            url = self.BASE_URL
            params["query.bibliographic"] = cleaned_query
            params["rows"] = MAX_QUERY_RESULTS
        else:
            return [], None

        search_mode = "doi" if doi else "query"
        active_clients = _active_http_clients.get()
        shared_client = self._http_client or (
            active_clients.get(MetadataSource.CROSSREF) if active_clients else None
        )
        start = time.monotonic()
        try:
            if shared_client is not None:
                response = shared_client.get(url, params=params)
            else:
                with httpx.Client(timeout=_build_provider_timeout(self.timeout), headers=self._headers()) as client:
                    response = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=(time.monotonic() - start) * 1000,
                status_code=None,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "Crossref request timed out."
        except httpx.HTTPError as exc:
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=(time.monotonic() - start) * 1000,
                status_code=None,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "Crossref request failed due to a network error."

        duration_ms = (time.monotonic() - start) * 1000
        if response.status_code == 404:
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=404,
                exception_type=None,
                outcome="empty",
            )
            return [], None
        if response.status_code == 429:
            info = _extract_crossref_429_info(response)
            retry_after = (response.headers.get("Retry-After") or "").strip() or None
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=429,
                exception_type=None,
                outcome="failed",
                retry_after=retry_after,
                message=info["message"],
                cooldown_reason=info["cooldown_reason"],
                retry_after_seconds_override=info["retry_after_seconds"],
            )
            return [], info["message"]
        if response.status_code >= 400:
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=None,
                outcome="failed",
            )
            return [], f"Crossref returned HTTP {response.status_code}."

        try:
            payload = response.json()
        except ValueError as exc:
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "Crossref returned malformed JSON."

        if not isinstance(payload, dict):
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=None,
                outcome="failed",
            )
            return [], "Crossref returned an unexpected response structure."

        message = payload.get("message")
        if not isinstance(message, dict):
            _record_provider_event(
                provider=MetadataSource.CROSSREF,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=None,
                outcome="failed",
            )
            return [], "Crossref returned an unexpected response structure."

        if doi:
            raw_items = [message] if message else []
        else:
            items = message.get("items")
            if not isinstance(items, list):
                _record_provider_event(
                    provider=MetadataSource.CROSSREF,
                    search_mode=search_mode,
                    duration_ms=duration_ms,
                    status_code=response.status_code,
                    exception_type=None,
                    outcome="failed",
                )
                return [], "Crossref returned an unexpected response structure."
            raw_items = [item for item in items if isinstance(item, dict)]

        candidates = [c for c in (self._normalize_item(item) for item in raw_items) if c.get("title")]
        _record_provider_event(
            provider=MetadataSource.CROSSREF,
            search_mode=search_mode,
            duration_ms=duration_ms,
            status_code=response.status_code,
            exception_type=None,
            outcome="success" if candidates else "empty",
        )
        return candidates, None

    def _normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        titles = item.get("title")
        title = _clean_bibliographic_str(titles[0]) if isinstance(titles, list) and titles else None
        raw_doi = _clean_str(item.get("DOI"))
        normalized_doi_val = normalize_doi(raw_doi)
        year, pub_date = _extract_crossref_date(item)

        containers = item.get("container-title")
        venue_name = (
            _clean_bibliographic_str(containers[0])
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
                    raw_author_orcid = _clean_str(entry.get("ORCID"))
                    author_orcid = None
                    if raw_author_orcid:
                        try:
                            author_orcid = normalize_orcid(raw_author_orcid)
                        except DrfValidationError:
                            author_orcid = None
                    authors.append(
                        {
                            "name": full_name,
                            "author_name": full_name,
                            "author_openalex_id": None,
                            "author_orcid": author_orcid,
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
            "publisher": _clean_bibliographic_str(item.get("publisher")),
            "keywords": keywords,
            "paper_url": paper_url,
            "source_url": source_url,
            "metadata_source": MetadataSource.CROSSREF,
            "authors": authors,
        }


class OpenAlexClient:
    """Thin, fault-tolerant OpenAlex REST API client."""

    BASE_URL = "https://api.openalex.org/works"

    def __init__(
        self,
        timeout: float = PROVIDER_TIMEOUT_SECONDS,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.timeout = timeout
        self._http_client = http_client

    def _api_key(self) -> str:
        return (getattr(settings, "OPENALEX_API_KEY", "") or "").strip()

    def _headers(self) -> dict[str, str]:
        mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
        ua = f"ResearchLens/1.0 (mailto:{mailto})" if mailto else "ResearchLens/1.0"
        headers = {"User-Agent": ua, "Accept": "application/json"}
        api_key = self._api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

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

        cleaned_query = _normalize_search_query(query)
        if doi:
            url = f"{self.BASE_URL}/https://doi.org/{quote(doi, safe='/')}"
        elif cleaned_query:
            url = self.BASE_URL
            params["search"] = cleaned_query
            params["per-page"] = MAX_QUERY_RESULTS
        else:
            return [], None

        search_mode = "doi" if doi else "query"
        active_clients = _active_http_clients.get()
        shared_client = self._http_client or (
            active_clients.get(MetadataSource.OPENALEX) if active_clients else None
        )
        start = time.monotonic()
        try:
            if shared_client is not None:
                response = shared_client.get(url, params=params)
            else:
                with httpx.Client(timeout=_build_provider_timeout(self.timeout), headers=self._headers()) as client:
                    response = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=(time.monotonic() - start) * 1000,
                status_code=None,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "OpenAlex request timed out."
        except httpx.HTTPError as exc:
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=(time.monotonic() - start) * 1000,
                status_code=None,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "OpenAlex request failed due to a network error."

        duration_ms = (time.monotonic() - start) * 1000
        if response.status_code == 404:
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=404,
                exception_type=None,
                outcome="empty",
            )
            return [], None
        if response.status_code == 429:
            info = _extract_openalex_429_info(response)
            retry_after = (response.headers.get("Retry-After") or "").strip() or None
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=429,
                exception_type=None,
                outcome="failed",
                retry_after=retry_after,
                message=info["message"],
                cooldown_reason=info["cooldown_reason"],
                retry_after_seconds_override=info["retry_after_seconds"],
                auth_enabled=bool(self._api_key()),
                rate_limit_remaining=info.get("rate_limit_remaining"),
                rate_limit_reset_seconds=info.get("rate_limit_reset_seconds"),
            )
            return [], info["message"]
        if response.status_code >= 400:
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=None,
                outcome="failed",
            )
            return [], f"OpenAlex returned HTTP {response.status_code}."

        try:
            payload = response.json()
        except ValueError as exc:
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=type(exc).__name__,
                outcome="failed",
            )
            return [], "OpenAlex returned malformed JSON."

        if not isinstance(payload, dict):
            _record_provider_event(
                provider=MetadataSource.OPENALEX,
                search_mode=search_mode,
                duration_ms=duration_ms,
                status_code=response.status_code,
                exception_type=None,
                outcome="failed",
            )
            return [], "OpenAlex returned an unexpected response structure."

        if doi:
            raw_items = [payload] if payload.get("id") or payload.get("title") else []
        else:
            results = payload.get("results")
            if not isinstance(results, list):
                _record_provider_event(
                    provider=MetadataSource.OPENALEX,
                    search_mode=search_mode,
                    duration_ms=duration_ms,
                    status_code=response.status_code,
                    exception_type=None,
                    outcome="failed",
                )
                return [], "OpenAlex returned an unexpected response structure."
            raw_items = [item for item in results if isinstance(item, dict)]

        candidates = [c for c in (self._normalize_item(item) for item in raw_items) if c.get("title")]
        _record_provider_event(
            provider=MetadataSource.OPENALEX,
            search_mode=search_mode,
            duration_ms=duration_ms,
            status_code=response.status_code,
            exception_type=None,
            outcome="success" if candidates else "empty",
        )
        return candidates, None

    def _normalize_item(self, item: dict[str, Any]) -> dict[str, Any]:
        title = _clean_bibliographic_str(item.get("title")) or _clean_bibliographic_str(item.get("display_name"))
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

        venue_name = _clean_bibliographic_str(source_dict.get("display_name"))
        publisher = _clean_bibliographic_str(source_dict.get("host_organization_name"))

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
                    raw_oa_id = (
                        _clean_str(author_obj.get("id"))
                        if isinstance(author_obj, dict)
                        else None
                    )
                    author_oa_id = None
                    if raw_oa_id:
                        try:
                            author_oa_id = normalize_openalex_id(raw_oa_id)
                        except DrfValidationError:
                            author_oa_id = None

                    raw_orcid = (
                        _clean_str(author_obj.get("orcid"))
                        if isinstance(author_obj, dict)
                        else None
                    )
                    author_orcid = None
                    if raw_orcid:
                        try:
                            author_orcid = normalize_orcid(raw_orcid)
                        except DrfValidationError:
                            author_orcid = None

                    authors.append(
                        {
                            "name": display_name,
                            "author_name": display_name,
                            "author_openalex_id": author_oa_id,
                            "author_orcid": author_orcid,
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

    def fetch_author_works(
        self,
        *,
        openalex_id: str | None = None,
        orcid: str | None = None,
        publication_year: int | None = None,
        per_page: int = 50,
        max_pages: int = 4,
    ) -> dict[str, Any]:
        """Retrieve and normalize OpenAlex works for verified author ID(s) with cursor pagination."""
        filters: list[str] = []
        if openalex_id:
            norm_oa = normalize_openalex_id(openalex_id)
            expr = f"author.id:{norm_oa}"
            if publication_year is not None:
                expr = f"{expr},publication_year:{int(publication_year)}"
            filters.append(expr)
        if orcid:
            norm_orcid = normalize_orcid(orcid)
            expr = f"author.orcid:{norm_orcid}"
            if publication_year is not None:
                expr = f"{expr},publication_year:{int(publication_year)}"
            filters.append(expr)

        if not filters:
            return {
                "candidates": [],
                "warnings": [],
                "status": "EMPTY",
                "pages_fetched": 0,
            }

        mailto = getattr(settings, "OPENALEX_MAILTO", "") or ""
        deduped: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, ...]] = set()
        warnings: list[str] = []
        pages_fetched = 0
        had_failure = False

        # Hard cap of 4 total HTTP page requests per invocation across all filters.
        total_budget = min(4, max(1, max_pages))
        requests_made = 0

        for idx_filter, filter_expr in enumerate(filters):
            if requests_made >= total_budget:
                break
            remaining_filters = len(filters) - idx_filter
            remaining_budget = total_budget - requests_made
            filter_cap = (
                remaining_budget
                if remaining_filters == 1
                else max(1, remaining_budget // remaining_filters)
            )
            cursor: str | None = "*"
            for _page in range(filter_cap):
                if not cursor or requests_made >= total_budget:
                    break
                params: dict[str, Any] = {
                    "filter": filter_expr,
                    "per-page": per_page,
                    "cursor": cursor,
                }
                if mailto:
                    params["mailto"] = mailto

                requests_made += 1
                try:
                    with httpx.Client(timeout=_build_provider_timeout(self.timeout), headers=self._headers()) as client:
                        response = client.get(self.BASE_URL, params=params)
                except httpx.TimeoutException:
                    warnings.append("OpenAlex author works request timed out.")
                    had_failure = True
                    break
                except httpx.HTTPError:
                    warnings.append("OpenAlex author works request failed due to a network error.")
                    had_failure = True
                    break

                if response.status_code == 429:
                    warnings.append("OpenAlex rate limit exceeded (HTTP 429).")
                    had_failure = True
                    break
                if response.status_code >= 400:
                    warnings.append(f"OpenAlex returned HTTP {response.status_code}.")
                    had_failure = True
                    break

                try:
                    payload = response.json()
                except ValueError:
                    warnings.append("OpenAlex returned malformed JSON.")
                    had_failure = True
                    break

                if not isinstance(payload, dict):
                    warnings.append("OpenAlex returned an unexpected response structure.")
                    had_failure = True
                    break

                results = payload.get("results")
                if not isinstance(results, list):
                    warnings.append("OpenAlex returned an unexpected response structure.")
                    had_failure = True
                    break

                pages_fetched += 1
                for item in results:
                    if not isinstance(item, dict):
                        continue
                    candidate = self._normalize_item(item)
                    if not candidate.get("title"):
                        continue
                    if (
                        publication_year is not None
                        and candidate.get("publication_year") != int(publication_year)
                    ):
                        continue
                    norm_doi_val = normalize_doi(candidate.get("doi"))
                    if norm_doi_val:
                        dedup_key: tuple[Any, ...] = ("doi", norm_doi_val)
                    else:
                        first_author = (
                            candidate["authors"][0]["author_name"].lower()
                            if candidate["authors"]
                            else ""
                        )
                        dedup_key = (
                            "bib",
                            normalize_title(candidate["title"]),
                            candidate.get("publication_year"),
                            first_author,
                            candidate.get("source_url") or "",
                        )
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        deduped.append(candidate)

                if not results:
                    break

                meta = payload.get("meta")
                if not isinstance(meta, dict):
                    warnings.append("OpenAlex pagination metadata missing or invalid.")
                    had_failure = True
                    break
                next_cursor = meta.get("next_cursor")
                if next_cursor is not None and not isinstance(next_cursor, str):
                    warnings.append("OpenAlex returned an invalid pagination cursor.")
                    had_failure = True
                    break
                cursor = next_cursor.strip() if isinstance(next_cursor, str) and next_cursor.strip() else None

        if had_failure:
            status_val = "PARTIAL" if deduped else "FAILED"
        elif deduped:
            status_val = "SUCCESS"
        else:
            status_val = "EMPTY"

        return {
            "candidates": deduped,
            "warnings": list(dict.fromkeys(warnings)),
            "status": status_val,
            "pages_fetched": pages_fetched,
        }


def search_enrichment_candidates(
    *,
    doi: str | None = None,
    query: str | None = None,
    provider_queries: dict[str, str | None] | None = None,
    providers: list[str] | tuple[str, ...] | None = None,
    retry_attempt: int = 0,
) -> dict[str, Any]:
    """Query selected providers (Crossref and/or OpenAlex) without writing to the database.

    When both `doi` and `query` are provided and `doi` normalizes to a
    non-empty value, DOI lookup is preferred for deterministic matching.
    `provider_queries` optionally supplies provider-specific query strings.
    """
    normalized_doi_val = normalize_doi(doi)
    cleaned_query = _normalize_search_query(query)

    lookup_doi = normalized_doi_val
    lookup_query = None if lookup_doi else cleaned_query

    if providers is None:
        selected_providers = list(SUPPORTED_ENRICHMENT_PROVIDERS)
    else:
        selected_providers = []
        for prov in providers:
            if prov in SUPPORTED_ENRICHMENT_PROVIDERS and prov not in selected_providers:
                selected_providers.append(prov)

    collected_results: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []

    def _query_for(prov: str) -> str | None:
        if lookup_doi:
            return None
        if provider_queries and prov in provider_queries:
            return _normalize_search_query(provider_queries.get(prov))
        return lookup_query

    def _run_provider(prov: str, client_obj: Any | None) -> tuple[list[dict[str, Any]], str | None]:
        prov_query = _query_for(prov)
        if prov == MetadataSource.CROSSREF:
            return CrossrefClient(http_client=client_obj).search(
                doi=lookup_doi, query=prov_query
            )
        return OpenAlexClient(http_client=client_obj).search(
            doi=lookup_doi, query=prov_query
        )

    def _execute_all(client_map: dict[str, httpx.Client]) -> None:
        for prov in selected_providers:
            res_token = _active_provider_results.set(collected_results)
            try:
                prov_candidates, prov_warning = _run_provider(
                    prov, client_map.get(prov)
                )
            finally:
                _active_provider_results.reset(res_token)

            # Respect a short numeric Retry-After on explicit retry attempts;
            # never block on excessive/unbounded Retry-After values.
            last_res = (
                collected_results[-1]
                if collected_results and collected_results[-1]["provider"] == prov
                else None
            )
            if last_res is not None:
                last_res["retry_attempt"] = retry_attempt
                if last_res["outcome"] == "RATE_LIMITED":
                    wait_secs = last_res.get("retry_after_seconds")
                    if (
                        retry_attempt > 0
                        and last_res.get("cooldown_reason")
                        not in {
                            "DAILY_BUDGET_EXHAUSTED",
                            "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET",
                        }
                        and wait_secs is not None
                        and 0 < wait_secs <= MAX_RETRY_AFTER_WAIT_SECONDS
                    ):
                        time.sleep(wait_secs)
                        res_token2 = _active_provider_results.set(collected_results)
                        try:
                            prov_candidates, prov_warning = _run_provider(
                                prov, client_map.get(prov)
                            )
                        finally:
                            _active_provider_results.reset(res_token2)
                        last_res = collected_results[-1]
                        last_res["retry_attempt"] = retry_attempt
                        if last_res["outcome"] == "RATE_LIMITED":
                            last_res["retry_deferred"] = True
                            last_res["retry_after_action"] = "deferred"
                            logger.warning(
                                "enrichment_retry_after provider=%s retry_attempt=%d "
                                "retry_after_action=deferred wait_seconds=%.2f retry_deferred=true",
                                prov,
                                retry_attempt,
                                wait_secs,
                            )
                        else:
                            last_res["retry_after_action"] = "waited"
                            last_res["retry_deferred"] = False
                            logger.info(
                                "enrichment_retry_after provider=%s retry_attempt=%d "
                                "retry_after_action=waited wait_seconds=%.2f retry_deferred=false",
                                prov,
                                retry_attempt,
                                wait_secs,
                            )
                    else:
                        last_res["retry_deferred"] = True
                        last_res["retry_after_action"] = "deferred"
                        logger.warning(
                            "enrichment_retry_after provider=%s retry_attempt=%d "
                            "retry_after_action=deferred retry_deferred=true",
                            prov,
                            retry_attempt,
                        )

            # Ensure structured result reflects exact warning message returned by client
            if last_res is not None and prov_warning and not last_res.get("message"):
                last_res["message"] = prov_warning

            candidates.extend(prov_candidates)
            if prov_warning:
                warnings.append({"provider": prov, "message": prov_warning})

    active_clients = _active_http_clients.get()
    if active_clients is not None:
        _execute_all(active_clients)
    else:
        with enrichment_http_client() as clients:
            _execute_all(clients)

    # Deduplicate provider_results keeping latest result per provider
    latest_by_provider: dict[str, dict[str, Any]] = {}
    for entry in collected_results:
        latest_by_provider[entry["provider"]] = entry
    provider_results = [
        latest_by_provider[p] for p in selected_providers if p in latest_by_provider
    ]

    return {
        "search_mode": "doi" if lookup_doi else "query",
        "candidates": _dedupe_provider_candidates(candidates),
        "warnings": warnings,
        "provider_results": provider_results,
    }
