"""Fault-tolerant HTTP client for the optional FastAPI NLP assistance service (Phase 11)."""

from __future__ import annotations

import logging
import math
from typing import Any

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)

DEFAULT_NLP_CONNECT_TIMEOUT_SECONDS = 2.0
DEFAULT_NLP_TIMEOUT_SECONDS = 3.0


def _build_nlp_timeout(read_timeout: float) -> httpx.Timeout:
    read_s = max(0.5, float(read_timeout))
    connect_s = min(DEFAULT_NLP_CONNECT_TIMEOUT_SECONDS, read_s)
    return httpx.Timeout(connect=connect_s, read=read_s, write=connect_s, pool=connect_s)


def _get_nlp_base_url() -> str:
    base = getattr(settings, "NLP_SERVICE_URL", "http://nlp:8001") or "http://nlp:8001"
    return str(base).rstrip("/")


def _failure_author_match(warning: str) -> dict[str, Any]:
    return {
        "available": False,
        "ranked_candidates": [],
        "ambiguous": True,
        "advisory_only": True,
        "warning": warning,
    }


def _failure_extract_topics(warning: str) -> dict[str, Any]:
    return {
        "available": False,
        "topics": [],
        "warning": warning,
    }


def suggest_author_matches(
    *,
    author_name: str,
    candidates: list[dict[str, Any]],
    affiliation: str | None = None,
    coauthors: list[str] | None = None,
    timeout: float = DEFAULT_NLP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Request optional author-matching scores from the NLP service with strict fallback."""
    if not author_name or not author_name.strip() or not candidates:
        return {
            "available": True,
            "ranked_candidates": [],
            "ambiguous": True,
            "advisory_only": True,
        }

    url = f"{_get_nlp_base_url()}/nlp/author-match/"
    payload = {
        "author_name": author_name,
        "affiliation": affiliation,
        "coauthors": list(coauthors or []),
        "candidates": [
            {
                "faculty_profile_id": str(c["faculty_profile_id"]),
                "full_name": str(c["full_name"]),
                "department_code": c.get("department_code"),
                "research_interests": c.get("research_interests"),
            }
            for c in candidates
            if c.get("faculty_profile_id") and c.get("full_name")
        ],
    }

    try:
        with httpx.Client(timeout=_build_nlp_timeout(timeout)) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.TimeoutException, httpx.RequestError) as exc:
        logger.warning("NLP author-match request failed: %s", exc)
        return _failure_author_match("NLP service unavailable.")
    except httpx.HTTPStatusError as exc:
        logger.warning("NLP author-match HTTP error %s", exc.response.status_code)
        return _failure_author_match(f"NLP service returned HTTP {exc.response.status_code}.")
    except ValueError:
        logger.warning("NLP author-match returned invalid JSON.")
        return _failure_author_match("NLP service returned invalid JSON.")

    if not isinstance(data, dict):
        return _failure_author_match("NLP service returned malformed response.")
    ranked = data.get("ranked_candidates")
    ambiguous = data.get("ambiguous")
    if not isinstance(ranked, list) or not isinstance(ambiguous, bool):
        return _failure_author_match("NLP service returned malformed candidate structure.")

    validated_candidates: list[dict[str, Any]] = []
    allowed_ids = {c["faculty_profile_id"] for c in payload["candidates"]}
    for item in ranked:
        if not isinstance(item, dict):
            return _failure_author_match("NLP service returned malformed candidate entry.")
        fid = item.get("faculty_profile_id")
        full_name = item.get("full_name")
        score = item.get("similarity_score")
        signals = item.get("supporting_signals")
        if (
            not isinstance(fid, str)
            or fid not in allowed_ids
            or not isinstance(full_name, str)
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score < 0.0
            or score > 1.0
            or not isinstance(signals, list)
            or not all(isinstance(s, str) for s in signals)
        ):
            return _failure_author_match("NLP service returned invalid candidate fields.")
        validated_candidates.append(
            {
                "faculty_profile_id": fid,
                "full_name": full_name,
                "similarity_score": round(float(score), 4),
                "supporting_signals": signals,
            }
        )

    return {
        "available": True,
        "ranked_candidates": validated_candidates,
        "ambiguous": ambiguous,
        "advisory_only": True,
    }


def extract_topics(
    *,
    title: str,
    abstract: str | None = None,
    timeout: float = DEFAULT_NLP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Request optional topic suggestions from the NLP service with strict fallback."""
    cleaned_title = (title or "").strip()
    if not cleaned_title:
        return _failure_extract_topics("Title is required for topic extraction.")

    url = f"{_get_nlp_base_url()}/nlp/extract-topics/"
    payload = {
        "title": cleaned_title,
        "abstract": abstract.strip() if isinstance(abstract, str) and abstract.strip() else None,
    }

    try:
        with httpx.Client(timeout=_build_nlp_timeout(timeout)) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except (httpx.TimeoutException, httpx.RequestError) as exc:
        logger.warning("NLP extract-topics request failed: %s", exc)
        return _failure_extract_topics("NLP service unavailable.")
    except httpx.HTTPStatusError as exc:
        logger.warning("NLP extract-topics HTTP error %s", exc.response.status_code)
        return _failure_extract_topics(f"NLP service returned HTTP {exc.response.status_code}.")
    except ValueError:
        logger.warning("NLP extract-topics returned invalid JSON.")
        return _failure_extract_topics("NLP service returned invalid JSON.")

    if not isinstance(data, dict):
        return _failure_extract_topics("NLP service returned malformed response.")
    topics = data.get("topics")
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        return _failure_extract_topics("NLP service returned malformed topics list.")

    return {
        "available": True,
        "topics": [t.strip() for t in topics if t.strip()],
    }
