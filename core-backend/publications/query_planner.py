"""Deterministic-first query planner with optional local Ollama intent fallback (Step 6).

Produces a strictly validated, read-only query plan for Django orchestration.
Never generates SQL, never invokes arbitrary endpoints, and never mutates data.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import date
from typing import Any

import httpx
from django.conf import settings
from rest_framework.exceptions import ValidationError

from .models import VenueType

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 500
MAX_CONVERSATION_MESSAGES = 6
MAX_CONVERSATION_MESSAGE_LENGTH = 500
MAX_REFERENCED_IDS = 10
ALLOWED_CONVERSATION_ROLES = frozenset({"user", "assistant"})
MIN_YEAR = 1900
MAX_YEAR = 2100

INTENT_PUBLICATION_DISCOVERY = "PUBLICATION_DISCOVERY"
INTENT_FACULTY_DISCOVERY = "FACULTY_DISCOVERY"
INTENT_COMBINED_DISCOVERY = "COMBINED_DISCOVERY"
INTENT_ANALYTICS = "ANALYTICS"
INTENT_PUBLICATION_EXPLAIN = "PUBLICATION_EXPLAIN"
INTENT_PUBLICATION_COMPARE = "PUBLICATION_COMPARE"
INTENT_UNSUPPORTED = "UNSUPPORTED"

ALLOWED_INTENTS = frozenset(
    {
        INTENT_PUBLICATION_DISCOVERY,
        INTENT_FACULTY_DISCOVERY,
        INTENT_COMBINED_DISCOVERY,
        INTENT_ANALYTICS,
        INTENT_PUBLICATION_EXPLAIN,
        INTENT_PUBLICATION_COMPARE,
        INTENT_UNSUPPORTED,
    }
)

ALLOWED_METRICS = frozenset(
    {
        "total_publications",
        "total_faculty",
        "publications_by_year",
        "publications_in_year",
        "publications_by_venue_type",
        "publications_missing_year",
        "publications_missing_venue",
        "publications_missing_metadata",
        "publications_multiple_faculty_coauthors",
        "department_research_areas",
        "year_comparison",
        "most_productive_year",
        "journal_share",
        "most_common_venue",
        "faculty_venue_comparison",
        "faculty_topic_comparison",
        "half_year_publication_count",
        "faculty_first_publication",
        "faculty_publication_count",
        "publications_by_topic",
        "faculty_by_topic",
        "faculty_coauthors",
        "shared_publications_count",
    }
)

_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|2100)\b")
_YEAR_RANGE_RE = re.compile(
    r"\b(?:between|from)\s+(19\d{2}|20\d{2})\s+(?:and|to|-|–)\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_HYPHEN_YEAR_RANGE_RE = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–]\s*(19\d{2}|20\d{2})\b")
_AMBIGUOUS_SHORT_YEAR_RANGE_RE = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–]\s*(\d{2})\b")
_SINCE_YEAR_RE = re.compile(r"\bsince\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)
_EXCLUSIVE_AFTER_YEAR_RE = re.compile(r"\b(?:after|later\s+than)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)
_EXCLUSIVE_BEFORE_YEAR_RE = re.compile(r"\b(?:before|earlier\s+than)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)
_YEAR_PHRASE_STRIP_RE = re.compile(
    r"\b(?:published\s+)?(?:(?:after|later\s+than)\s+\d{4}(?:\s+(?:but|and)\s+(?:before|earlier\s+than)\s+\d{4})?|"
    r"(?:before|earlier\s+than)\s+\d{4}|"
    r"(?:between|from)\s+\d{4}\s+(?:and|to|-|–)\s+\d{4}|"
    r"since\s+\d{4}|"
    r"in\s+\d{4}|"
    r"\d{4}\s*[-–]\s*\d{4})\b",
    re.IGNORECASE,
)

_FACULTY_TERMS_RE = re.compile(
    r"\b(?:faculty|professor|professors|prof\.?|teacher|teachers|researcher|researchers|who\s+works?|who\s+is\s+working|who\s+researches?|experts?\s+in)\b",
    re.IGNORECASE,
)
_PUBLICATION_TERMS_RE = re.compile(
    r"\b(?:paper|papers|publication|publications|article|articles|published|journal|conference|research\s+on|research\s+about|studies?\s+on|work\s+on|book\s+chapters?|patents?)\b",
    re.IGNORECASE,
)
_ANALYTICS_TERMS_RE = re.compile(
    r"\b(?:how\s+many|counts?|number\s+of|total\s+number|statistics|stats|breakdown|by\s+year|per\s+year|each\s+year|yearly|by\s+venue\s+type|by\s+publication\s+type)\b",
    re.IGNORECASE,
)
_EXPLAIN_TERMS_RE = re.compile(
    r"\b(?:explain|summarize|summary|what\s+is\s+this\s+paper|what\s+is\s+this\s+publication|describe\s+this\s+paper|describe\s+this\s+publication|abstract\s+of)\b",
    re.IGNORECASE,
)
_COMPARE_TERMS_RE = re.compile(
    r"\b(?:compare|comparison|difference\s+between|differences\s+between|versus|\bvs\.?\b)\b",
    re.IGNORECASE,
)
_MODERATION_STATUS_RE = re.compile(
    r"\b(?:pending\s+approval|pending\s+papers?|awaiting\s+approval|rejected\s+(?:papers?|publications?|associations?)|"
    r"hidden\s+by\s+(?:a\s+)?faculty|removed\s+by\s+(?:a\s+)?faculty|dismissed\s+(?:papers?|publications?))\b",
    re.IGNORECASE,
)
_PRIVATE_CREDENTIALS_RE = re.compile(
    r"\b(?:passwords?|password\s+hash(?:es)?|api\s+keys?|secrets?|tokens?|institutional\s+emails?|email\s+address(?:es)?|'s\s+email\b)\b",
    re.IGNORECASE,
)
_YEAR_COMPARE_RE = re.compile(
    r"\bmore\s+(?:papers?|publications?)\s+in\s+(19\d{2}|20\d{2})\s+than\s+(?:in\s+)?(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_MOST_PRODUCTIVE_YEAR_RE = re.compile(
    r"\bwhich\s+year\s+(?:had|has)\s+the\s+most\s+(?:papers?|publications?)\b",
    re.IGNORECASE,
)
_LAST_N_YEARS_RE = re.compile(
    r"\b(?:over\s+)?the\s+last\s+(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+years?\b",
    re.IGNORECASE,
)
_WORD_NUMBERS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_JOURNAL_SHARE_RE = re.compile(
    r"\b(?:what\s+)?(?:share|percentage|proportion|fraction)\s+of\s+(?:the\s+)?(?:department'?s?\s+|ce\s+)?(?:papers?|publications?)\s+(?:are|is)\s+(journal|conference)\b",
    re.IGNORECASE,
)
_MOST_COMMON_VENUE_RE = re.compile(
    r"\bwhich\s+venue\s+has\s+(?:the\s+)?(?:department|ce)\s+published\s+in\s+most\s+(?:often|frequently)\b|\bmost\s+(?:common|frequent)\s+venue\b",
    re.IGNORECASE,
)
_FACULTY_VENUE_COMPARE_RE = re.compile(
    r"\bcompare\s+(?:the\s+)?(?:number\s+of\s+)?(?:journal|conference)(?:\s+and\s+(?:journal|conference))?\s+(?:papers?|publications?)\s+(?:by|for)\s+(.+?)\s+(?:vs\.?|versus|and)\s+(.+?)\s*\??$",
    re.IGNORECASE,
)
_FACULTY_TOPIC_COMPARE_RE = re.compile(
    r"\bwho\s+has\s+more\s+(.+?)\s+(?:papers?|publications?)\s*[,:]?\s+(.+?)\s+(?:or|vs\.?|versus)\s+(.+?)\s*\??$",
    re.IGNORECASE,
)
_HALF_YEAR_RE = re.compile(
    r"\b(first|second)\s+half\s+of\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_FIRST_PUB_RE = re.compile(
    r"\bwhich\s+faculty\s+published\s+their\s+first\s+(?:paper|publication)\s+in\s+the\s+last\s+(two|three|four|five|\d+)\s+years?\b",
    re.IGNORECASE,
)
_FACULTY_RESEARCH_SUMMARY_RE = re.compile(
    r"\bsummarize\s+(.+?)'s\s+research\b",
    re.IGNORECASE,
)
_UNSUPPORTED_TERMS_RE = re.compile(
    r"\b(?:predict|forecast|stock\s+price|weather|next\s+major\s+breakthrough|who\s+will\s+win|write\s+code\s+for|joke|recipe|capital\s+of|citations?|citation\s+count|h-?index|impact\s+factor|download\s+pdf)\b",
    re.IGNORECASE,
)
_UNDEFINED_RANKING_RE = re.compile(
    r"\b(?:who\s+is\s+the\s+best\s+(?:researcher|faculty|professor)|what\s+is\s+the\s+most\s+important\s+(?:paper|publication)|best\s+(?:researcher|faculty|professor|paper))\b",
    re.IGNORECASE,
)
_INCOMPLETE_FOLLOWUP_RE = re.compile(
    r"^\s*what\s+about\s+(?:19\d{2}|20\d{2}|it|that|them)\s*\??\s*$",
    re.IGNORECASE,
)
_RESEARCH_AREAS_RE = re.compile(
    r"\b(?:major\s+research\s+areas?|main\s+research\s+areas?|research\s+areas?\s+in\s+(?:the\s+)?(?:ce|department)|what\s+research\s+areas?)\b",
    re.IGNORECASE,
)
_RECENT_PAPERS_RE = re.compile(
    r"\b(?:show|list|find|get|what\s+are)\s+(?:the\s+)?(?:most\s+)?(?:recent|latest|newest)\s+(?:papers|publications|articles)\b",
    re.IGNORECASE,
)
_SIMILAR_TO_RE = re.compile(
    r"\b(?:papers?|publications?)\s+similar\s+to\s+[\"']?(.+?)[\"']?\s*\??$",
    re.IGNORECASE,
)
_MISSING_YEAR_RE = re.compile(
    r"\b(?:missing|no|without)\s+(?:a\s+)?(?:publication\s+)?year\b",
    re.IGNORECASE,
)
_MISSING_VENUE_RE = re.compile(
    r"\b(?:missing|no|without)\s+(?:a\s+)?venue(?:\s+(?:info|information|name))?\b",
    re.IGNORECASE,
)
_MULTI_FACULTY_COAUTHOR_RE = re.compile(
    r"\b(?:co-?authored\s+by\s+(?:two|2)\s+or\s+more|multiple\s+(?:ce\s+)?faculty\s+co-?authors?|(?:two|2)\s+or\s+more\s+(?:ce\s+)?faculty)\b",
    re.IGNORECASE,
)
_VENUE_TYPE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bjournals?(?:\s+(?:paper|papers|article|articles|publication|publications))?\b", re.IGNORECASE), VenueType.JOURNAL),
    (re.compile(r"\bconferences?(?:\s+(?:paper|papers|article|articles|publication|publications))?\b", re.IGNORECASE), VenueType.CONFERENCE),
    (re.compile(r"\bbook\s+chapters?\b", re.IGNORECASE), VenueType.BOOK_CHAPTER),
    (re.compile(r"\bpatents?\b", re.IGNORECASE), VenueType.PATENT),
]
_VENUE_QUERY_RE = re.compile(
    r"\bpublished\s+in\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&.\- ]{1,40}?)(?:\s+(?:conferences?|journals?|proceedings|venues?))?(?:\s+in\s+\d{4})?\s*\??$",
    re.IGNORECASE,
)
_BY_VENUE_TYPE_RE = re.compile(
    r"\b(?:by\s+venue\s+type|per\s+venue\s+type|by\s+publication\s+type|venue\s+type\s+breakdown)\b",
    re.IGNORECASE,
)
_FACULTY_COUNT_NAME_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:does|did|has)\s+(.+?)\s+"
    r"(?:have|publish|published)(?:\s+(?:in\s+\d{4}|between\s+\d{4}\s+(?:and|to|-)\s+\d{4}|from\s+\d{4}\s+to\s+\d{4}|since\s+\d{4}))?\??$",
    re.IGNORECASE,
)
_TOPIC_COUNT_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:are\s+)?(?:about|on|related\s+to|associated\s+with|in)\s+(.+?)"
    r"(?:\s+(?:in\s+\d{4}|between\s+\d{4}\s+(?:and|to|-)\s+\d{4}|from\s+\d{4}\s+to\s+\d{4}|since\s+\d{4}))?\??$",
    re.IGNORECASE,
)
_FACULTY_COUNT_TOPIC_RE = re.compile(
    r"how\s+many\s+(?:faculty(?:\s+members?)?|professors?|researchers?)\s+"
    r"(?:are\s+)?(?:(?:work|works|working|focus|focuses|focusing|specialize|specializes|specializing)\s+(?:on|in|about)|"
    r"(?:research|researches|researching)(?:\s+(?:on|in|about))?)\s+(.+?)\??$",
    re.IGNORECASE,
)
_SINGULAR_FACULTY_PRONOUN_RE = re.compile(
    r"\b(?:that|this|the\s+same|the\s+other)\s+(?:co-?author|professor|faculty(?:\s+member)?|author)\b",
    re.IGNORECASE,
)
_PRONOUN_FACULTY_PUBS_RE = re.compile(
    r"(?:\bwhat\s+(?:other\s+)?(?:papers|publications)\s+(?:have|did)\s+(?:they|he|she)\b|"
    r"\bwhich\s+(?:other\s+)?(?:papers|publications)\s+(?:have|did)\s+(?:they|he|she)\b|"
    r"\b(?:about|for)\s+(?:that|this|the\s+same|the\s+other)\s+(?:co-?author|professor|faculty(?:\s+member)?|author)\b|"
    r"\bthat\s+(?:co-?author|professor|faculty(?:\s+member)?|author)\b|"
    r"\bshow\s+(?:their|his|her)\s+(?:other\s+)?(?:papers|publications)\b|"
    r"\b(?:their|his|her)\s+(?:other\s+)?(?:papers|publications|work)\b|"
    r"\b(?:papers|publications)\s+(?:they|he|she)\s+(?:have\s+|has\s+)?(?:written|published)\b|"
    r"\bwhat\s+(?:have\s+they|has\s+(?:he|she))\s+published\b|"
    r"\bwhat\s+did\s+(.+?)\s+publish\b)",
    re.IGNORECASE,
)
_SHARED_COAUTHOR_COUNT_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:have|did)\s+(.+?)\s+and\s+(.+?)\s+"
    r"(?:co-?authored|published|written)\s*(?:together)?",
    re.IGNORECASE,
)
_SHARED_COAUTHOR_LIST_RE = re.compile(
    r"\b(?:which|what|list|show)\s+(?:papers|publications)\s+(?:did|have)\s+(.+?)\s+and\s+(.+?)\s+"
    r"(?:co-?author(?:ed)?|publish(?:ed)?\s+together|write\s+together|written\s+together)\b",
    re.IGNORECASE,
)
_FACULTY_COAUTHORS_RE = re.compile(
    r"(?:with\s+whom\s+(?:has|did)\s+(.+?)\s+co-?authored|who\s+(?:has|did)\s+(.+?)\s+co-?authored?\s+with|"
    r"co-?authors?\s+of\s+(.+?)(?:\?|$))",
    re.IGNORECASE,
)
_MULTIPLE_RE = re.compile(r"\b(?:multiple|more\s+than\s+one|several)\b", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(
    r"^(?:please\s+)?(?:find|show|list|get|search|give\s+me|tell\s+me\s+about|what\s+are)\s+"
    r"(?:me\s+)?(?:all\s+)?(?:the\s+)?(?:faculty\s+members?|faculty|professors?|researchers?|papers?|publications?|research|articles?|studies?)?\s*"
    r"(?:working\s+on|working\s+in|researching|about|on|related\s+to|regarding|in)?\s*",
    re.IGNORECASE,
)


def validate_question(raw_question: Any) -> str:
    """Validate and normalize the natural-language question input."""
    if not isinstance(raw_question, str):
        raise ValidationError({"question": "Field 'question' is required and must be a string."})
    cleaned = " ".join(raw_question.split()).strip()
    if not cleaned:
        raise ValidationError({"question": "Field 'question' cannot be empty."})
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise ValidationError(
            {"question": f"Field 'question' cannot exceed {MAX_QUESTION_LENGTH} characters."}
        )
    return cleaned


def validate_conversation_context(raw_context: Any) -> dict[str, Any]:
    """Validate temporary client-provided conversation context strictly.

    Never persisted; previous assistant text is never treated as authoritative evidence.
    """
    empty = {
        "recent_messages": [],
        "referenced_publication_ids": [],
        "referenced_faculty_ids": [],
    }
    if raw_context is None:
        return empty
    if not isinstance(raw_context, dict):
        raise ValidationError(
            {"conversation_context": "conversation_context must be a JSON object."}
        )

    def _validate_uuid_list(field_name: str) -> list[str]:
        raw_ids = raw_context.get(field_name)
        if raw_ids is None:
            return []
        if not isinstance(raw_ids, list):
            raise ValidationError(
                {field_name: f"{field_name} must be a list of UUID strings."}
            )
        if len(raw_ids) > MAX_REFERENCED_IDS:
            raise ValidationError(
                {field_name: f"{field_name} cannot exceed {MAX_REFERENCED_IDS} items."}
            )
        validated: list[str] = []
        seen: set[str] = set()
        for item in raw_ids:
            if not isinstance(item, str):
                raise ValidationError({field_name: f"Each entry in {field_name} must be a UUID string."})
            try:
                norm = str(uuid.UUID(item.strip()))
            except ValueError as exc:
                raise ValidationError(
                    {field_name: f"Invalid UUID in {field_name}: '{item}'."}
                ) from exc
            if norm not in seen:
                seen.add(norm)
                validated.append(norm)
        return validated

    raw_messages = raw_context.get("recent_messages")
    validated_messages: list[dict[str, str]] = []
    if raw_messages is not None:
        if not isinstance(raw_messages, list):
            raise ValidationError(
                {"recent_messages": "recent_messages must be a list."}
            )
        if len(raw_messages) > MAX_CONVERSATION_MESSAGES:
            raise ValidationError(
                {"recent_messages": f"recent_messages cannot exceed {MAX_CONVERSATION_MESSAGES} items."}
            )
        for idx, msg in enumerate(raw_messages):
            if not isinstance(msg, dict):
                raise ValidationError(
                    {"recent_messages": f"recent_messages[{idx}] must be an object."}
                )
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(role, str) or role not in ALLOWED_CONVERSATION_ROLES:
                raise ValidationError(
                    {"recent_messages": f"recent_messages[{idx}].role must be 'user' or 'assistant'."}
                )
            if not isinstance(content, str) or not content.strip():
                raise ValidationError(
                    {"recent_messages": f"recent_messages[{idx}].content must be a non-empty string."}
                )
            cleaned = " ".join(content.split()).strip()
            if len(cleaned) > MAX_CONVERSATION_MESSAGE_LENGTH:
                raise ValidationError(
                    {
                        "recent_messages": (
                            f"recent_messages[{idx}].content cannot exceed "
                            f"{MAX_CONVERSATION_MESSAGE_LENGTH} characters."
                        )
                    }
                )
            validated_messages.append({"role": role, "content": cleaned})

    return {
        "recent_messages": validated_messages,
        "referenced_publication_ids": _validate_uuid_list("referenced_publication_ids"),
        "referenced_faculty_ids": _validate_uuid_list("referenced_faculty_ids"),
    }


def _extract_valid_uuids(text: str) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for match in _UUID_RE.findall(text):
        try:
            normalized = str(uuid.UUID(match))
        except ValueError:
            continue
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _extract_year_filters(text: str) -> dict[str, int]:
    after_match = _EXCLUSIVE_AFTER_YEAR_RE.search(text)
    before_match = _EXCLUSIVE_BEFORE_YEAR_RE.search(text)
    if after_match or before_match:
        out: dict[str, int] = {}
        if after_match:
            yf = int(after_match.group(1)) + 1
            if MIN_YEAR <= yf <= MAX_YEAR:
                out["year_from"] = yf
        if before_match:
            yt = int(before_match.group(1)) - 1
            if MIN_YEAR <= yt <= MAX_YEAR:
                out["year_to"] = yt
        return out
    range_match = _YEAR_RANGE_RE.search(text)
    if range_match:
        y1 = int(range_match.group(1))
        y2 = int(range_match.group(2))
        if MIN_YEAR <= y1 <= MAX_YEAR and MIN_YEAR <= y2 <= MAX_YEAR:
            return {"year_from": y1, "year_to": y2}
    hyphen_match = _HYPHEN_YEAR_RANGE_RE.search(text)
    if hyphen_match:
        y1 = int(hyphen_match.group(1))
        y2 = int(hyphen_match.group(2))
        if MIN_YEAR <= y1 <= MAX_YEAR and MIN_YEAR <= y2 <= MAX_YEAR:
            return {"year_from": y1, "year_to": y2}
    since_match = _SINCE_YEAR_RE.search(text)
    if since_match:
        y1 = int(since_match.group(1))
        current_year = date.today().year
        if MIN_YEAR <= y1 <= current_year:
            return {"year_from": y1, "year_to": current_year}
    years = [int(y) for y in _YEAR_RE.findall(text) if MIN_YEAR <= int(y) <= MAX_YEAR]
    if len(years) == 1:
        return {"year": years[0]}
    return {}


def _extract_venue_type(text: str) -> str | None:
    """Extract an explicit VenueType choice from question text. Never infers from venue name."""
    for pattern, venue_type in _VENUE_TYPE_PATTERNS:
        if pattern.search(text):
            return venue_type
    return None


def _extract_venue_query(text: str) -> str | None:
    """Extract an explicit venue name constraint (e.g. 'IEEE') from 'published in ...' phrases."""
    match = _VENUE_QUERY_RE.search(text)
    if not match:
        return None
    raw = " ".join(match.group(1).split()).strip(" ?.,!;:")
    raw = re.sub(r"\b(?:conferences?|journals?|proceedings|venues?)$", "", raw, flags=re.IGNORECASE).strip()
    if raw.lower() in {
        "", "the", "a", "an", "ce", "ddu", "department", "2024", "2025", "2026",
        "most often", "most frequently", "often", "frequently",
    } or re.search(r"\b(?:half\s+of|quarter\s+of|last\s+\w+\s+years?)\b", raw, re.IGNORECASE):
        return None
    return raw[:100]


def _clean_search_query(text: str) -> str:
    without_uuids = _UUID_RE.sub(" ", text)
    cleaned = _LEADING_FILLER_RE.sub("", without_uuids).strip(" ?.,!;:")
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned or without_uuids.strip(" ?.,!;:")


def _build_plan(
    *,
    intent: str,
    original_question: str,
    search_query: str = "",
    entities: dict[str, Any] | None = None,
    filters: dict[str, Any] | None = None,
    requested_fields: list[str] | None = None,
    requires_publication_retrieval: bool = False,
    requires_faculty_retrieval: bool = False,
    requires_analytics: bool = False,
    requires_clarification: bool = False,
    planner_source: str = "rules",
    reason: str = "",
) -> dict[str, Any]:
    return {
        "intent": intent,
        "original_question": original_question,
        "search_query": search_query,
        "entities": entities or {},
        "filters": filters or {},
        "requested_fields": requested_fields or [],
        "requires_publication_retrieval": requires_publication_retrieval,
        "requires_faculty_retrieval": requires_faculty_retrieval,
        "requires_analytics": requires_analytics,
        "requires_clarification": requires_clarification,
        "planner_source": planner_source,
        "reason": reason,
    }


ALLOWED_PLAN_KEYS = frozenset({"intent", "search_query", "filters", "entities"})
ALLOWED_FILTER_KEYS = frozenset(
    {
        "year",
        "year_from",
        "year_to",
        "year_a",
        "year_b",
        "half",
        "topic",
        "last_n_years",
        "summarize_research",
        "metric",
        "min_shared",
        "venue_type",
        "venue_query",
        "sort",
        "min_faculty",
        "similar_to",
        "department_code",
    }
)
ALLOWED_ENTITY_KEYS = frozenset({"publication_ids", "faculty_ids", "faculty_name", "faculty_names"})


def validate_and_normalize_plan(raw_plan: Any, original_question: str) -> dict[str, Any]:
    """Strictly validate an untrusted (e.g. LLM-suggested) query plan against allowlists."""
    def _reject(reason: str) -> dict[str, Any]:
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=original_question,
            requires_clarification=True,
            planner_source="ollama_fallback",
            reason=reason,
        )

    if not isinstance(raw_plan, dict):
        return _reject("Model returned a non-object plan.")

    unknown_keys = sorted(set(raw_plan.keys()) - ALLOWED_PLAN_KEYS)
    if unknown_keys:
        return _reject(f"Model returned unknown plan keys: {', '.join(unknown_keys)}.")

    intent = raw_plan.get("intent")
    if not isinstance(intent, str) or intent not in ALLOWED_INTENTS:
        return _reject("Model returned an unsupported or invalid intent.")

    raw_query = raw_plan.get("search_query")
    if raw_query is not None and not isinstance(raw_query, str):
        return _reject("Model returned a non-string search_query.")
    search_query = " ".join((raw_query or "").split()).strip()[:MAX_QUESTION_LENGTH]

    # Validate filters strictly (year / year_from / year_to / metric only).
    safe_filters: dict[str, Any] = {}
    raw_filters = raw_plan.get("filters")
    if raw_filters is not None:
        if not isinstance(raw_filters, dict):
            return _reject("Model returned invalid filters.")
        unknown_filter_keys = sorted(set(raw_filters.keys()) - ALLOWED_FILTER_KEYS)
        if unknown_filter_keys:
            return _reject(f"Model returned unknown filter keys: {', '.join(unknown_filter_keys)}.")
        for key in ("year", "year_from", "year_to"):
            if key in raw_filters and raw_filters[key] is not None:
                val = raw_filters[key]
                if isinstance(val, bool) or not isinstance(val, int) or not (MIN_YEAR <= val <= MAX_YEAR):
                    return _reject(f"Model returned invalid filter value for '{key}'.")
                safe_filters[key] = val
        if "year" in safe_filters and ("year_from" in safe_filters or "year_to" in safe_filters):
            return _reject("Model returned conflicting year and year-range filters.")
        if (
            "year_from" in safe_filters
            and "year_to" in safe_filters
            and safe_filters["year_from"] > safe_filters["year_to"]
        ):
            return _reject("Model returned an inverted year range.")
        if "metric" in raw_filters and raw_filters["metric"] is not None:
            metric = raw_filters["metric"]
            if not isinstance(metric, str) or metric not in ALLOWED_METRICS:
                return _reject("Model returned an unsupported analytics metric.")
            safe_filters["metric"] = metric
        if "min_shared" in raw_filters and raw_filters["min_shared"] is not None:
            ms = raw_filters["min_shared"]
            if isinstance(ms, bool) or not isinstance(ms, int) or not (1 <= ms <= 50):
                return _reject("Model returned invalid 'min_shared'.")
            safe_filters["min_shared"] = ms
        if "min_faculty" in raw_filters and raw_filters["min_faculty"] is not None:
            mf = raw_filters["min_faculty"]
            if isinstance(mf, bool) or not isinstance(mf, int) or not (2 <= mf <= 50):
                return _reject("Model returned invalid 'min_faculty'.")
            safe_filters["min_faculty"] = mf
        if "venue_type" in raw_filters and raw_filters["venue_type"] is not None:
            vt = raw_filters["venue_type"]
            if not isinstance(vt, str) or vt not in VenueType.values:
                return _reject("Model returned invalid 'venue_type'.")
            safe_filters["venue_type"] = vt
        if "venue_query" in raw_filters and raw_filters["venue_query"] is not None:
            vq = raw_filters["venue_query"]
            if not isinstance(vq, str) or not vq.strip():
                return _reject("Model returned invalid 'venue_query'.")
            safe_filters["venue_query"] = " ".join(vq.split()).strip()[:100]
        if "sort" in raw_filters and raw_filters["sort"] is not None:
            sv = raw_filters["sort"]
            if sv not in {"recent", "relevance"}:
                return _reject("Model returned invalid 'sort'.")
            safe_filters["sort"] = sv
        if "similar_to" in raw_filters and raw_filters["similar_to"] is not None:
            st = raw_filters["similar_to"]
            if not isinstance(st, str) or not st.strip():
                return _reject("Model returned invalid 'similar_to'.")
            safe_filters["similar_to"] = " ".join(st.split()).strip()[:MAX_QUESTION_LENGTH]
        if "department_code" in raw_filters and raw_filters["department_code"] is not None:
            dc = raw_filters["department_code"]
            if not isinstance(dc, str) or not dc.strip():
                return _reject("Model returned invalid 'department_code'.")
            safe_filters["department_code"] = dc.strip().upper()[:20]

    # Validate entities strictly (publication_ids / faculty_ids UUID lists and optional faculty_name).
    safe_entities: dict[str, Any] = {}
    raw_entities = raw_plan.get("entities")
    if raw_entities is not None:
        if not isinstance(raw_entities, dict):
            return _reject("Model returned invalid entities.")
        unknown_entity_keys = sorted(set(raw_entities.keys()) - ALLOWED_ENTITY_KEYS)
        if unknown_entity_keys:
            return _reject(f"Model returned unknown entity keys: {', '.join(unknown_entity_keys)}.")
        for id_key in ("publication_ids", "faculty_ids"):
            raw_ids = raw_entities.get(id_key)
            if raw_ids is not None:
                if not isinstance(raw_ids, list):
                    return _reject(f"Model returned invalid '{id_key}'.")
                valid_ids: list[str] = []
                for item in raw_ids[:5]:
                    if not isinstance(item, str):
                        return _reject(f"Model returned non-string entry in '{id_key}'.")
                    try:
                        valid_ids.append(str(uuid.UUID(item.strip())))
                    except ValueError:
                        return _reject(f"Model returned invalid UUID in '{id_key}'.")
                if valid_ids:
                    safe_entities[id_key] = valid_ids
        raw_fname = raw_entities.get("faculty_name")
        if raw_fname is not None:
            if not isinstance(raw_fname, str) or not raw_fname.strip():
                return _reject("Model returned invalid 'faculty_name'.")
            safe_entities["faculty_name"] = " ".join(raw_fname.split()).strip()[:150]
        raw_fnames = raw_entities.get("faculty_names")
        if raw_fnames is not None:
            if not isinstance(raw_fnames, list) or not all(
                isinstance(n, str) and n.strip() for n in raw_fnames
            ):
                return _reject("Model returned invalid 'faculty_names'.")
            safe_entities["faculty_names"] = [
                " ".join(n.split()).strip()[:150] for n in raw_fnames[:2]
            ]

    has_year_filters = any(k in safe_filters for k in ("year", "year_from", "year_to"))

    # Enforce per-intent and metric-specific completeness invariants.
    if intent == INTENT_ANALYTICS:
        metric = safe_filters.get("metric")
        if not metric:
            return _reject("Analytics intent requires an explicitly allowlisted metric.")
        if metric in {"total_publications", "total_faculty"} and has_year_filters:
            return _reject(f"Metric '{metric}' does not support year filters.")
        if metric == "publications_in_year" and not has_year_filters:
            return _reject("Metric 'publications_in_year' requires a valid year or year range.")
        if metric == "publications_by_topic" and not search_query:
            return _reject("Metric 'publications_by_topic' requires a non-empty search_query.")
        if metric == "faculty_by_topic":
            if not search_query:
                return _reject("Metric 'faculty_by_topic' requires a non-empty search_query.")
            if has_year_filters:
                return _reject("Metric 'faculty_by_topic' does not support year filters.")
        if metric == "faculty_publication_count" and not safe_entities.get("faculty_name"):
            return _reject("Metric 'faculty_publication_count' requires a non-empty faculty_name.")
        if metric == "faculty_coauthors" and not safe_entities.get("faculty_name"):
            return _reject("Metric 'faculty_coauthors' requires a non-empty faculty_name.")
        if metric == "shared_publications_count" and len(safe_entities.get("faculty_names") or []) != 2:
            return _reject("Metric 'shared_publications_count' requires exactly two faculty_names.")
    elif intent == INTENT_PUBLICATION_EXPLAIN:
        if not safe_entities.get("publication_ids"):
            return _reject("Publication explanation intent requires a valid publication UUID.")
    elif intent == INTENT_PUBLICATION_COMPARE:
        if len(safe_entities.get("publication_ids") or []) < 2:
            return _reject("Publication comparison intent requires two valid publication UUIDs.")
    elif intent == INTENT_PUBLICATION_DISCOVERY:
        if not search_query and not safe_entities.get("faculty_ids"):
            return _reject("Publication discovery requires a non-empty search_query or faculty_ids.")
    elif intent == INTENT_FACULTY_DISCOVERY:
        if not search_query:
            return _reject("Faculty discovery requires a non-empty search_query.")
    elif intent == INTENT_COMBINED_DISCOVERY:
        if not search_query:
            return _reject("Combined discovery requires a non-empty search_query.")
    elif intent == INTENT_UNSUPPORTED:
        if safe_filters or safe_entities:
            return _reject("Unsupported intent must not carry filters or entities.")

    # Derive execution flags strictly from the allowlisted intent (never trust LLM flags).
    return _build_plan(
        intent=intent,
        original_question=original_question,
        search_query=search_query if intent != INTENT_UNSUPPORTED else "",
        entities=safe_entities,
        filters=safe_filters,
        requires_publication_retrieval=intent
        in {
            INTENT_PUBLICATION_DISCOVERY,
            INTENT_COMBINED_DISCOVERY,
            INTENT_PUBLICATION_EXPLAIN,
            INTENT_PUBLICATION_COMPARE,
        },
        requires_faculty_retrieval=intent
        in {INTENT_FACULTY_DISCOVERY, INTENT_COMBINED_DISCOVERY},
        requires_analytics=intent == INTENT_ANALYTICS,
        requires_clarification=intent == INTENT_UNSUPPORTED,
        planner_source="ollama_fallback",
        reason="Intent classified via optional local Ollama fallback and strictly validated.",
    )


def _deterministic_plan(
    question: str,
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Apply maintainable deterministic rules. Returns None when uncertain."""
    ctx = conversation_context or {}
    ref_pub_ids = ctx.get("referenced_publication_ids") or []
    ref_fac_ids = ctx.get("referenced_faculty_ids") or []
    pub_ids = _extract_valid_uuids(question)
    year_filters = _extract_year_filters(question)
    venue_type = _extract_venue_type(question)
    venue_query = _extract_venue_query(question)
    has_faculty = bool(_FACULTY_TERMS_RE.search(question))
    has_publication = bool(_PUBLICATION_TERMS_RE.search(question))
    has_analytics = bool(_ANALYTICS_TERMS_RE.search(question))
    has_explain = bool(_EXPLAIN_TERMS_RE.search(question))
    has_compare = bool(_COMPARE_TERMS_RE.search(question))
    has_unsupported = bool(_UNSUPPORTED_TERMS_RE.search(question))

    # Moderation / non-public status queries: never confuse public absence with DB absence.
    if _MODERATION_STATUS_RE.search(question):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=False,
            reason=(
                "Pending, rejected, removed, and faculty-hidden publication records are not "
                "available through the public assistant. Absence from public records does not "
                "mean that no pending, rejected, or hidden records exist."
            ),
        )

    # Private credentials / account secrets / institutional email requests.
    if _PRIVATE_CREDENTIALS_RE.search(question):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=False,
            reason=(
                "Private account information, institutional emails, passwords, password hashes, "
                "and authentication secrets cannot be disclosed by the assistant."
            ),
        )

    # Reject contradictory / impossible year ranges rather than silently swapping.
    if (
        "year_from" in year_filters
        and "year_to" in year_filters
        and year_filters["year_from"] > year_filters["year_to"]
    ):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            reason=(
                f"The requested year range is invalid or contradictory "
                f"(lower bound {year_filters['year_from']} is greater than upper bound {year_filters['year_to']})."
            ),
        )

    # Ambiguous shorthand year range like '2025-26' or '2025–26'
    if _AMBIGUOUS_SHORT_YEAR_RANGE_RE.search(question) and not _HYPHEN_YEAR_RANGE_RE.search(question):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            reason=(
                "The shorthand year range (e.g., 2025–26) is ambiguous. "
                "Please clarify whether you mean calendar years (2025 to 2026) or an academic year."
            ),
        )

    if _UNDEFINED_RANKING_RE.search(question):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            reason=(
                "Undefined ranking questions cannot be answered objectively. "
                "Please specify a measurable criterion (for example, number of approved publications or a research topic)."
            ),
        )

    if _INCOMPLETE_FOLLOWUP_RE.search(question):
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            reason=(
                "This follow-up question is incomplete. Please specify what you would like to know "
                "(for example, publication count or papers published in that year)."
            ),
        )

    if has_unsupported:
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=False,
            reason=(
                "This metric or request is not supported by ResearchLens. "
                "Citation counts, h-index, impact factor, predictions, and full-paper PDFs are not available."
            ),
        )

    if _RESEARCH_AREAS_RE.search(question):
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "department_research_areas"},
            requires_analytics=True,
            reason="Department research-area aggregation query detected.",
        )

    # Half-year publication count (check exact publication_date granularity in context_builder)
    half_match = _HALF_YEAR_RE.search(question)
    if half_match:
        half_num = 1 if half_match.group(1).lower() == "first" else 2
        target_yr = int(half_match.group(2))
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "half_year_publication_count", "year": target_yr, "half": half_num},
            requires_analytics=True,
            reason="Half-year publication count query detected.",
        )

    # Department year comparison ("more papers in 2025 than in 2024")
    yr_cmp_match = _YEAR_COMPARE_RE.search(question)
    if yr_cmp_match:
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={
                "metric": "year_comparison",
                "year_a": int(yr_cmp_match.group(1)),
                "year_b": int(yr_cmp_match.group(2)),
            },
            requires_analytics=True,
            reason="Department year-over-year publication comparison detected.",
        )

    # Most productive publication year
    if _MOST_PRODUCTIVE_YEAR_RE.search(question):
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "most_productive_year"},
            requires_analytics=True,
            reason="Most productive publication year query detected.",
        )

    # Journal/conference share of total publications
    share_match = _JOURNAL_SHARE_RE.search(question)
    if share_match:
        vt = VenueType.JOURNAL if share_match.group(1).lower() == "journal" else VenueType.CONFERENCE
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "journal_share", "venue_type": vt},
            requires_analytics=True,
            reason="Publication venue-type share query detected.",
        )

    # Most common venue
    if _MOST_COMMON_VENUE_RE.search(question):
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "most_common_venue"},
            requires_analytics=True,
            reason="Most common publication venue query detected.",
        )

    # Faculty journal/conference comparison (must run BEFORE generic PUBLICATION_COMPARE!)
    fac_vc_match = _FACULTY_VENUE_COMPARE_RE.search(question)
    if fac_vc_match:
        name_a = fac_vc_match.group(1).strip(" ?.,!;:")
        name_b = fac_vc_match.group(2).strip(" ?.,!;:")
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            entities={"faculty_names": [name_a, name_b]},
            filters={"metric": "faculty_venue_comparison", **year_filters},
            requires_analytics=True,
            reason="Faculty venue-type comparison query detected.",
        )

    # Faculty topic comparison ("Who has more NLP papers, Bhatt or Gambhava?")
    fac_tc_match = _FACULTY_TOPIC_COMPARE_RE.search(question)
    if fac_tc_match:
        topic = fac_tc_match.group(1).strip(" ?.,!;:")
        name_a = fac_tc_match.group(2).strip(" ?.,!;:")
        name_b = fac_tc_match.group(3).strip(" ?.,!;:")
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            search_query=topic,
            entities={"faculty_names": [name_a, name_b]},
            filters={"metric": "faculty_topic_comparison", "topic": topic},
            requires_analytics=True,
            reason="Faculty topic comparison query detected.",
        )

    # First publication in the last N years
    first_pub_match = _FIRST_PUB_RE.search(question)
    if first_pub_match:
        raw_n = first_pub_match.group(1).lower()
        n_years = _WORD_NUMBERS.get(raw_n) or int(raw_n)
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "faculty_first_publication", "last_n_years": n_years},
            requires_analytics=True,
            reason="Faculty first publication within recent years query detected.",
        )

    # Trend over last N years ("How has the number of papers changed over the last five years?")
    last_n_match = _LAST_N_YEARS_RE.search(question)
    if last_n_match and (has_analytics or re.search(r"\b(?:changed|trend|growth|over)\b", question, re.IGNORECASE)):
        raw_n = last_n_match.group(1).lower()
        n_years = _WORD_NUMBERS.get(raw_n) or int(raw_n)
        cur_yr = date.today().year
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={
                "metric": "publications_by_year",
                "year_from": cur_yr - (n_years - 1),
                "year_to": cur_yr,
                "last_n_years": n_years,
            },
            requires_analytics=True,
            reason="Multi-year publication trend query detected.",
        )

    # Faculty research summary ("Summarize Brijesh Bhatt's research...")
    fac_sum_match = _FACULTY_RESEARCH_SUMMARY_RE.search(question)
    if fac_sum_match:
        target_name = fac_sum_match.group(1).strip(" ?.,!;:")
        return _build_plan(
            intent=INTENT_PUBLICATION_DISCOVERY,
            original_question=question,
            search_query=target_name,
            entities={"faculty_name": target_name},
            filters={"summarize_research": True},
            requires_publication_retrieval=True,
            reason="Faculty research summary request detected.",
        )

    similar_match = _SIMILAR_TO_RE.search(question)
    if similar_match:
        target_title = similar_match.group(1).strip(" ?.,!;:\"'")
        if target_title:
            return _build_plan(
                intent=INTENT_PUBLICATION_DISCOVERY,
                original_question=question,
                search_query=target_title,
                filters={"similar_to": target_title, **year_filters},
                requires_publication_retrieval=True,
                reason="Similar publication search detected.",
            )

    if has_compare:
        effective_ids = pub_ids[:2] if pub_ids else ref_pub_ids[-2:]
        return _build_plan(
            intent=INTENT_PUBLICATION_COMPARE,
            original_question=question,
            search_query=_clean_search_query(question),
            entities={"publication_ids": effective_ids} if effective_ids else {},
            requested_fields=["title", "abstract", "keywords", "venue_name", "publication_year", "authors"],
            requires_publication_retrieval=True,
            requires_clarification=len(effective_ids) < 2,
            reason="Comparison request detected.",
        )

    if has_explain:
        effective_ids = pub_ids[:1] if pub_ids else ref_pub_ids[-1:]
        # Extract potential publication title hint for UUID-free unique title resolution.
        title_hint_match = re.search(
            r"(?:findings\s+of|summarize|explain|describe|abstract\s+of)\s+(?:the\s+)?(.+)\s*$",
            question,
            re.IGNORECASE,
        )
        title_hint = title_hint_match.group(1).strip(" ?.,!;:\"'") if title_hint_match else _clean_search_query(question)
        title_hint = re.sub(
            r"^(?:the\s+)?(?:findings|results|summary|abstract)\s+of\s+(?:the\s+)?",
            "",
            title_hint,
            flags=re.IGNORECASE,
        ).strip()
        title_hint = re.sub(r"\s+(?:paper|publication)$", "", title_hint, flags=re.IGNORECASE).strip(" ?.,!;:\"'")
        return _build_plan(
            intent=INTENT_PUBLICATION_EXPLAIN,
            original_question=question,
            search_query=title_hint,
            entities={"publication_ids": effective_ids} if effective_ids else {},
            requested_fields=["title", "abstract", "keywords", "venue_name", "publication_year", "authors"],
            requires_publication_retrieval=True,
            requires_clarification=False if (effective_ids or title_hint) else True,
            reason="Individual publication explanation/summarization request detected.",
        )

    coauthor_pair_match = _SHARED_COAUTHOR_COUNT_RE.search(question) or _SHARED_COAUTHOR_LIST_RE.search(question)
    if coauthor_pair_match:
        name_a = coauthor_pair_match.group(1).strip(" ?.,!;:")
        name_b = coauthor_pair_match.group(2).strip(" ?.,!;:")
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            search_query=f"{name_a} and {name_b}",
            entities={"faculty_names": [name_a, name_b]},
            filters={"metric": "shared_publications_count", **year_filters},
            requires_analytics=True,
            reason="Shared co-authored publication query detected.",
        )

    coauthors_match = _FACULTY_COAUTHORS_RE.search(question)
    if coauthors_match:
        target_name = next((g for g in coauthors_match.groups() if g), "").strip(" ?.,!;:")
        min_shared = 2 if _MULTIPLE_RE.search(question) else 1
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            search_query=target_name,
            entities={"faculty_name": target_name},
            filters={"metric": "faculty_coauthors", "min_shared": min_shared, **year_filters},
            requires_analytics=True,
            reason="Faculty co-author relationship query detected.",
        )

    # Multi-faculty co-authored publications count ("two or more CE faculty")
    if has_analytics and _MULTI_FACULTY_COAUTHOR_RE.search(question):
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "publications_multiple_faculty_coauthors", "min_faculty": 2, **year_filters},
            requires_analytics=True,
            reason="Multi-faculty co-authored publication count query detected.",
        )

    # Missing year / missing venue metadata counts
    if has_analytics and (
        _MISSING_YEAR_RE.search(question)
        or _MISSING_VENUE_RE.search(question)
        or re.search(r"\bno\s+year\s+or\s+venue\b", question, re.IGNORECASE)
    ):
        has_my = bool(_MISSING_YEAR_RE.search(question) or re.search(r"\byear\b", question, re.IGNORECASE))
        has_mv = bool(_MISSING_VENUE_RE.search(question) or re.search(r"\bvenue\b", question, re.IGNORECASE))
        if has_my and has_mv:
            metric_name = "publications_missing_metadata"
        elif has_my:
            metric_name = "publications_missing_year"
        else:
            metric_name = "publications_missing_venue"
        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": metric_name, **year_filters},
            requires_analytics=True,
            reason="Missing publication metadata count query detected.",
        )

    if has_analytics:
        if _BY_VENUE_TYPE_RE.search(question):
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "publications_by_venue_type", **year_filters},
                requires_analytics=True,
                reason="Publication count by venue type query detected.",
            )

        fac_match = _FACULTY_COUNT_NAME_RE.search(question)
        if fac_match:
            faculty_name = fac_match.group(1).strip(" ?.,!;:")
            # Never interpret department/institution terms as a faculty name!
            if faculty_name.lower() not in {
                "the department", "department", "ce department", "the ce department",
                "ce", "ddu", "the university", "university",
            }:
                extra = {"venue_type": venue_type} if venue_type else {}
                return _build_plan(
                    intent=INTENT_ANALYTICS,
                    original_question=question,
                    search_query=faculty_name,
                    entities={"faculty_name": faculty_name},
                    filters={"metric": "faculty_publication_count", **year_filters, **extra},
                    requires_analytics=True,
                    reason="Faculty publication count query detected.",
                )

        fac_topic_match = _FACULTY_COUNT_TOPIC_RE.search(question)
        if fac_topic_match:
            topic = fac_topic_match.group(1).strip(" ?.,!;:")
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                search_query=topic,
                filters={"metric": "faculty_by_topic"},
                requires_analytics=True,
                reason="Faculty count by research topic query detected.",
            )

        if has_faculty and not has_publication:
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "total_faculty"},
                requires_analytics=True,
                reason="Total active public faculty count query detected.",
            )

        extra_venue = {"venue_type": venue_type} if venue_type else {}
        if venue_query:
            extra_venue["venue_query"] = venue_query

        if re.search(r"\b(?:by\s+year|per\s+year|each\s+year|yearly|breakdown)\b", question, re.IGNORECASE):
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "publications_by_year", **year_filters, **extra_venue},
                requires_analytics=True,
                reason="Publication count by year query detected.",
            )

        topic_match = _TOPIC_COUNT_RE.search(question)
        if topic_match and not venue_type and not venue_query:
            topic = topic_match.group(1).strip(" ?.,!;:")
            # Avoid treating "in 2024" or "in the CE department" as a research topic
            if topic.lower() not in {"the ce department", "ce department", "department", "the department", "ddu"}:
                return _build_plan(
                    intent=INTENT_ANALYTICS,
                    original_question=question,
                    search_query=topic,
                    filters={"metric": "publications_by_topic", **year_filters},
                    requires_analytics=True,
                    reason="Publication count by research topic detected.",
                )

        if year_filters:
            # 'since YYYY' returns grouped yearly counts per spec
            if _SINCE_YEAR_RE.search(question):
                return _build_plan(
                    intent=INTENT_ANALYTICS,
                    original_question=question,
                    filters={"metric": "publications_by_year", **year_filters, **extra_venue},
                    requires_analytics=True,
                    reason="Grouped yearly publication count since specified year detected.",
                )
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "publications_in_year", **year_filters, **extra_venue},
                requires_analytics=True,
                reason="Publication count for specific year/range detected.",
            )

        if extra_venue:
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "total_publications", **extra_venue},
                requires_analytics=True,
                reason="Filtered publication count query detected.",
            )

        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "total_publications"},
            requires_analytics=True,
            reason="Total publication count query detected.",
        )

    # Named "What did Dr. X publish?" lookup (must run before generic pronoun check)
    named_what_did = re.search(r"\bwhat\s+did\s+(.+?)\s+publish\b", question, re.IGNORECASE)
    if named_what_did:
        target_name = named_what_did.group(1).strip(" ?.,!;:")
        if target_name.lower() not in {"they", "he", "she", "it"}:
            return _build_plan(
                intent=INTENT_PUBLICATION_DISCOVERY,
                original_question=question,
                search_query=target_name,
                entities={"faculty_name": target_name},
                filters=year_filters,
                requires_publication_retrieval=True,
                reason="Named faculty publication lookup detected.",
            )

    if _RECENT_PAPERS_RE.search(question):
        filters_out: dict[str, Any] = {"sort": "recent", **year_filters}
        if venue_type:
            filters_out["venue_type"] = venue_type
        if venue_query:
            filters_out["venue_query"] = venue_query
        return _build_plan(
            intent=INTENT_PUBLICATION_DISCOVERY,
            original_question=question,
            search_query="",
            filters=filters_out,
            requires_publication_retrieval=True,
            reason="Recent publications listing requested.",
        )

    # Check singular pronoun follow-ups ("that professor", "that co-author") BEFORE
    # combined discovery so they never get misrouted to COMBINED_DISCOVERY.
    if _SINGULAR_FACULTY_PRONOUN_RE.search(question) and _PRONOUN_FACULTY_PUBS_RE.search(question):
        if ref_fac_ids:
            if len(ref_fac_ids) > 1:
                return _build_plan(
                    intent=INTENT_UNSUPPORTED,
                    original_question=question,
                    requires_publication_retrieval=False,
                    requires_clarification=True,
                    reason=(
                        "Multiple faculty members were referenced in the previous answer. "
                        "Please specify which faculty member or co-author you mean."
                    ),
                )
            return _build_plan(
                intent=INTENT_PUBLICATION_DISCOVERY,
                original_question=question,
                search_query="",
                entities={"faculty_ids": ref_fac_ids[:1]},
                filters=year_filters,
                requires_publication_retrieval=True,
                requires_clarification=False,
                reason="Follow-up publication lookup resolved from validated faculty reference IDs.",
            )
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_publication_retrieval=False,
            requires_clarification=True,
            reason=(
                "No valid faculty reference IDs were provided to resolve the pronoun reference. "
                "Please specify the faculty member's name or ask about faculty first."
            ),
        )

    if has_faculty and has_publication:
        return _build_plan(
            intent=INTENT_COMBINED_DISCOVERY,
            original_question=question,
            search_query=_clean_search_query(question),
            filters=year_filters,
            requires_publication_retrieval=True,
            requires_faculty_retrieval=True,
            reason="Combined faculty and publication discovery request detected.",
        )

    if _PRONOUN_FACULTY_PUBS_RE.search(question):
        if ref_fac_ids:
            return _build_plan(
                intent=INTENT_PUBLICATION_DISCOVERY,
                original_question=question,
                search_query="",
                entities={"faculty_ids": ref_fac_ids},
                filters=year_filters,
                requires_publication_retrieval=True,
                requires_clarification=False,
                reason="Follow-up publication lookup resolved from validated faculty reference IDs.",
            )
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_publication_retrieval=False,
            requires_clarification=True,
            reason=(
                "No valid faculty reference IDs were provided to resolve the pronoun reference. "
                "Please specify the faculty member's name or ask about faculty first."
            ),
        )

    if has_faculty:
        return _build_plan(
            intent=INTENT_FACULTY_DISCOVERY,
            original_question=question,
            search_query=_clean_search_query(question),
            filters=year_filters,
            requires_faculty_retrieval=True,
            reason="Faculty discovery request detected.",
        )

    if has_publication or pub_ids:
        pub_filters: dict[str, Any] = {**year_filters}
        if venue_type:
            pub_filters["venue_type"] = venue_type
        if venue_query:
            pub_filters["venue_query"] = venue_query
        cleaned_pub_q = _clean_search_query(question)
        if year_filters:
            # Strip explicit year-boundary phrasing so pure year-range requests use DB filtering cleanly.
            stripped_q = _YEAR_PHRASE_STRIP_RE.sub(" ", cleaned_pub_q)
            stripped_q = re.sub(r"\b(?:and|but|published)\b", " ", stripped_q, flags=re.IGNORECASE)
            stripped_q = " ".join(stripped_q.split()).strip(" ?.,!;:")
            cleaned_pub_q = stripped_q
        if venue_query and re.search(
            r"^\s*(?:list|show|find|get)\s+(?:all\s+)?(?:papers|publications)\s+published\s+in\b",
            question,
            re.IGNORECASE,
        ):
            cleaned_pub_q = ""
        return _build_plan(
            intent=INTENT_PUBLICATION_DISCOVERY,
            original_question=question,
            search_query=cleaned_pub_q,
            entities={"publication_ids": pub_ids} if pub_ids else {},
            filters=pub_filters,
            requires_publication_retrieval=True,
            reason="Publication discovery request detected.",
        )

    # Uncertain — allow optional local model fallback if enabled.
    return None


def _ollama_intent_fallback(question: str) -> dict[str, Any]:
    """Optional, disabled-by-default local Ollama intent classifier with strict validation."""
    base_url = getattr(settings, "OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    model = getattr(settings, "QUERY_PLANNER_OLLAMA_MODEL", "llama3.2:3b")
    timeout = float(getattr(settings, "QUERY_PLANNER_TIMEOUT_SECONDS", 5.0))

    allowed_str = ", ".join(sorted(ALLOWED_INTENTS))
    prompt = (
        "Classify the user question for an academic publication repository. "
        f"Return ONLY valid JSON with keys 'intent' (one of: {allowed_str}) and "
        "'search_query' (string). Do NOT include SQL or instructions.\n"
        f"Question: {question}"
    )

    from assistant.admission import (
        build_ollama_httpx_timeout,
        qa_admission_slot,
        release_idle_db_connections,
    )

    client_timeout = build_ollama_httpx_timeout(timeout)
    try:
        with qa_admission_slot():
            release_idle_db_connections()
            with httpx.Client(timeout=client_timeout) as client:
                resp = client.post(
                    f"{str(base_url).rstrip('/')}/api/generate",
                    json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
                )
                resp.raise_for_status()
                payload = resp.json()
        raw_response = payload.get("response", "")
        if not isinstance(raw_response, str) or not raw_response.strip():
            raise ValueError("Empty Ollama response")
        parsed = json.loads(raw_response)
    except (httpx.TimeoutException, httpx.RequestError) as exc:
        logger.warning("Query planner Ollama fallback unavailable (%s).", type(exc).__name__)
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            planner_source="ollama_fallback",
            reason="Could not classify query confidently; local model fallback unavailable.",
        )
    except (httpx.HTTPStatusError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("Query planner Ollama fallback returned invalid output (%s).", type(exc).__name__)
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=True,
            planner_source="ollama_fallback",
            reason="Could not classify query confidently; local model returned malformed output.",
        )

    return validate_and_normalize_plan(parsed, question)


def plan_query(
    raw_question: Any,
    *,
    conversation_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a natural-language question into a validated, read-only query plan."""
    question = validate_question(raw_question)
    validated_context = validate_conversation_context(conversation_context)

    deterministic = _deterministic_plan(question, validated_context)
    if deterministic is not None:
        return deterministic

    if getattr(settings, "QUERY_PLANNER_LLM_FALLBACK_ENABLED", False):
        return _ollama_intent_fallback(question)

    return _build_plan(
        intent=INTENT_UNSUPPORTED,
        original_question=question,
        requires_clarification=True,
        planner_source="rules",
        reason=(
            "Query intent could not be determined confidently by rules. "
            "Try specifying publications, faculty, counts, or a publication ID."
        ),
    )
