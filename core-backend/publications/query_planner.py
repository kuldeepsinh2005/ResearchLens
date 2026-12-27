"""Deterministic-first query planner with optional local Ollama intent fallback (Step 6).

Produces a strictly validated, read-only query plan for Django orchestration.
Never generates SQL, never invokes arbitrary endpoints, and never mutates data.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

import httpx
from django.conf import settings
from rest_framework.exceptions import ValidationError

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
_YEAR_RANGE_RE = re.compile(r"\b(?:between|from)\s+(19\d{2}|20\d{2})\s+(?:and|to|-)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)

_FACULTY_TERMS_RE = re.compile(
    r"\b(?:faculty|professor|professors|prof\.?|teacher|teachers|researcher|researchers|who\s+works?|who\s+researches?|experts?\s+in)\b",
    re.IGNORECASE,
)
_PUBLICATION_TERMS_RE = re.compile(
    r"\b(?:paper|papers|publication|publications|article|articles|published|journal|conference|research\s+on|research\s+about|studies?\s+on|work\s+on)\b",
    re.IGNORECASE,
)
_ANALYTICS_TERMS_RE = re.compile(
    r"\b(?:how\s+many|count|number\s+of|total\s+number|statistics|stats|breakdown|by\s+year|per\s+year|yearly)\b",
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
_UNSUPPORTED_TERMS_RE = re.compile(
    r"\b(?:predict|forecast|stock\s+price|weather|next\s+major\s+breakthrough|who\s+will\s+win|write\s+code\s+for|joke|recipe|capital\s+of|citation\s+count|h-?index|impact\s+factor|download\s+pdf)\b",
    re.IGNORECASE,
)
_FACULTY_COUNT_NAME_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:does|did|has)\s+(.+?)\s+"
    r"(?:have|publish|published)(?:\s+(?:in\s+\d{4}|between\s+\d{4}\s+(?:and|to|-)\s+\d{4}|from\s+\d{4}\s+to\s+\d{4}))?\??$",
    re.IGNORECASE,
)
_TOPIC_COUNT_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:are\s+)?(?:about|on|related\s+to|associated\s+with|in)\s+(.+?)"
    r"(?:\s+(?:in\s+\d{4}|between\s+\d{4}\s+(?:and|to|-)\s+\d{4}|from\s+\d{4}\s+to\s+\d{4}))?\??$",
    re.IGNORECASE,
)
_FACULTY_COUNT_TOPIC_RE = re.compile(
    r"how\s+many\s+(?:faculty(?:\s+members?)?|professors?|researchers?)\s+"
    r"(?:are\s+)?(?:(?:work|works|working|focus|focuses|focusing|specialize|specializes|specializing)\s+(?:on|in|about)|"
    r"(?:research|researches|researching)(?:\s+(?:on|in|about))?)\s+(.+?)\??$",
    re.IGNORECASE,
)
_PRONOUN_FACULTY_PUBS_RE = re.compile(
    r"(?:\bwhat\s+(?:other\s+)?(?:papers|publications)\s+(?:have|did)\s+they\b|"
    r"\bwhich\s+(?:other\s+)?(?:papers|publications)\s+(?:have|did)\s+they\b|"
    r"\b(?:about|for)\s+(?:that|this|the\s+same|the\s+other)\s+(?:co-?author|professor|faculty(?:\s+member)?|author)\b|"
    r"\bshow\s+their\s+(?:other\s+)?(?:papers|publications)\b|"
    r"\btheir\s+(?:other\s+)?(?:papers|publications|work)\b|"
    r"\b(?:papers|publications)\s+(?:they\s+)?(?:have\s+)?(?:written|published)\b|"
    r"\bwhat\s+have\s+they\s+published\b)",
    re.IGNORECASE,
)
_SHARED_COAUTHOR_COUNT_RE = re.compile(
    r"how\s+many\s+(?:papers|publications)\s+(?:have|did)\s+(.+?)\s+and\s+(.+?)\s+"
    r"(?:co-?authored|published|written)\s*(?:together)?",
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
    range_match = _YEAR_RANGE_RE.search(text)
    if range_match:
        y1 = int(range_match.group(1))
        y2 = int(range_match.group(2))
        if MIN_YEAR <= y1 <= MAX_YEAR and MIN_YEAR <= y2 <= MAX_YEAR:
            return {"year_from": min(y1, y2), "year_to": max(y1, y2)}
    years = [int(y) for y in _YEAR_RE.findall(text) if MIN_YEAR <= int(y) <= MAX_YEAR]
    if len(years) == 1:
        return {"year": years[0]}
    return {}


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
ALLOWED_FILTER_KEYS = frozenset({"year", "year_from", "year_to", "metric", "min_shared"})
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
    has_faculty = bool(_FACULTY_TERMS_RE.search(question))
    has_publication = bool(_PUBLICATION_TERMS_RE.search(question))
    has_analytics = bool(_ANALYTICS_TERMS_RE.search(question))
    has_explain = bool(_EXPLAIN_TERMS_RE.search(question))
    has_compare = bool(_COMPARE_TERMS_RE.search(question))
    has_unsupported = bool(_UNSUPPORTED_TERMS_RE.search(question))

    if has_unsupported:
        return _build_plan(
            intent=INTENT_UNSUPPORTED,
            original_question=question,
            requires_clarification=False,
            reason="Question requests out-of-scope prediction, external info, or unsupported metric.",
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
        return _build_plan(
            intent=INTENT_PUBLICATION_EXPLAIN,
            original_question=question,
            search_query=_clean_search_query(question),
            entities={"publication_ids": effective_ids} if effective_ids else {},
            requested_fields=["title", "abstract", "keywords", "venue_name", "publication_year", "authors"],
            requires_publication_retrieval=True,
            requires_clarification=len(effective_ids) == 0,
            reason="Individual publication explanation/summarization request detected.",
        )

    coauthor_pair_match = _SHARED_COAUTHOR_COUNT_RE.search(question)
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
            reason="Shared co-authored publication count query detected.",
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

    if has_analytics:
        fac_match = _FACULTY_COUNT_NAME_RE.search(question)
        if fac_match:
            faculty_name = fac_match.group(1).strip(" ?.,!;:")
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                search_query=faculty_name,
                entities={"faculty_name": faculty_name},
                filters={"metric": "faculty_publication_count", **year_filters},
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

        if re.search(r"\b(?:by\s+year|per\s+year|yearly|breakdown)\b", question, re.IGNORECASE):
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "publications_by_year", **year_filters},
                requires_analytics=True,
                reason="Publication count by year query detected.",
            )

        topic_match = _TOPIC_COUNT_RE.search(question)
        if topic_match:
            topic = topic_match.group(1).strip(" ?.,!;:")
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                search_query=topic,
                filters={"metric": "publications_by_topic", **year_filters},
                requires_analytics=True,
                reason="Publication count by research topic detected.",
            )

        if year_filters:
            return _build_plan(
                intent=INTENT_ANALYTICS,
                original_question=question,
                filters={"metric": "publications_in_year", **year_filters},
                requires_analytics=True,
                reason="Publication count for specific year/range detected.",
            )

        return _build_plan(
            intent=INTENT_ANALYTICS,
            original_question=question,
            filters={"metric": "total_publications"},
            requires_analytics=True,
            reason="Total publication count query detected.",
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
            # Prefer the single most relevant referenced faculty ID when unambiguous.
            return _build_plan(
                intent=INTENT_PUBLICATION_DISCOVERY,
                original_question=question,
                search_query="",
                entities={"faculty_ids": ref_fac_ids[:1] if "co-author" in question.lower() or "coauthor" in question.lower() or "other author" in question.lower() else ref_fac_ids},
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
        return _build_plan(
            intent=INTENT_PUBLICATION_DISCOVERY,
            original_question=question,
            search_query=_clean_search_query(question),
            entities={"publication_ids": pub_ids} if pub_ids else {},
            filters=year_filters,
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

    try:
        with httpx.Client(timeout=timeout) as client:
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
