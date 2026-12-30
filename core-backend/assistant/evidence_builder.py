"""Bounded factual EvidenceBundle builder and server-side citation registry (QA-5).

Consumes QA-4's structured `/ask/` body (built from QA-3 typed execution results)
and constructs a compact, redacted, strictly factual evidence bundle bounded by
`MAX_EVIDENCE_CHARS = 10000`.

Trust guarantees:
  - Semantic suggestions (`suggestions` / `SuggestionSet`) NEVER enter factual
    evidence items, factual metrics, or citation mappings.
  - Opaque citation tags use non-colliding prefixes:
      [P1..] Publication | [F1..] FacultyProfile | [D1..] Department | [A1..] PublicationAuthor
  - External URLs are strictly validated via `urllib.parse.urlparse` (`http`/`https`,
    non-empty `netloc`, no embedded username/password).
  - Internal publication/faculty routes are minted server-side only from valid UUIDs.
  - Sensitive/internal fields are defensively stripped even if ever present.
  - Flags are aggregated from ALL three QA-3/QA-4 sources (`warnings`,
    `provenance["notes"]`, and `data["completeness"]` / row fields).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any
from urllib.parse import urlparse
import uuid

from assistant.config import MAX_EVIDENCE_CHARS
from assistant.trace_utils import sanitize_text_snippet

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

_EXCLUDED_FIELDS: frozenset[str] = frozenset({
    "email",
    "institutional_email",
    "user.email",
    "user.password",
    "password",
    "password_hash",
    "unclaimed_faculty_ids",
    "approval_status",
    "is_removed",
    "embedding",
    "embeddings",
    "last_updated_by",
    "updated_by_id",
    "last_login",
    "is_superuser",
    "is_staff",
    "user_permissions",
})

_KNOWN_NOTE_FLAGS: frozenset[str] = frozenset({
    "scan_incomplete",
    "total_count_is_lower_bound",
    "intermediate_partner_budget_exceeded",
    "shared_pub_ids_capped",
    "hop2_skipped_incomplete_hop1_exclusion",
    "threshold_uncalibrated",
    "relaxed_or_fallback_used",
    "is_ambiguous_faculty_match",
    "is_ambiguous_external",
})

_URL_FIELDS: tuple[str, ...] = (
    "paper_url",
    "source_url",
    "official_profile_url",
    "scholar_profile_url",
)

_TEXT_TRIM_LIMITS: dict[str, int] = {
    "abstract": 280,
    "title": 240,
    "qualifications": 180,
    "research_interests": 220,
    "venue_name": 160,
    "publisher": 140,
}


def _is_valid_uuid(raw: Any) -> bool:
    if not isinstance(raw, str):
        return False
    stripped = raw.strip()
    if not _UUID_RE.match(stripped):
        return False
    try:
        uuid.UUID(stripped)
        return True
    except ValueError:
        return False


def validate_external_url(raw: Any) -> str | None:
    """Permit strictly http/https URLs with non-empty host and no embedded credentials."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 1000:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if not parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return cleaned


def _strip_prefix(key: str) -> str:
    return key.split(".", 1)[1] if "." in key else key


def _is_excluded_field(key: str) -> bool:
    lower = key.lower()
    bare = _strip_prefix(lower)
    return lower in _EXCLUDED_FIELDS or bare in _EXCLUDED_FIELDS


def _sanitize_value(key: str, value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        bare = _strip_prefix(key)
        if bare in _URL_FIELDS:
            return validate_external_url(value)
        limit = _TEXT_TRIM_LIMITS.get(bare, 240)
        return sanitize_text_snippet(value, max_chars=limit)
    if isinstance(value, list):
        if _strip_prefix(key) in {"shared_publication_ids", "approved_publication_ids"}:
            return [str(x) for x in value[:10] if isinstance(x, str)]
        return [_sanitize_value(key, v) for v in value[:15]]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in list(value.items())[:25]:
            if _is_excluded_field(str(k)):
                continue
            out[str(k)] = _sanitize_value(str(k), v)
        return out
    return str(value)[:120]


def _prefix_for_entity(entity_name: str | None) -> str | None:
    if entity_name == "Publication":
        return "P"
    if entity_name == "FacultyProfile":
        return "F"
    if entity_name == "Department":
        return "D"
    if entity_name == "PublicationAuthor":
        return "A"
    return None


def _internal_path_for(entity_name: str, record_id: str, row: dict[str, Any]) -> str | None:
    if entity_name == "Publication" and _is_valid_uuid(record_id):
        return f"/publications/{record_id}"
    if entity_name == "FacultyProfile" and _is_valid_uuid(record_id):
        return f"/faculty/{record_id}"
    if entity_name == "PublicationAuthor":
        pub_id = row.get("PublicationAuthor.publication_id") or row.get("publication_id")
        if _is_valid_uuid(pub_id):
            return f"/publications/{str(pub_id).strip()}"
    return None


def _detect_row_entity(row: dict[str, Any], default_entity: str | None) -> str | None:
    if "Publication.id" in row or "Publication.title" in row:
        return "Publication"
    if "FacultyProfile.id" in row or "FacultyProfile.full_name" in row:
        return "FacultyProfile"
    if "Department.id" in row or "Department.code" in row:
        return "Department"
    if "PublicationAuthor.id" in row or "PublicationAuthor.author_name" in row:
        return "PublicationAuthor"
    if default_entity in {"Publication", "FacultyProfile", "Department", "PublicationAuthor"}:
        return default_entity
    return None


def _extract_record_id(row: dict[str, Any], entity_name: str | None) -> str | None:
    candidates: list[Any] = []
    if entity_name:
        candidates.append(row.get(f"{entity_name}.id"))
    candidates.extend([row.get("id"), row.get("record_id")])
    for c in candidates:
        if isinstance(c, str) and c.strip():
            return c.strip()
    return None


def _extract_label(row: dict[str, Any], entity_name: str | None) -> str:
    keys: tuple[str, ...]
    if entity_name == "Publication":
        keys = ("Publication.title", "title", "label")
    elif entity_name == "FacultyProfile":
        keys = ("FacultyProfile.full_name", "full_name", "label")
    elif entity_name == "Department":
        code = row.get("Department.code") or row.get("code")
        name = row.get("Department.name") or row.get("name")
        if code and name:
            return sanitize_text_snippet(f"{code} — {name}", max_chars=160)
        keys = ("Department.name", "name", "Department.code", "code", "label")
    elif entity_name == "PublicationAuthor":
        keys = ("PublicationAuthor.author_name", "author_name", "label")
    else:
        keys = ("label", "title", "full_name", "name", "author_name")
    for k in keys:
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            return sanitize_text_snippet(val, max_chars=160)
    return entity_name or "Record"


def _extract_external_urls(row: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for k, v in row.items():
        if _strip_prefix(str(k)) in _URL_FIELDS:
            safe_url = validate_external_url(v)
            if safe_url and safe_url not in found:
                found.append(safe_url)
    return found


def format_explain_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert an EXPLAIN_RESULT row into a concise, human-readable structured item."""
    target = str(row.get("explain_target") or "interpretation")
    if target == "filters":
        filters = row.get("applied_filters") or []
        summary = (
            "Applied filters: " + "; ".join(str(x) for x in filters)
            if filters
            else "No filters were applied."
        )
        return {"explain_target": target, "summary": summary, "details": [str(x) for x in filters[:15]]}
    if target == "visibility":
        rules = [str(r) for r in (row.get("rules") or [])][:10]
        scope = row.get("caller_scope") or "PUBLIC"
        summary = f"Visibility rules enforced under {scope} scope."
        return {"explain_target": target, "summary": summary, "details": rules}
    if target == "completeness":
        comp = row.get("completeness") if isinstance(row.get("completeness"), dict) else {}
        dc = row.get("data_completeness")
        parts: list[str] = []
        if dc:
            parts.append(str(dc))
        for k, v in comp.items():
            if isinstance(v, dict):
                parts.append(f"{k}: " + ", ".join(f"{sk}={sv}" for sk, sv in v.items()))
            else:
                parts.append(f"{k}: {v}")
        summary = "; ".join(parts) if parts else "Completeness metadata recorded with no missing-field flags."
        return {"explain_target": target, "summary": summary, "details": parts}
    if target == "provenance":
        up = row.get("upstream_provenance") if isinstance(row.get("upstream_provenance"), dict) else {}
        parts = []
        for k in ("operation_type", "result_type", "status", "count_unit", "metric_unit", "association_scope", "match_quality", "actual_count", "requested_count", "truncated"):
            if up.get(k) is not None:
                parts.append(f"{k}={up.get(k)}")
        notes = [str(n) for n in (up.get("notes") or [])][:10]
        summary = "Provenance: " + (", ".join(parts) if parts else "no additional details.")
        return {"explain_target": target, "summary": summary, "details": parts + notes}
    notes = [str(n) for n in (row.get("notes") or [])][:10]
    parts = [f"result_type={row.get('result_type')}", f"status={row.get('status')}"]
    if row.get("formula"):
        parts.append(f"formula={row.get('formula')}")
    summary = "Interpretation: " + ", ".join(parts)
    if notes:
        summary += f"; notes: {', '.join(notes)}"
    return {"explain_target": target, "summary": summary, "details": parts + notes}


def _collect_all_flags(
    ask_body: dict[str, Any],
    data: dict[str, Any] | None,
    provenance: dict[str, Any] | None,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Read QA-3/QA-4 contract flags from ALL three sources (warnings, provenance.notes, data/rows)."""
    warnings = [str(w) for w in (ask_body.get("warnings") or [])]
    notes = [str(n) for n in ((provenance or {}).get("notes") or [])]
    combined = set(warnings) | set(notes)

    completeness = dict((data or {}).get("completeness") or {}) if isinstance(data, dict) else {}
    has_ambig_fac = "is_ambiguous_faculty_match" in combined or any(
        isinstance(r, dict) and bool(r.get("is_ambiguous_faculty_match")) for r in rows
    )
    has_ambig_ext = "is_ambiguous_external" in combined or any(
        isinstance(r, dict) and bool(r.get("is_ambiguous_external")) for r in rows
    )
    has_raw_name_match = any(
        isinstance(r, dict) and r.get("match_kind") == "raw_name_match" for r in rows
    )
    has_hop2 = any(
        isinstance(r, dict) and r.get("hop_distance") == 2 for r in rows
    )
    has_partial_lexical = (
        (provenance or {}).get("match_quality") == "PARTIAL_LEXICAL"
        or "relaxed_or_fallback_used" in combined
        or any(isinstance(r, dict) and r.get("match_quality") == "PARTIAL_LEXICAL" for r in rows)
    )
    missing_ri = completeness.get("missing_research_interests")
    pub_date_comp = completeness.get("publication_date")

    return {
        "scan_incomplete": "scan_incomplete" in combined,
        "total_count_is_lower_bound": "total_count_is_lower_bound" in combined,
        "intermediate_partner_budget_exceeded": "intermediate_partner_budget_exceeded" in combined,
        "shared_pub_ids_capped": "shared_pub_ids_capped" in combined,
        "hop2_skipped_incomplete_hop1_exclusion": "hop2_skipped_incomplete_hop1_exclusion" in combined,
        "threshold_uncalibrated": "threshold_uncalibrated" in combined,
        "relaxed_or_fallback_used": "relaxed_or_fallback_used" in combined,
        "partial_lexical": has_partial_lexical,
        "is_ambiguous_faculty_match": has_ambig_fac,
        "is_ambiguous_external": has_ambig_ext,
        "has_raw_name_match": has_raw_name_match,
        "has_hop2": has_hop2,
        "missing_research_interests": missing_ri if isinstance(missing_ri, int) and not isinstance(missing_ri, bool) else 0,
        "publication_date_completeness": pub_date_comp if isinstance(pub_date_comp, dict) else None,
        "truncated_by_executor": bool((provenance or {}).get("truncated")),
        "raw_notes": sorted(n for n in combined if n in _KNOWN_NOTE_FLAGS),
    }


def _compute_numeric_flags(
    result_type: str | None,
    data: dict[str, Any] | None,
) -> tuple[bool, Any, dict[str, Any] | None]:
    """Return `(has_null_numeric_value, display_scalar, normalized_comparison)`."""
    if not isinstance(data, dict):
        return False, None, None
    comp = data.get("comparison") if isinstance(data.get("comparison"), dict) else None
    if result_type == "ComparisonResult" and comp is not None:
        val = comp.get("value")
        mode = comp.get("mode")
        if mode == "side_by_side":
            return False, None, {
                "mode": mode,
                "left": comp.get("left"),
                "right": comp.get("right"),
                "value": val if isinstance(val, dict) else {"left": comp.get("left"), "right": comp.get("right")},
                "count_unit": comp.get("count_unit"),
                "metric_unit": comp.get("metric_unit"),
                "association_scope": comp.get("association_scope"),
            }
        has_null = val is None
        return has_null, ("N/A" if has_null else val), {
            "mode": mode,
            "left": comp.get("left"),
            "right": comp.get("right"),
            "value": "N/A" if has_null else val,
            "raw_value": val,
            "count_unit": comp.get("count_unit"),
            "metric_unit": comp.get("metric_unit"),
            "association_scope": comp.get("association_scope"),
        }
    if result_type in {"AggregateResult", "ScalarResult"}:
        scalar = data.get("scalar_value")
        has_null = scalar is None
        return has_null, ("N/A" if has_null else scalar), None
    return False, None, None


@dataclass
class EvidenceBundle:
    """Typed, strictly factual evidence container produced for QA-5 synthesis & verification."""

    status: str
    domain_state: str | None
    result_type: str | None
    entity_name: str | None
    is_explain_result: bool
    has_factual_data: bool
    items: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    citation_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    scalar_display: Any = None
    has_null_numeric_value: bool = False
    comparison: dict[str, Any] | None = None
    formula: str | None = None
    group_by_fields: list[str] = field(default_factory=list)
    total_count: int | None = None
    requested_count: int | None = None
    actual_count: int | None = None
    count_unit: str | None = None
    metric_unit: str | None = None
    association_scope: str | None = None
    match_quality: str | None = None
    completeness: dict[str, Any] = field(default_factory=dict)
    flags: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    evidence_truncated: bool = False
    omitted_row_count: int = 0
    error_code: str | None = None
    suggestions_count: int = 0
    excluded_suggestion_ids: frozenset[str] = field(default_factory=frozenset)
    quoted_literals: tuple[str, ...] = ()
    applied_filter_years: tuple[int, ...] = ()

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize compact bounded evidence payload exposed additively on `/v2/ask/`."""
        return {
            "result_type": self.result_type,
            "entity_name": self.entity_name,
            "is_explain_result": self.is_explain_result,
            "items": self.items,
            "scalar_value": self.scalar_display if self.result_type in {"AggregateResult", "ScalarResult"} else None,
            "comparison": self.comparison,
            "formula": self.formula,
            "group_by_fields": self.group_by_fields,
            "total_count": self.total_count,
            "requested_count": self.requested_count,
            "actual_count": self.actual_count,
            "count_unit": self.count_unit,
            "metric_unit": self.metric_unit,
            "association_scope": self.association_scope,
            "match_quality": self.match_quality,
            "completeness": self.completeness,
            "flags": self.flags,
            "evidence_truncated": self.evidence_truncated,
            "omitted_row_count": self.omitted_row_count,
            "suggestions_excluded_count": self.suggestions_count,
            "applied_filter_years": list(self.applied_filter_years),
        }

    def to_llm_dict(self) -> dict[str, Any]:
        """Compact JSON-safe view passed strictly as untrusted data in the synthesis user message.

        Strips raw UUID fields from `items` so the LLM cites opaque tags ([P1], [F1], [D1], [A1])
        rather than echoing UUID fragments (e.g. '0651'). `to_api_dict()` remains untouched.
        """
        payload = self.to_api_dict()
        payload["items"] = [_strip_uuids_for_llm(it) for it in self.items]
        payload["valid_citations"] = [
            {"tag": c["tag"], "entity_name": c["entity_name"], "label": c["label"]}
            for c in self.citations
        ]
        payload["warnings"] = self.warnings[:10]
        return payload

    def serialized_size(self) -> int:
        return len(json.dumps(self.to_llm_dict(), ensure_ascii=False, separators=(",", ":")))


_LLM_STRIP_UUID_KEYS: frozenset[str] = frozenset({
    "id",
    "record_id",
    "department_id",
    "faculty_id",
    "publication_id",
    "source_faculty_id",
    "source_publication_id",
    "source_author_id",
    "source_department_id",
    "via_faculty_id",
    "shared_publication_ids",
    "approved_publication_ids",
})


def _strip_uuids_for_llm(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            bare = _strip_prefix(ks).lower()
            if bare in _LLM_STRIP_UUID_KEYS:
                continue
            if isinstance(v, str) and _is_valid_uuid(v):
                continue
            out[ks] = _strip_uuids_for_llm(v)
        return out
    if isinstance(obj, list):
        return [_strip_uuids_for_llm(x) for x in obj]
    return obj


def _enrich_grouped_faculty_rows(
    rows: list[dict[str, Any]],
    *,
    result_type: str | None,
    entity_name: str | None,
) -> list[dict[str, Any]]:
    """Attach canonical active public `full_name`/`designation` on faculty-ID Grouped/Ranked rows."""
    if result_type not in {"GroupedResult", "RankedResult"}:
        return rows
    missing_ids: list[str] = []
    for r in rows:
        has_name = bool(r.get("FacultyProfile.full_name") or r.get("full_name"))
        if has_name:
            continue
        fid = r.get("FacultyProfile.id") or (r.get("id") if entity_name == "FacultyProfile" else None)
        if isinstance(fid, str) and _is_valid_uuid(fid):
            missing_ids.append(fid.strip())
    if not missing_ids:
        return rows
    from publications.retrieval import get_active_public_faculty_queryset

    lookup = {
        str(fid): (fname, desig)
        for fid, fname, desig in get_active_public_faculty_queryset()
        .filter(id__in=list(dict.fromkeys(missing_ids)))
        .values_list("id", "full_name", "designation")
    }
    enriched: list[dict[str, Any]] = []
    for r in rows:
        fid = r.get("FacultyProfile.id") or (r.get("id") if entity_name == "FacultyProfile" else None)
        fid_s = fid.strip() if isinstance(fid, str) else ""
        if fid_s in lookup and not (r.get("FacultyProfile.full_name") or r.get("full_name")):
            fname, desig = lookup[fid_s]
            nr = dict(r)
            nr["FacultyProfile.full_name"] = fname
            if desig:
                nr["FacultyProfile.designation"] = desig
            enriched.append(nr)
        else:
            enriched.append(r)
    return enriched


def _is_explain_rows(rows: list[dict[str, Any]]) -> bool:
    return bool(rows) and all(isinstance(r, dict) and "explain_target" in r for r in rows)


def _normalize_row_item(
    row: dict[str, Any],
    *,
    entity_name: str | None,
    tag: str | None,
    rank_fallback: int | None = None,
) -> dict[str, Any]:
    """Keep redacted, typed public fields and explicit ambiguity/relationship flags."""
    item: dict[str, Any] = {}
    if tag:
        item["citation_tag"] = tag
    if entity_name:
        item["entity_name"] = entity_name

    # Check is_ambiguous_faculty_match BEFORE author_type="EXTERNAL_AUTHOR"!
    is_ambig_fac = bool(row.get("is_ambiguous_faculty_match"))
    is_ambig_ext = bool(row.get("is_ambiguous_external"))
    if is_ambig_fac:
        item["is_ambiguous_faculty_match"] = True
        item["identity_status"] = "ambiguous_possible_ddu_match"
        item["faculty_id"] = None
    elif is_ambig_ext:
        item["is_ambiguous_external"] = True
        item["identity_status"] = "ambiguous_external_author"
    elif row.get("match_kind") == "raw_name_match":
        item["identity_status"] = "raw_name_match_unverified"
    elif row.get("author_type") == "EXTERNAL_AUTHOR":
        item["identity_status"] = "external_author"

    if row.get("hop_distance") == 2:
        item["relationship_kind"] = "indirect_2hop_approved_only"
    elif row.get("hop_distance") == 1:
        item["relationship_kind"] = "direct_1hop"

    for k, v in row.items():
        ks = str(k)
        if _is_excluded_field(ks):
            continue
        if is_ambig_fac and _strip_prefix(ks) == "faculty_id":
            item[ks] = None
            continue
        if is_ambig_fac and _strip_prefix(ks) == "author_type" and v == "EXTERNAL_AUTHOR":
            # Never let EXTERNAL_AUTHOR mask an ambiguous DDU faculty match.
            item[ks] = "AMBIGUOUS_POSSIBLE_DDU"
            continue
        item[ks] = _sanitize_value(ks, v)

    if rank_fallback is not None and "rank" not in item:
        item["rank"] = rank_fallback
    return item


def _attach_related_faculty_names(items: list[dict[str, Any]]) -> None:
    """Attach deduplicated approved active public faculty names onto Publication items."""
    pub_ids: list[str] = []
    for it in items:
        if it.get("entity_name") != "Publication":
            continue
        pid = it.get("Publication.id") or it.get("id")
        if isinstance(pid, str) and _is_valid_uuid(pid):
            pub_ids.append(pid.strip())
    if not pub_ids:
        return
    from publications.models import ApprovalStatus, PublicationAuthor

    by_pub: dict[str, list[str]] = {}
    qs = (
        PublicationAuthor.objects.filter(
            publication_id__in=list(dict.fromkeys(pub_ids)),
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
            faculty__isnull=False,
            faculty__is_active=True,
            faculty__user__is_active=True,
            faculty__department__is_active=True,
        )
        .select_related("faculty")
        .order_by("publication_id", "author_position", "id")
    )
    for pid, fname in qs.values_list("publication_id", "faculty__full_name"):
        key = str(pid)
        names = by_pub.setdefault(key, [])
        if fname and fname not in names and len(names) < 10:
            names.append(sanitize_text_snippet(fname, max_chars=120))
    for it in items:
        if it.get("entity_name") != "Publication":
            continue
        pid = it.get("Publication.id") or it.get("id")
        pid_s = pid.strip() if isinstance(pid, str) else ""
        if pid_s in by_pub:
            it["approved_faculty_names"] = by_pub[pid_s]


def build_evidence_bundle(
    ask_body: dict[str, Any],
    *,
    include_related_faculty: bool = False,
) -> EvidenceBundle:
    """Build a bounded, redacted EvidenceBundle from a QA-4 `/ask/` response dict."""
    status = str(ask_body.get("status") or "failed")
    domain_state = ask_body.get("domain_state")
    result_type = ask_body.get("result_type")
    data = ask_body.get("data") if isinstance(ask_body.get("data"), dict) else None
    provenance = ask_body.get("provenance") if isinstance(ask_body.get("provenance"), dict) else {}
    raw_suggestions = ask_body.get("suggestions") if isinstance(ask_body.get("suggestions"), list) else []
    warnings = [sanitize_text_snippet(str(w), max_chars=220) for w in (ask_body.get("warnings") or []) if w]

    # Track suggestion IDs strictly so the verifier can reject any suggestion cited as fact.
    excluded_sug_ids: set[str] = set()
    for s in raw_suggestions:
        if isinstance(s, dict):
            sid = s.get("id") or s.get("record_id")
            if isinstance(sid, str) and sid.strip():
                excluded_sug_ids.add(sid.strip())

    # Guard: SuggestionSet is never factual evidence.
    if result_type == "SuggestionSet" or data is None:
        flags = _collect_all_flags(ask_body, data, provenance, [])
        return EvidenceBundle(
            status=status,
            domain_state=domain_state,
            result_type=result_type,
            entity_name=(data or {}).get("entity_name") if data else None,
            is_explain_result=False,
            has_factual_data=False,
            flags=flags,
            warnings=warnings,
            error_code=ask_body.get("error_code"),
            suggestions_count=len(raw_suggestions),
            excluded_suggestion_ids=frozenset(excluded_sug_ids),
            requested_count=provenance.get("requested_count"),
            actual_count=provenance.get("actual_count"),
            count_unit=provenance.get("count_unit"),
            metric_unit=provenance.get("metric_unit"),
            association_scope=provenance.get("association_scope"),
            match_quality=provenance.get("match_quality"),
        )

    entity_name = data.get("entity_name")
    raw_rows = _enrich_grouped_faculty_rows(
        [r for r in (data.get("rows") or []) if isinstance(r, dict)],
        result_type=result_type,
        entity_name=entity_name,
    )
    resolved_bindings = [b for b in (data.get("resolved_bindings") or []) if isinstance(b, dict)]
    is_explain = _is_explain_rows(raw_rows)

    has_null_num, scalar_display, norm_comparison = _compute_numeric_flags(result_type, data)
    flags = _collect_all_flags(ask_body, data, provenance, raw_rows)
    completeness = dict(data.get("completeness") or {}) if isinstance(data.get("completeness"), dict) else {}

    items: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    citation_map: dict[str, dict[str, Any]] = {}
    counters: dict[str, int] = {"P": 0, "F": 0, "D": 0, "A": 0}
    seen_record_tag: dict[tuple[str, str], str] = {}
    quoted_literals: list[str] = []

    def _mint_citation(ent: str | None, rec_id: str | None, label: str, row: dict[str, Any]) -> str | None:
        prefix = _prefix_for_entity(ent)
        if not prefix or not ent or not rec_id:
            return None
        if rec_id in excluded_sug_ids:
            # Defense-in-depth: never let a suggestion ID enter factual citations
            return None
        key = (ent, rec_id)
        if key in seen_record_tag:
            return seen_record_tag[key]
        counters[prefix] += 1
        tag = f"{prefix}{counters[prefix]}"
        cit_entry = {
            "tag": tag,
            "entity_name": ent,
            "record_id": rec_id,
            "label": label,
            "internal_path": _internal_path_for(ent, rec_id, row),
            "external_urls": _extract_external_urls(row),
        }
        seen_record_tag[key] = tag
        citations.append(cit_entry)
        citation_map[tag] = cit_entry
        if label and len(label) >= 3:
            quoted_literals.append(label)
        return tag

    if is_explain:
        for row in raw_rows:
            items.append(format_explain_row(row))
    elif resolved_bindings and not raw_rows:
        for b in resolved_bindings:
            ent = b.get("entity_name")
            rid = b.get("id")
            lbl = sanitize_text_snippet(str(b.get("label") or ent or "Record"), max_chars=160)
            tag = _mint_citation(ent, str(rid) if rid else None, lbl, b)
            entry = {
                "entity_name": ent,
                "label": lbl,
                "outcome": b.get("outcome"),
            }
            if tag:
                entry["citation_tag"] = tag
            items.append(entry)
    else:
        for idx, row in enumerate(raw_rows):
            # Do NOT mint entity citations for grouped aggregate rows without record IDs.
            row_ent = _detect_row_entity(row, entity_name) if result_type != "GroupedResult" else None
            rec_id = _extract_record_id(row, row_ent) if row_ent else None
            lbl = _extract_label(row, row_ent) if row_ent else ""
            tag = _mint_citation(row_ent, rec_id, lbl, row) if (row_ent and rec_id) else None
            norm_item = _normalize_row_item(
                row,
                entity_name=row_ent or entity_name,
                tag=tag,
                rank_fallback=(idx + 1 if result_type == "RankedResult" and "rank" not in row else None),
            )
            items.append(norm_item)
            for tkey in ("Publication.title", "title", "FacultyProfile.full_name", "full_name"):
                tv = norm_item.get(tkey)
                if isinstance(tv, str) and len(tv) >= 4:
                    quoted_literals.append(tv)

    if include_related_faculty and items:
        _attach_related_faculty_names(items)

    # Deduplicate quoted literals longest-first for safe verifier masking.
    unique_literals = tuple(sorted(set(quoted_literals), key=len, reverse=True))
    raw_filter_years = provenance.get("applied_filter_years")
    applied_filter_years = tuple(
        sorted({
            y for y in (raw_filter_years if isinstance(raw_filter_years, (list, tuple)) else ())
            if isinstance(y, int) and not isinstance(y, bool) and 1900 <= y <= 2100
        })
    )

    bundle = EvidenceBundle(
        status=status,
        domain_state=domain_state,
        result_type=result_type,
        entity_name=entity_name,
        is_explain_result=is_explain,
        has_factual_data=True,
        items=items,
        citations=citations,
        citation_map=citation_map,
        scalar_display=scalar_display,
        has_null_numeric_value=has_null_num,
        comparison=norm_comparison,
        formula=sanitize_text_snippet(str(data.get("formula")), max_chars=200) if data.get("formula") else None,
        group_by_fields=[str(g) for g in (data.get("group_by_fields") or [])][:5],
        total_count=data.get("total_count"),
        requested_count=provenance.get("requested_count"),
        actual_count=provenance.get("actual_count"),
        count_unit=provenance.get("count_unit"),
        metric_unit=provenance.get("metric_unit"),
        association_scope=provenance.get("association_scope"),
        match_quality=provenance.get("match_quality"),
        completeness=completeness,
        flags=flags,
        warnings=warnings,
        evidence_truncated=bool(provenance.get("truncated")),
        omitted_row_count=0,
        error_code=ask_body.get("error_code"),
        suggestions_count=len(raw_suggestions),
        excluded_suggestion_ids=frozenset(excluded_sug_ids),
        quoted_literals=unique_literals,
        applied_filter_years=applied_filter_years,
    )

    # Enforce MAX_EVIDENCE_CHARS = 10000 on the actual compact JSON string sent to Ollama.
    def _sync_citations_to_items() -> None:
        retained_tags = {it.get("citation_tag") for it in bundle.items if it.get("citation_tag")}
        bundle.citations = [c for c in bundle.citations if c["tag"] in retained_tags]
        bundle.citation_map = {c["tag"]: c for c in bundle.citations}

    while bundle.items and bundle.serialized_size() > MAX_EVIDENCE_CHARS:
        bundle.items.pop()
        bundle.omitted_row_count += 1
        bundle.evidence_truncated = True
        _sync_citations_to_items()

    # If a single item still exceeds MAX_EVIDENCE_CHARS, trim verbose strings inside items/warnings.
    if bundle.serialized_size() > MAX_EVIDENCE_CHARS:
        bundle.evidence_truncated = True
        for item in bundle.items:
            for k, v in list(item.items()):
                if isinstance(v, str) and len(v) > 80 and k != "citation_tag":
                    item[k] = v[:77].rstrip() + "..."
        bundle.warnings = [w[:100] for w in bundle.warnings[:5]]
        _sync_citations_to_items()

    return bundle


__all__ = [
    "EvidenceBundle",
    "build_evidence_bundle",
    "format_explain_row",
    "validate_external_url",
]
