"""Deterministic QA-5 answer verifier and evidence-grounded fallback builder.

No LLM call is ever executed here.

Verification policy (two-tier):
  - Tier 1 (`partially_verified`): isolated non-core issues (e.g., an extra invalid
    citation tag alongside valid tags, or an isolated peripheral unsupported claim
    that can be stripped cleanly while leaving a coherent verified answer).
  - Tier 2 (`fallback_deterministic`): any core contradiction (citation to a
    suggestion, entity-to-value mismatch, wrong count/percentage/direction/ranking,
    raw-vs-approved, ambiguous-as-confirmed, 2-hop-as-direct, missing-as-negative,
    lower-bound-as-exact, truncated-as-complete, null-aggregate-as-zero, unsupported
    metric claim) OR stripping leaves an empty/incoherent answer.
  - Non-prose outcomes (`not_applicable`): restricted, unsupported, empty,
    clarification_required, failed, service_unavailable, or null factual data.

Anti-false-positive safeguards:
  - Citation tags (`[P1]`, `[F1]`, `[D1]`, `[A1]`) and verbatim quoted evidence
    titles/names are masked BEFORE running numeric or keyword heuristics.
  - Checks claim-to-evidence entity association per segment (a number belonging
    only to `[F2]` cannot validate a claim citing only `[F1]`).
  - Local negation context preserves honest disclosures (e.g. "does not store
    h-index", "not an approved association", "at least 500").
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .evidence_builder import EvidenceBundle

_TAG_RE = re.compile(r"\[([PFDA]\d+)\]")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.,])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])\s*(%?)"
)
_NUMERIC_TOLERANCE = 0.01

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|unavailable|unstored|unverified|unlinked|"
    r"unconfirmed|without|does\s+not|do\s+not|doesn't|isn't|aren't|n/a|"
    r"at\s+least|incomplete|partial|truncated|sample|raw|possible|ambiguous|"
    r"missing|unknown|unrecorded|undefined|not\s+a\s+complete|not\s+necessarily)\b",
    re.IGNORECASE,
)

_UNSUPPORTED_METRIC_RE = re.compile(
    r"\b(?:h[-\s]?index|citation\s+counts?|citations?\s+count|impact\s+factors?)\b",
    re.IGNORECASE,
)
_APPROVED_CLAIM_RE = re.compile(
    r"\b(?:approved\s+(?:co[-\s]?author|association|ddu\s+faculty|link)|"
    r"verified\s+(?:co[-\s]?author|ddu\s+faculty|association)|"
    r"confirmed\s+(?:ddu\s+faculty|co[-\s]?author|association))\b",
    re.IGNORECASE,
)
_DIRECT_COAUTHOR_RE = re.compile(
    r"\b(?:direct\s+co[-\s]?author(?:ship)?|directly\s+co[-\s]?authored)\b",
    re.IGNORECASE,
)
_NO_EXPERTISE_RE = re.compile(
    r"\b(?:has\s+no\s+expertise|have\s+no\s+expertise|lacks?\s+expertise|"
    r"no\s+expertise\s+in|does\s+not\s+research)\b",
    re.IGNORECASE,
)
_EXACT_TOTAL_RE = re.compile(
    r"\b(?:exact\s+total|exactly\s+\d|precisely\s+\d)\b",
    re.IGNORECASE,
)
_COMPLETE_LIST_RE = re.compile(
    r"\b(?:complete\s+list|full\s+list|all\s+records\s+are\s+listed|"
    r"all\s+publications\s+are\s+listed|every\s+record\s+is\s+shown)\b",
    re.IGNORECASE,
)
_ZERO_AGG_RE = re.compile(
    r"\b(?:is\s+0|is\s+zero|equals?\s+0|equals?\s+zero|total\s+of\s+0|total\s+of\s+zero|are\s+0|was\s+0)\b",
    re.IGNORECASE,
)
_HIGHER_COMP_RE = re.compile(r"\b(?:more|higher|greater|increased|exceeds?)\b", re.IGNORECASE)
_LOWER_COMP_RE = re.compile(r"\b(?:fewer|lower|less|decreased)\b", re.IGNORECASE)
_TIED_COMP_RE = re.compile(r"\b(?:tied|equal|same\s+(?:count|value|number))\b", re.IGNORECASE)
_RANK_POS_RE = re.compile(r"\b(?:rank(?:ed)?\s*#?(\d+)|#(\d+)\s+rank|position\s+(\d+)|(\d+)(?:st|nd|rd|th)\s+place)\b", re.IGNORECASE)


@dataclass
class VerificationResult:
    """Structured output returned by QA-5 deterministic answer verification."""

    answer: str
    verification_status: str  # "verified" | "partially_verified" | "fallback_deterministic" | "not_applicable"
    issues: list[dict[str, Any]] = field(default_factory=list)


def _issue(code: str, severity: str, message: str, segment_index: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "code": code,
        "severity": severity,
        "message": message,
    }
    if segment_index is not None:
        out["segment_index"] = segment_index
    return out


def _is_negated_locally(masked_text: str, start: int, end: int) -> bool:
    """Check a tight local window before/after a match for honest negation/disclosure."""
    left = masked_text[max(0, start - 55):start]
    right = masked_text[end:min(len(masked_text), end + 35)]
    return bool(_NEGATION_RE.search(left) or re.search(r"\b(?:unavailable|not\s+available|not\s+stored|unverified|n/a|not\s+exact)\b", right, re.IGNORECASE))


def _collect_numbers_from_value(value: Any, out: set[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
        return
    if isinstance(value, str):
        # Extract date parts (e.g. "2026-02-01") safely as allowed metadata numbers.
        if re.match(r"^\d{4}-\d{2}-\d{2}$", value):
            for part in value.split("-"):
                out.add(float(int(part)))
        return
    if isinstance(value, list):
        for v in value:
            _collect_numbers_from_value(v, out)
        return
    if isinstance(value, dict):
        for v in value.values():
            _collect_numbers_from_value(v, out)


def _allowed_numbers_for_item(item: dict[str, Any]) -> set[float]:
    nums: set[float] = set()
    for k, v in item.items():
        if k in {"citation_tag", "entity_name", "id", "Publication.id", "FacultyProfile.id", "Department.id", "PublicationAuthor.id", "shared_publication_ids", "approved_publication_ids"}:
            continue
        _collect_numbers_from_value(v, nums)
    return nums


def _bundle_global_numbers(bundle: EvidenceBundle) -> set[float]:
    nums: set[float] = set()
    for val in (
        bundle.total_count,
        bundle.requested_count,
        bundle.actual_count,
        len(bundle.items),
        bundle.omitted_row_count if bundle.evidence_truncated else None,
        bundle.scalar_display if isinstance(bundle.scalar_display, (int, float)) else None,
    ):
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            nums.add(float(val))
    if isinstance(bundle.comparison, dict):
        for k in ("left", "right", "value", "raw_value"):
            _collect_numbers_from_value(bundle.comparison.get(k), nums)
    _collect_numbers_from_value(bundle.completeness, nums)
    if bundle.result_type == "GroupedResult":
        for item in bundle.items:
            nums.update(_allowed_numbers_for_item(item))
    return nums


def _number_matches_allowed(num: float, is_pct: bool, allowed: set[float]) -> bool:
    for ref in allowed:
        tol = _NUMERIC_TOLERANCE if (is_pct or abs(ref - round(ref)) > 0 or abs(num - round(num)) > 0) else 0.0
        if abs(num - ref) <= tol:
            return True
    return False


def _items_for_tags(bundle: EvidenceBundle, tags: list[str]) -> list[dict[str, Any]]:
    wanted = set(tags)
    return [it for it in bundle.items if it.get("citation_tag") in wanted]


def _build_item_line(item: dict[str, Any], result_type: str | None) -> str:
    tag = f" [{item['citation_tag']}]" if item.get("citation_tag") else ""
    if "explain_target" in item:
        return str(item.get("summary") or f"Explanation ({item['explain_target']}).")

    ent = item.get("entity_name")
    if item.get("is_ambiguous_faculty_match"):
        name = item.get("PublicationAuthor.author_name") or item.get("author_name") or "Listed author"
        return f"{name}{tag} — ambiguous possible DDU match (unconfirmed; faculty identity redacted)."
    if item.get("is_ambiguous_external"):
        name = item.get("PublicationAuthor.author_name") or item.get("author_name") or "Listed author"
        return f"{name}{tag} — ambiguous external author slot (not merged)."
    if result_type == "RelationshipSet" or "hop_distance" in item:
        name = item.get("FacultyProfile.full_name") or item.get("full_name") or item.get("PublicationAuthor.author_name") or item.get("author_name") or "Record"
        hop = item.get("hop_distance")
        raw_c = item.get("raw_count")
        app_c = item.get("approved_count")
        parts: list[str] = []
        if hop == 2:
            parts.append("2-hop approved connection")
            if item.get("via_faculty_id"):
                parts.append("via intermediate faculty")
            if app_c is not None:
                parts.append(f"approved_count={app_c}")
        else:
            if hop == 1:
                parts.append("1-hop")
            if raw_c is not None:
                parts.append(f"raw_count={raw_c}")
            if app_c is not None:
                parts.append(f"approved_count={app_c}")
            if item.get("match_kind") == "raw_name_match":
                parts.append("raw name match (not approved)")
            elif item.get("match_kind") == "approved_linked":
                parts.append("approved link")
        detail = "; ".join(parts)
        return f"{name}{tag}" + (f" ({detail})" if detail else "")
    if ent == "Publication":
        title = item.get("Publication.title") or item.get("title") or "Untitled publication"
        yr = item.get("Publication.publication_year") or item.get("publication_year")
        rank_txt = f"Rank {item['rank']}: " if result_type == "RankedResult" and item.get("rank") is not None else ""
        yr_txt = f" ({yr})" if yr is not None else ""
        return f"{rank_txt}{title}{yr_txt}{tag}"
    if ent == "FacultyProfile":
        name = item.get("FacultyProfile.full_name") or item.get("full_name") or item.get("label") or "Faculty member"
        desig = item.get("FacultyProfile.designation") or item.get("designation")
        rank_txt = f"Rank {item['rank']}: " if result_type == "RankedResult" and item.get("rank") is not None else ""
        desig_txt = f" — {desig}" if desig else ""
        return f"{rank_txt}{name}{desig_txt}{tag}"
    if ent == "Department":
        code = item.get("Department.code") or item.get("code")
        name = item.get("Department.name") or item.get("name") or item.get("label") or "Department"
        return (f"{code} — {name}" if code else str(name)) + tag
    if ent == "PublicationAuthor":
        name = item.get("PublicationAuthor.author_name") or item.get("author_name") or "Author"
        pos = item.get("PublicationAuthor.author_position") or item.get("author_position")
        pos_txt = f" (position {pos})" if pos is not None else ""
        return f"{name}{pos_txt}{tag}"
    if result_type == "GroupedResult":
        kv = [f"{k}={v if v is not None else 'N/A'}" for k, v in item.items() if k not in {"entity_name", "citation_tag"}]
        return ", ".join(kv[:6])
    # Generic safe fallback for resolved_bindings or unknown shapes
    lbl = item.get("label") or item.get("title") or item.get("full_name") or "Record"
    return f"{lbl}{tag}"


def build_deterministic_answer(ask_body: dict[str, Any], bundle: EvidenceBundle) -> str:
    """Build a strictly grounded, deterministic answer covering every QA-4 status & result type."""
    status = str(ask_body.get("status") or "failed")
    domain_state = ask_body.get("domain_state")
    warnings = [str(w) for w in (ask_body.get("warnings") or []) if w]
    interpreted = str(ask_body.get("interpreted_as") or "").strip()

    if status == "restricted":
        if domain_state == "IN_DOMAIN_RESTRICTED_SENSITIVE":
            return "This request asks for sensitive or private account information and cannot be answered through public ResearchLens Q&A."
        return "This request targets non-public or internal ResearchLens data that is not accessible under public scope."

    if status == "unsupported":
        if domain_state == "IN_DOMAIN_UNAVAILABLE_DATA":
            return "The requested metric or content (such as citation counts, h-index, impact factor, or full-paper PDF text) is not stored in ResearchLens."
        return "This question is outside the scope of the ResearchLens public faculty and publication repository."

    if status == "clarification_required":
        clar = ask_body.get("clarification") if isinstance(ask_body.get("clarification"), dict) else {}
        return str(clar.get("message") or "Multiple or uncertain matches were found; please clarify which record you mean.")

    if status == "service_unavailable":
        return "The local query planner service is currently unavailable. Please retry or try legacy v1."

    if status == "failed":
        if ask_body.get("error_code") == "planning_failed":
            return "I could not construct a valid query plan for this question. You can rephrase or try legacy v1."
        return warnings[0] if warnings else "The request could not be completed safely."

    if status == "empty":
        if ask_body.get("error_code") == "not_found":
            return "No publicly visible record matched the requested identifier or name."
        base = "No publicly visible records matched the factual query."
        if bundle.suggestions_count > 0:
            base += f" {bundle.suggestions_count} optional semantic suggestion(s) are shown separately below (not factual matches)."
        return base

    if not bundle.has_factual_data:
        if status == "partial_data":
            clar = ask_body.get("clarification") if isinstance(ask_body.get("clarification"), dict) else {}
            if clar.get("message"):
                return str(clar["message"])
            if ask_body.get("error_code") == "not_found":
                return "The bounded search scan reached its budget before completing; absence from this partial scan is not definitive."
            return "Only partial results are available for this request."
        if bundle.result_type == "SuggestionSet" and bundle.suggestions_count > 0:
            return f"Showing {bundle.suggestions_count} optional semantic suggestion(s) separately below (not factual matches)."
        return interpreted or "No structured factual evidence was returned."

    # Factual answer synthesis across every QA-3 typed result shape
    parts: list[str] = []
    rt = bundle.result_type
    flags = bundle.flags
    is_lb = bool(flags.get("total_count_is_lower_bound"))

    if rt == "ComparisonResult" and isinstance(bundle.comparison, dict):
        comp = bundle.comparison
        mode = comp.get("mode")
        left_s = "N/A" if comp.get("left") is None else str(comp.get("left"))
        right_s = "N/A" if comp.get("right") is None else str(comp.get("right"))
        val_s = "N/A" if comp.get("value") is None else str(comp.get("value"))
        if mode == "side_by_side":
            parts.append(f"Side-by-side comparison: left = {left_s}, right = {right_s}.")
        else:
            parts.append(f"Comparison ({mode}): left = {left_s}, right = {right_s}, result = {val_s}.")
    elif rt in {"AggregateResult", "ScalarResult"}:
        unit = bundle.count_unit or bundle.metric_unit or "value"
        scope_txt = f" ({bundle.association_scope})" if bundle.association_scope else ""
        val_s = "N/A" if bundle.has_null_numeric_value else str(bundle.scalar_display)
        if bundle.has_null_numeric_value:
            parts.append(f"Result [{unit}{scope_txt}]: N/A (could not be computed from available data; not zero).")
        elif is_lb:
            parts.append(f"Result [{unit}{scope_txt}]: at least {val_s} (lower bound from an incomplete scan).")
        else:
            parts.append(f"Result [{unit}{scope_txt}]: {val_s}.")
    elif bundle.is_explain_result:
        parts.append(" ".join(str(it.get("summary") or "") for it in bundle.items[:5]).strip() or "Explanation metadata returned.")
    else:
        shown = len(bundle.items)
        total = bundle.total_count
        if total is not None:
            total_txt = f"at least {total}" if is_lb else str(total)
            header = f"Found {total_txt} matching record(s)"
            if shown < total:
                header += f" (showing {shown})"
            header += ":"
        else:
            header = f"Retrieved {shown} factual record(s):"
        lines = [_build_item_line(it, rt) for it in bundle.items[:6]]
        if lines:
            parts.append(header + " " + "; ".join(lines) + ".")
        else:
            parts.append(header)

    # Disclose key completeness / truncation / ambiguity semantics explicitly.
    disclosures: list[str] = []
    if flags.get("scan_incomplete"):
        disclosures.append("Scan was incomplete; totals are lower bounds, not exact counts.")
    if flags.get("shared_pub_ids_capped"):
        disclosures.append("Shared publication lists are a capped sample, not a complete list.")
    if flags.get("hop2_skipped_incomplete_hop1_exclusion"):
        disclosures.append("Second-hop expansion was skipped because hop-1 exclusion was incomplete.")
    if flags.get("intermediate_partner_budget_exceeded"):
        disclosures.append("Intermediate co-author partner budget was exceeded.")
    if flags.get("is_ambiguous_faculty_match"):
        disclosures.append("Ambiguous author matches are not confirmed DDU faculty links.")
    if flags.get("missing_research_interests"):
        disclosures.append(
            f"{flags['missing_research_interests']} faculty profile(s) lack recorded research interests (does not mean lack of expertise)."
        )
    if flags.get("publication_date_completeness"):
        pd = flags["publication_date_completeness"]
        if isinstance(pd, dict) and pd.get("total"):
            disclosures.append(
                f"Exact publication dates are recorded for {pd.get('available', 0)}/{pd.get('total')} matching publications in ResearchLens."
            )
    if flags.get("partial_lexical"):
        disclosures.append("Used relaxed lexical matching fallback.")
    if bundle.evidence_truncated:
        disclosures.append(
            f"Evidence is truncated ({bundle.omitted_row_count} row(s) omitted) and is not a complete list."
        )
    if rt == "RankedResult" and bundle.requested_count is not None and (bundle.actual_count or 0) < bundle.requested_count:
        disclosures.append(
            f"Only {bundle.actual_count or 0} matching record(s) were available for the requested top {bundle.requested_count}."
        )
    if disclosures:
        parts.append(" ".join(disclosures))
    return " ".join(parts).strip()


def _check_comparison_direction(masked: str, comparison: dict[str, Any]) -> str | None:
    left = comparison.get("left")
    right = comparison.get("right")
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return None
    if _HIGHER_COMP_RE.search(masked) and not _NEGATION_RE.search(masked):
        if left < right:
            return "Segment claims higher/more/increased when left value is less than right value."
    if _LOWER_COMP_RE.search(masked) and not _NEGATION_RE.search(masked):
        if left > right:
            return "Segment claims lower/fewer/decreased when left value is greater than right value."
    if _TIED_COMP_RE.search(masked) and not _NEGATION_RE.search(masked):
        if left != right:
            return "Segment claims values are tied/equal when left and right differ."
    return None


def _check_ranking_positions(masked: str, cited_items: list[dict[str, Any]]) -> str | None:
    if len(cited_items) != 1:
        return None
    expected_rank = cited_items[0].get("rank")
    if not isinstance(expected_rank, int):
        return None
    for m in _RANK_POS_RE.finditer(masked):
        claimed_raw = next((g for g in m.groups() if g is not None), None)
        if claimed_raw is not None and int(claimed_raw) != expected_rank:
            return f"Segment claims rank {claimed_raw} for an item whose evidence rank is {expected_rank}."
    return None


def verify_generated_answer(
    *,
    raw_output: dict[str, Any] | None,
    bundle: EvidenceBundle,
    ask_body: dict[str, Any],
) -> VerificationResult:
    """Deterministically verify structured LLM answer segments against typed factual evidence."""
    if not bundle.has_factual_data:
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle),
            verification_status="not_applicable",
            issues=[],
        )

    if not isinstance(raw_output, dict):
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle),
            verification_status="fallback_deterministic",
            issues=[_issue("malformed_answer", "core", "Generated answer payload was missing or invalid.")],
        )

    raw_segments = raw_output.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle),
            verification_status="fallback_deterministic",
            issues=[_issue("empty_segments", "core", "Generated answer contained no structured segments.")],
        )

    issues: list[dict[str, Any]] = []
    has_core_failure = False
    verified_texts: list[str] = []
    valid_tags = set(bundle.citation_map.keys())
    global_nums = _bundle_global_numbers(bundle)

    for idx, seg in enumerate(raw_segments[:12]):
        if not isinstance(seg, dict):
            issues.append(_issue("invalid_segment", "peripheral", "Skipped non-object answer segment.", idx))
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue

        # Mask verbatim quoted evidence titles BEFORE extracting inline citation tags
        # so a literal "[P99]" inside a real paper title is never treated as a citation.
        quote_masked = re.sub(r'"[^"\n]{2,300}"', " [TITLE] ", text)
        quote_masked = re.sub(r"\u201c[^\u201d\n]{2,300}\u201d", " [TITLE] ", quote_masked)
        for lit in bundle.quoted_literals:
            if lit and len(lit) >= 4:
                quote_masked = re.sub(re.escape(lit), " [LITERAL] ", quote_masked, flags=re.IGNORECASE)

        inline_tags = _TAG_RE.findall(quote_masked)
        list_tags = [str(t).strip().strip("[]") for t in (seg.get("citations") or []) if isinstance(t, str)]
        all_tags = list(dict.fromkeys(inline_tags + list_tags))

        # 1. Citation validation (never allow unknown tags or suggestions as fact).
        valid_seg_tags: list[str] = []
        invalid_seg_tags: list[str] = []
        for t in all_tags:
            if t in valid_tags:
                valid_seg_tags.append(t)
            else:
                invalid_seg_tags.append(t)

        if invalid_seg_tags:
            if not valid_seg_tags and bundle.citations:
                issues.append(_issue(
                    "unknown_citation",
                    "core",
                    f"Segment cited unknown or non-factual tag(s): {', '.join(invalid_seg_tags)}.",
                    idx,
                ))
                has_core_failure = True
                continue
            # Extra invalid tag alongside valid tags (or no factual citations expected) -> strip tag cleanly.
            issues.append(_issue(
                "invalid_citation_stripped",
                "peripheral",
                f"Removed unverified citation tag(s): {', '.join(invalid_seg_tags)}.",
                idx,
            ))
            for bad in invalid_seg_tags:
                text = text.replace(f"[{bad}]", "").strip()

        # Check explicit mention of suggestion-only labels as cited facts
        if bundle.suggestions_count > 0 and re.search(r"\[\s*S\d+\s*\]", text):
            issues.append(_issue("suggestion_cited_as_fact", "core", "Attempted to cite a semantic suggestion as factual evidence.", idx))
            has_core_failure = True
            continue

        cited_items = _items_for_tags(bundle, valid_seg_tags) if valid_seg_tags else []

        # 2. Entity-association check: segment naming another distinct faculty/pub not in its citations.
        if len(valid_seg_tags) == 1 and len(bundle.citations) > 1:
            cited_label = bundle.citation_map[valid_seg_tags[0]]["label"].lower()
            text_lower = text.lower()
            for other_tag, other_cit in bundle.citation_map.items():
                if other_tag == valid_seg_tags[0]:
                    continue
                other_lbl = other_cit["label"].lower()
                if len(other_lbl) >= 6 and other_lbl != cited_label and other_lbl in text_lower:
                    issues.append(_issue(
                        "entity_citation_mismatch",
                        "core",
                        f"Segment referenced '{other_cit['label']}' while citing only [{valid_seg_tags[0]}].",
                        idx,
                    ))
                    has_core_failure = True
                    break
            if has_core_failure:
                continue

        # Mask tags and verbatim quoted titles BEFORE numeric and keyword heuristics.
        masked = _TAG_RE.sub(" ", quote_masked)

        # 3. Claim-to-evidence numeric verification (scoped strictly to cited items when citations exist!).
        if cited_items:
            seg_allowed = set(global_nums)
            for ci in cited_items:
                seg_allowed.update(_allowed_numbers_for_item(ci))
        elif bundle.result_type in {"AggregateResult", "ScalarResult", "ComparisonResult", "GroupedResult"} or bundle.is_explain_result:
            seg_allowed = set(global_nums)
        else:
            seg_allowed = set(global_nums)
            for ci in bundle.items:
                seg_allowed.update(_allowed_numbers_for_item(ci))

        # Check numeric claims in masked segment
        for nm in _NUMBER_RE.finditer(masked):
            raw_num = nm.group(1).replace(",", "")
            is_pct = nm.group(2) == "%"
            try:
                val = float(raw_num)
            except ValueError:
                continue
            if not _number_matches_allowed(val, is_pct, seg_allowed):
                issues.append(_issue(
                    "unsupported_number",
                    "core",
                    f"Numeric value '{nm.group(0).strip()}' is not supported by the cited evidence record(s).",
                    idx,
                ))
                has_core_failure = True
                break
        if has_core_failure:
            continue

        # 4. Negation-aware semantic checks
        for m in _UNSUPPORTED_METRIC_RE.finditer(masked):
            if not _is_negated_locally(masked, m.start(), m.end()):
                # Positive numeric claim about unstored metric -> core failure.
                if re.search(r"\d", masked[max(0, m.start() - 20):min(len(masked), m.end() + 25)]):
                    issues.append(_issue(
                        "unsupported_metric_claim",
                        "core",
                        "Claimed a value for an unsupported metric (such as h-index, citation count, or impact factor).",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Raw vs approved & ambiguous faculty semantics
        scope_items = cited_items or bundle.items
        has_unverified_assoc = any(
            it.get("is_ambiguous_faculty_match")
            or it.get("match_kind") == "raw_name_match"
            or (it.get("approved_count") == 0 and (it.get("raw_count") or 0) > 0)
            for it in scope_items
        )
        if has_unverified_assoc:
            for m in _APPROVED_CLAIM_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "approval_semantics_contradiction",
                        "core",
                        "Described a raw or ambiguous match as an approved/confirmed DDU faculty association.",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Direct vs 2-hop co-authorship
        if any(it.get("hop_distance") == 2 for it in scope_items):
            for m in _DIRECT_COAUTHOR_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "hop_distance_contradiction",
                        "core",
                        "Described a 2-hop relationship as a direct co-authorship.",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Missing research interests != lack of expertise
        if bundle.flags.get("missing_research_interests") or any(
            it.get("entity_name") == "FacultyProfile" and not it.get("FacultyProfile.research_interests") and not it.get("research_interests")
            for it in scope_items
        ):
            for m in _NO_EXPERTISE_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "missing_data_negative_claim",
                        "core",
                        "Interpreted missing research interests as absence of expertise.",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Lower-bound total != exact total
        if bundle.flags.get("total_count_is_lower_bound"):
            for m in _EXACT_TOTAL_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "lower_bound_claimed_exact",
                        "core",
                        "Described a lower-bound total as an exact count.",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Truncated / capped / incomplete list != complete list
        if (
            bundle.evidence_truncated
            or bundle.flags.get("shared_pub_ids_capped")
            or bundle.flags.get("scan_incomplete")
        ):
            for m in _COMPLETE_LIST_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "truncated_claimed_complete",
                        "core",
                        "Described a truncated, capped, or incomplete result as a complete list.",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Null numeric aggregate != zero
        if bundle.has_null_numeric_value:
            for m in _ZERO_AGG_RE.finditer(masked):
                if not _is_negated_locally(masked, m.start(), m.end()):
                    issues.append(_issue(
                        "null_aggregate_claimed_zero",
                        "core",
                        "Stated zero for an undefined/null numeric aggregate (must be N/A).",
                        idx,
                    ))
                    has_core_failure = True
                    break
        if has_core_failure:
            continue

        # Comparison direction
        if bundle.result_type == "ComparisonResult" and isinstance(bundle.comparison, dict):
            comp_err = _check_comparison_direction(masked, bundle.comparison)
            if comp_err:
                issues.append(_issue("comparison_direction_contradiction", "core", comp_err, idx))
                has_core_failure = True
                break

        # Ranking position consistency
        if bundle.result_type == "RankedResult" and cited_items:
            rank_err = _check_ranking_positions(masked, cited_items)
            if rank_err:
                issues.append(_issue("ranking_contradiction", "core", rank_err, idx))
                has_core_failure = True
                break

        # Ensure inline citation tags exist for valid list tags only when missing
        for t in valid_seg_tags:
            if f"[{t}]" not in text:
                text = f"{text} [{t}]"
        verified_texts.append(re.sub(r"\s{2,}", " ", text).strip())

    # Optional limitations note (checked for invalid tags / unsupported metrics)
    lim_note = raw_output.get("limitations_note")
    if not has_core_failure and isinstance(lim_note, str) and lim_note.strip():
        lim_clean = lim_note.strip()
        lim_tags = _TAG_RE.findall(lim_clean)
        bad_lim = [t for t in lim_tags if t not in valid_tags]
        if bad_lim:
            issues.append(_issue("invalid_citation_stripped", "peripheral", "Removed invalid tag(s) from limitations note."))
            for b in bad_lim:
                lim_clean = lim_clean.replace(f"[{b}]", "").strip()
        if lim_clean:
            verified_texts.append(lim_clean)

    joined = " ".join(verified_texts).strip()
    if has_core_failure or len(joined.split()) < 3:
        if not has_core_failure and len(joined.split()) < 3:
            issues.append(_issue("incoherent_after_strip", "core", "Answer was empty or incoherent after removing invalid content."))
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle),
            verification_status="fallback_deterministic",
            issues=issues,
        )

    if issues:
        return VerificationResult(
            answer=joined,
            verification_status="partially_verified",
            issues=issues,
        )
    return VerificationResult(
        answer=joined,
        verification_status="verified",
        issues=[],
    )


__all__ = [
    "VerificationResult",
    "build_deterministic_answer",
    "verify_generated_answer",
]
