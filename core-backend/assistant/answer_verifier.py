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
    r"unrecorded|undefined|not\s+a\s+complete|not\s+necessarily)\b",
    re.IGNORECASE,
)

_UNSUPPORTED_METRIC_RE = re.compile(
    r"\b(?:h[-\s]?index|citation\s+counts?|citations?\s+count|impact\s+factors?)\b",
    re.IGNORECASE,
)
_APPROVED_CLAIM_RE = re.compile(
    r"\b(?:"
    r"(?:approved|verified|confirmed)\s+(?:co[-\s]?author|author|association|relationship|ddu\s+faculty|link)"
    r"|(?:associations?|relationships?|links?|publications?|faculty(?:\s+members?)?|authors?|co[-\s]?authors?|status)\s+(?:is|are|was|were)\s+(?:approved|verified|confirmed)"
    r")\b",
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
    r"\b(?:exact\s+total|exact\s+count|exactly\s+\d+|precisely\s+\d+)\b",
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
_VAGUE_SCALAR_SUB_RE = re.compile(
    r"\b(?:at\s+least\s+one|one\s+or\s+more|some|several|many|multiple|a\s+few|various)\s+"
    r"(?:publications?|papers?|records?|results?|faculty(?:\s+members?)?|items?|matches?|authors?)\b",
    re.IGNORECASE,
)
_NEGATED_MEMBERSHIP_RE = re.compile(
    r"\b(?:"
    r"(?:did|does|do|has|have|had)\s+not\s+(?:publish|author|co[-\s]?author|write|appear|match|belong|meet|qualify)"
    r"|(?:didn't|doesn't|don't|hasn't|haven't|hadn't)\s+(?:publish|author|co[-\s]?author|write|appear|match|belong|meet|qualify)"
    r"|never\s+(?:published|authored|co[-\s]?authored|wrote|appeared|matched|belonged)"
    r"|(?:is|are|was|were)\s+not\s+(?:a\s+member|in\s+the\s+matching|among\s+the\s+matching|part\s+of\s+the\s+matching|matching|included\s+in)"
    r"|no\s+(?:publications?|papers?)\s+(?:in|from|for|by|matching)"
    r")\b",
    re.IGNORECASE,
)
_DISCLOSURE_UNCERTAINTY_RE = re.compile(
    r"\b(?:"
    r"(?:does|do|did|can|could)\s+not\s+(?:confirm|guarantee|prove|mean|imply|indicate|specify|establish|verify|include|list|contain|provide|show|reflect|cover)"
    r"|(?:doesn't|don't|cannot|can't)\s+(?:confirm|guarantee|prove|mean|imply|indicate|specify|establish|verify|include|list|contain|provide|show|reflect|cover)"
    r"|(?:research\s+interests?|abstract|doi|date|metadata|profile|url|link|history|expertise|field|venue|publisher)\b"
    r"|(?:not|never|un)\s*(?:an?\s+)?(?:approved|verified|confirmed|complete|exact|direct)"
    r")\b",
    re.IGNORECASE,
)
_RANK_POS_RE = re.compile(r"\b(?:rank(?:ed)?\s*#?(\d+)|#(\d+)\s+rank|position\s+(\d+)|(\d+)(?:st|nd|rd|th)\s+place)\b", re.IGNORECASE)
_YES_CUE_RE = re.compile(r"\b(?:yes|there\s+(?:is|are)|found\s+\d+|has\s+(?:published|authored))\b", re.IGNORECASE)
_NO_CUE_RE = re.compile(r"\b(?:no\b|none\b|zero\b|not\s+found|no\s+matching|has\s+not\s+published|did\s+not\s+publish)", re.IGNORECASE)
_INCONCLUSIVE_CUE_RE = re.compile(
    r"\b(?:inconclusive|cannot\s+confirm|can't\s+confirm|unable\s+to\s+determine|partial|incomplete|uncertain|n/a)\b",
    re.IGNORECASE,
)
_OPENS_NO_RE = re.compile(r"^\s*no(?:\s*[,—–:-]|\s+public|\s+matching|\b)", re.IGNORECASE)
_OPENS_YES_RE = re.compile(r"^\s*yes(?:\s*[,—–:-]|\b)", re.IGNORECASE)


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


# Protect honorific dots so sentence splitting never breaks on "Dr. Patel" or decimals/versions.
_HONORIFIC_DOT_RE = re.compile(r"\b(Dr|Prof|Mr|Mrs|Ms|Shri|Smt|Er)\.", re.IGNORECASE)
_PERIOD_BOUNDARY = r"\.(?=\s|$|[\"'\u201d\u2019\)\]}])"
_SENTENCE_SPLIT_RE = re.compile(rf"[;?!]|{_PERIOD_BOUNDARY}")
# Conservative claim-local splitter for negation scoping only: splits contrastive/concessive
# markers, independent-clause `and`, and comma-spliced independent clauses (using a lookahead
# so the subject/verb stays in the right clause), while preserving plain commas, decimals,
# honorifics, ISO dates, "or", "which", and shared-subject coordinated predicates like
# "is not approved and is still pending".
_INDEPENDENT_SUBJECT_VERB_RE = (
    r"(?:"
    r"(?:it|this|that|these|those|they|there|he|she|we)"
    r"|(?:the|its|their|his|her|this|that|these|those)\s+[\w-]+(?:\s+[\w-]+){0,2}"
    r")\s+(?:is|are|was|were|has|have|contains?|shows?|lists?|equals?)\b"
)
_CLAUSE_SPLIT_RE = re.compile(
    r",\s*(?:but|yet|however|although|though|even\s+though|whereas|while|nevertheless|nonetheless|and)\b"
    r"|\b(?:but|however|although|even\s+though|whereas|nevertheless|nonetheless)\b"
    rf"|\band\s+(?={_INDEPENDENT_SUBJECT_VERB_RE})"
    rf"|,\s+(?={_INDEPENDENT_SUBJECT_VERB_RE})"
    r"|\s*(?:\u2014|--)\s*",
    re.IGNORECASE,
)


def _split_sentences(masked_text: str, protected_literals: tuple[str, ...] = ()) -> list[str]:
    """Split masked text into sentences so negation cannot bleed across sentence boundaries.

    Protects honorific periods and internal periods inside canonical evidence literals
    (e.g. faculty middle initials like 'Jatayu H. Baxi' or 'Dr. Apurva A. Mehta') without
    weakening boundaries after trailing periods or outside known literals.
    """
    protected = masked_text
    for lit in protected_literals:
        if len(lit) >= 4 and "." in lit[:-1]:
            inner_protected = lit[:-1].replace(".", "<DOT>") + lit[-1]
            protected = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(lit)}(?![A-Za-z0-9_])",
                inner_protected,
                protected,
                flags=re.IGNORECASE,
            )
    protected = _HONORIFIC_DOT_RE.sub(r"\1<DOT>", protected)
    parts = [p.replace("<DOT>", ".").strip() for p in _SENTENCE_SPLIT_RE.split(protected)]
    return [p for p in parts if p]


def _split_clauses(sentence_text: str) -> list[str]:
    """Split a sentence on explicit contrastive/concessive clause markers for claim-local negation."""
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(sentence_text)]
    return [p for p in parts if p] or [sentence_text]


def _is_negated_locally(sentence_text: str, start: int, end: int) -> bool:
    """Check negation strictly within the SAME sentence containing `[start, end)`."""
    left = sentence_text[max(0, start - 55):start]
    right = sentence_text[end:min(len(sentence_text), end + 35)]
    return bool(
        _NEGATION_RE.search(left)
        or re.search(
            r"\b(?:unavailable|not\s+available|not\s+stored|unverified|n/a|not\s+exact)\b",
            right,
            re.IGNORECASE,
        )
    )


_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_COMPLETENESS_FRACTION_RE = re.compile(r"(?<![A-Za-z0-9_.,])(\d+)\s*/\s*(\d+)(?![A-Za-z0-9_.,])")
_NUMERIC_CUE_LEFT_STOP_RE = re.compile(r"[,;()\[\]]|\b(?:and|but|yet|while|whereas|although|though|vs\.?)\b", re.IGNORECASE)
_NUMERIC_CUE_RIGHT_STOP_RE = re.compile(
    r"[,;()\[\]]|\b(?:and|but|yet|while|whereas|although|though|vs\.?|with|from|in|on|during|since|via|of|for)\b",
    re.IGNORECASE,
)
_RAW_RIGHT_RE = re.compile(r"^\s*raw\b", re.IGNORECASE)
_RAW_LEFT_RE = re.compile(r"\braw(?:[_\s]+count)?\s*(?:=|:|is|of|has)?\s*$", re.IGNORECASE)
_APPROVED_RIGHT_RE = re.compile(
    r"^\s*(?:(?:is|are|was|were)\s+)?(?:approved|confirmed|verified)\b",
    re.IGNORECASE,
)
_APPROVED_LEFT_RE = re.compile(r"\b(?:approved|confirmed|verified)(?:[_\s]+count)?\s*(?:=|:|is|of|has)?\s*$", re.IGNORECASE)
_HOP_RIGHT_RE = re.compile(r"^\s*[-\s]?hop\b", re.IGNORECASE)
_HOP_LEFT_RE = re.compile(r"\b(?:hop(?:[_\s]+distance)?|distance|indirect)\s*(?:=|:|is|of)?\s*$", re.IGNORECASE)
_AUTHOR_POS_LEFT_RE = re.compile(r"\bauthor\s+position\s*(?:=|:|is|at|#)?\s*$", re.IGNORECASE)
_AUTHOR_POS_RIGHT_RE = re.compile(r"^\s*(?:st|nd|rd|th)\s+author\b", re.IGNORECASE)
_RANK_LEFT_RE = re.compile(r"(?:\brank(?:ed)?\s*(?:=|:|is|at|#)?\s*|#\s*)$", re.IGNORECASE)
_POSITION_LEFT_RE = re.compile(r"\bposition\s*(?:=|:|is|at|#)?\s*$", re.IGNORECASE)
_RANK_RIGHT_RE = re.compile(r"^\s*(?:(?:st|nd|rd|th)\s+place|rank)\b", re.IGNORECASE)
_TOP_LEFT_RE = re.compile(r"\b(?:requested\s+)?top\s*$", re.IGNORECASE)
_OMITTED_RIGHT_RE = re.compile(r"^\s*(?:row(?:\(s\)|s)?\s+)?omitted\b", re.IGNORECASE)
_OMITTED_LEFT_RE = re.compile(r"\bomitted\s*(?:=|:|is)?\s*$", re.IGNORECASE)
_COMPLETENESS_RIGHT_RE = re.compile(
    r"^\s*(?:faculty|profiles?|records?|publications?|papers?)\s+(?:lack|lacks|missing|without|have\s+no)\b",
    re.IGNORECASE,
)
_COMPLETENESS_LEFT_RE = re.compile(r"\b(?:missing|recorded|available)(?:\s+for)?\s*(?:=|:|is)?\s*$", re.IGNORECASE)
_YEAR_LEFT_RE = re.compile(
    r"\b(?:in|from|during|between|since|after|before|until|years?|published(?:\s+in|\s+on)?|for)\s*(?:both\s+)?(?:=|:|is)?\s*$",
    re.IGNORECASE,
)
_YEAR_RIGHT_RE = re.compile(r"^\s*years?\b", re.IGNORECASE)
_CHAINED_YEAR_LEFT_RE = re.compile(
    r"\b(?:in|from|during|between|since|for|both|years?)\s+"
    r"(?:both\s+)?"
    r"(?:(?:19\d{2}|20\d{2}|2100)\s*(?:,|and|&|or|to|[-–—]|through)\s*)+$",
    re.IGNORECASE,
)
_COUNT_NOUN_RIGHT_RE = re.compile(
    r"^\s*(?:matching|unique|public|listed|returned|retrieved)?\s*"
    r"(?:publications?|papers?|records?|matches?|items?|results?|profiles?|faculty|authors?|co[-\s]?authors?|counts?)\b",
    re.IGNORECASE,
)
_RETRIEVED_LEFT_RE = re.compile(
    r"\b(?:found|retrieved|returned|showing|shows?|listed|displays?|displaying|only|there\s+(?:is|are))\s*(?:only\s+)?$",
    re.IGNORECASE,
)
_SUMMARY_TOTAL_LEFT_RE = re.compile(
    r"\b(?:out\s+of|across|among|from\s+(?:these|the)|based\s+on)\s+(?:the\s+)?$",
    re.IGNORECASE,
)
_SUMMARY_TOTAL_PHRASE_LEFT_RE = re.compile(
    r"\btotal\s+(?:count|number)\s+of\s+"
    r"(?:(?:matching|unique|public|approved|listed|returned|retrieved)\s+)?"
    r"(?:publications?|papers?|records?|matches?|items?|results?|profiles?|faculty(?:\s+members?)?)\s+"
    r"(?:is|was|are|=|:)\s*$",
    re.IGNORECASE,
)
_SUMMARY_TOTAL_RIGHT_RE = re.compile(
    r"^\s*(?:matching|unique|public|listed|returned|retrieved)?\s*"
    r"(?:publications?|papers?|records?|matches?|items?|results?|profiles?|faculty)\s+(?:in\s+total|overall|total)\b",
    re.IGNORECASE,
)
_REL_ENTRY_NOUN_RIGHT_RE = re.compile(
    r"^\s*(?:matching|unique|public|listed|returned|retrieved|faculty|ddu|direct|indirect|1-hop|2-hop)?\s*"
    r"(?:connections?|collaborators?|partners?|relationships?|entries|rows?)\b",
    re.IGNORECASE,
)
_PAREN_QUALIFIER_RE = re.compile(
    r"^\s*(?:(?:matching|unique|public|listed|returned|retrieved)?\s*"
    r"(?:publications?|papers?|records?|matches?|associations?|links?|co[-\s]?authors?|items?)\s*)?"
    r"\(\s*(raw|unverified|approved|verified|confirmed)(?:\s+(?:count|match(?:es)?|associations?|links?))?\s*\)",
    re.IGNORECASE,
)
_DECREASE_CUE_RE = re.compile(
    r"\b(?:decreased?|lower|fewer|less|dropped?|declined?|reduced?)\b",
    re.IGNORECASE,
)
_INCREASE_CUE_RE = re.compile(
    r"\b(?:increased?|higher|more|greater|exceeds?|rose|grew|gained?)\b",
    re.IGNORECASE,
)


def _add_if_num(value: Any, out: set[float]) -> None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        out.add(float(value))


def _collect_numbers_from_value(value: Any, out: set[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        out.add(float(value))
        return
    if isinstance(value, list):
        for v in value:
            _collect_numbers_from_value(v, out)
        return
    if isinstance(value, dict):
        for v in value.values():
            _collect_numbers_from_value(v, out)


def _item_dates(item: dict[str, Any]) -> set[str]:
    dates: set[str] = set()
    for key in ("Publication.publication_date", "publication_date"):
        val = item.get(key)
        if isinstance(val, str) and _ISO_DATE_RE.fullmatch(val.strip()):
            dates.add(val.strip())
    return dates


def _item_numeric_buckets(item: dict[str, Any], bundle: EvidenceBundle) -> dict[str, set[float]]:
    """Build field-typed numeric allowlists for a single evidence item (never flattened together)."""
    buckets: dict[str, set[float]] = {
        "raw_count": set(),
        "approved_count": set(),
        "agreed_rel_count": set(),
        "hop_distance": set(),
        "rank": set(),
        "author_position": set(),
        "year": set(),
        "group_key": set(),
        "group_value": set(),
    }
    _add_if_num(item.get("raw_count"), buckets["raw_count"])
    _add_if_num(item.get("approved_count"), buckets["approved_count"])
    if (
        "raw_count" in item
        and "approved_count" in item
        and isinstance(item.get("raw_count"), (int, float))
        and isinstance(item.get("approved_count"), (int, float))
        and not isinstance(item.get("raw_count"), bool)
        and not isinstance(item.get("approved_count"), bool)
        and float(item["raw_count"]) == float(item["approved_count"])
    ):
        buckets["agreed_rel_count"].add(float(item["raw_count"]))
    _add_if_num(item.get("hop_distance"), buckets["hop_distance"])
    _add_if_num(item.get("rank"), buckets["rank"])
    _add_if_num(item.get("PublicationAuthor.author_position"), buckets["author_position"])
    _add_if_num(item.get("author_position"), buckets["author_position"])
    _add_if_num(item.get("Publication.publication_year"), buckets["year"])
    _add_if_num(item.get("publication_year"), buckets["year"])
    for d in _item_dates(item):
        buckets["year"].add(float(int(d[:4])))

    if bundle.result_type in {"GroupedResult", "RankedResult"}:
        group_keys = set(bundle.group_by_fields)
        group_bare = {g.split(".", 1)[1] if "." in g else g for g in group_keys}
        for k, v in item.items():
            if k in {"citation_tag", "entity_name", "id", "rank", "hop_distance", "raw_count", "approved_count"}:
                continue
            bare = k.split(".", 1)[1] if "." in k else k
            if k in group_keys or bare in group_bare:
                _add_if_num(v, buckets["group_key"])
                if bare == "publication_year":
                    _add_if_num(v, buckets["year"])
            else:
                _add_if_num(v, buckets["group_value"])
    return buckets


def _merge_buckets(items: list[dict[str, Any]], bundle: EvidenceBundle) -> dict[str, set[float]]:
    merged: dict[str, set[float]] = {
        "raw_count": set(),
        "approved_count": set(),
        "agreed_rel_count": set(),
        "hop_distance": set(),
        "rank": set(),
        "author_position": set(),
        "year": set(),
        "group_key": set(),
        "group_value": set(),
    }
    for it in items:
        cur = _item_numeric_buckets(it, bundle)
        for k, vals in cur.items():
            merged[k].update(vals)
    return merged


def _bundle_summary_numbers(bundle: EvidenceBundle) -> set[float]:
    """Numbers valid ONLY for citation-free aggregate/scalar/comparison results."""
    nums: set[float] = set()
    if bundle.result_type in {"AggregateResult", "ScalarResult"}:
        _add_if_num(bundle.scalar_display, nums)
        return nums
    if bundle.result_type == "ComparisonResult" and isinstance(bundle.comparison, dict):
        for k in ("left", "right", "value", "raw_value"):
            _collect_numbers_from_value(bundle.comparison.get(k), nums)
        return nums
    return nums


def _bundle_retrieved_count_numbers(bundle: EvidenceBundle, cited_items: list[dict[str, Any]]) -> set[float]:
    nums: set[float] = set()
    if cited_items:
        nums.add(float(len(cited_items)))
    else:
        nums.add(float(len(bundle.items)))
        _add_if_num(bundle.total_count, nums)
        _add_if_num(bundle.actual_count, nums)
    return nums


def _bundle_completeness_numbers(bundle: EvidenceBundle) -> set[float]:
    nums: set[float] = set()
    _collect_numbers_from_value(bundle.completeness, nums)
    return nums


def _classify_numeric_cue(
    sent: str,
    start: int,
    end: int,
    val: float,
    bundle: EvidenceBundle,
) -> str:
    """Classify the semantic evidence field referenced by a number at `[start, end)`."""
    left_raw = sent[max(0, start - 36):start]
    left_parts = _NUMERIC_CUE_LEFT_STOP_RE.split(left_raw)
    left = left_parts[-1] if left_parts else left_raw

    right_raw = sent[end:min(len(sent), end + 52)]
    # Check an immediate parenthetical qualifier (e.g. "3 publications (raw count)") before stopping at "(".
    pm = _PAREN_QUALIFIER_RE.match(right_raw)
    if pm:
        qual = pm.group(1).lower()
        return "raw_count" if qual in {"raw", "unverified"} else "approved_count"
    right_parts = _NUMERIC_CUE_RIGHT_STOP_RE.split(right_raw[:36])
    right = right_parts[0] if right_parts else right_raw[:36]

    if _RAW_RIGHT_RE.search(right) or _RAW_LEFT_RE.search(left):
        return "raw_count"
    if _APPROVED_RIGHT_RE.search(right) or _APPROVED_LEFT_RE.search(left):
        return "approved_count"
    if _HOP_RIGHT_RE.search(right) or _HOP_LEFT_RE.search(left):
        return "hop_distance"
    if _AUTHOR_POS_LEFT_RE.search(left) or _AUTHOR_POS_RIGHT_RE.search(right):
        return "author_position"
    if _POSITION_LEFT_RE.search(left):
        return "rank" if bundle.result_type == "RankedResult" else "author_position"
    if _RANK_LEFT_RE.search(left) or _RANK_RIGHT_RE.search(right):
        return "rank"
    if _TOP_LEFT_RE.search(left):
        return "requested_top"
    if _OMITTED_RIGHT_RE.search(right) or _OMITTED_LEFT_RE.search(left):
        return "omitted_count"
    if _COMPLETENESS_RIGHT_RE.search(right) or _COMPLETENESS_LEFT_RE.search(left):
        return "completeness"
    is_int_year = 1900 <= val <= 2100 and abs(val - round(val)) == 0
    if is_int_year and not _COUNT_NOUN_RIGHT_RE.search(right):
        if _YEAR_LEFT_RE.search(left) or _YEAR_RIGHT_RE.search(right) or _CHAINED_YEAR_LEFT_RE.search(left_raw) or (
            left_raw.rstrip().endswith("(") and right_raw.lstrip().startswith(")")
        ):
            return "year"
    if _RETRIEVED_LEFT_RE.search(left) and _REL_ENTRY_NOUN_RIGHT_RE.search(right):
        return "rel_entry_count"
    if _SUMMARY_TOTAL_LEFT_RE.search(left) and _COUNT_NOUN_RIGHT_RE.search(right):
        return "summary_total"
    left_long_parts = _NUMERIC_CUE_LEFT_STOP_RE.split(sent[max(0, start - 60):start])
    left_long = left_long_parts[-1] if left_long_parts else sent[max(0, start - 60):start]
    if _SUMMARY_TOTAL_PHRASE_LEFT_RE.search(left_long):
        return "summary_total"
    if _SUMMARY_TOTAL_RIGHT_RE.search(right_raw[:64]):
        return "summary_total"
    if _RETRIEVED_LEFT_RE.search(left) and _COUNT_NOUN_RIGHT_RE.search(right):
        return "retrieved_count"
    return "generic_count"


def _validate_sentence_numbers(
    sent: str,
    *,
    cited_items: list[dict[str, Any]],
    valid_seg_tags: list[str],
    bundle: EvidenceBundle,
    summary_nums: set[float],
    is_limitation: bool,
    label_text: str | None = None,
) -> tuple[str | None, str | None]:
    """Validate ISO dates, completeness fractions, and field-typed numbers inside one sentence."""
    # 1. Validate full ISO dates (YYYY-MM-DD) directly so month/day never leak as counts.
    date_pool_items = cited_items if (cited_items or bundle.citations) else bundle.items
    allowed_dates: set[str] = set()
    for it in date_pool_items:
        allowed_dates.update(_item_dates(it))

    def _check_iso(match: re.Match[str]) -> str:
        if match.group(1) not in allowed_dates:
            if not valid_seg_tags and bundle.citations and not is_limitation:
                raise _NumericCheckError("missing_citation", f"Uncited factual claim contains date '{match.group(1)}'.")
            raise _NumericCheckError("unsupported_number", f"Date '{match.group(1)}' is not supported by the cited evidence record(s).")
        return " [DATE] "

    try:
        scrubbed = _ISO_DATE_RE.sub(_check_iso, sent)
    except _NumericCheckError as exc:
        return exc.code, exc.message

    # 2. Validate explicit completeness fractions (e.g. "1/2 matching publications").
    pd_comp = bundle.completeness.get("publication_date") if isinstance(bundle.completeness, dict) else None

    def _check_fraction(match: re.Match[str]) -> str:
        num = int(match.group(1))
        den = int(match.group(2))
        if isinstance(pd_comp, dict) and pd_comp.get("available") == num and pd_comp.get("total") == den:
            return " [FRACTION] "
        raise _NumericCheckError(
            "unsupported_number",
            f"Fraction '{match.group(0).strip()}' does not match completeness metadata.",
        )

    try:
        scrubbed = _COMPLETENESS_FRACTION_RE.sub(_check_fraction, scrubbed)
    except _NumericCheckError as exc:
        return exc.code, exc.message

    # 3. Validate each remaining numeric token against its semantic evidence bucket only.
    if cited_items:
        buckets = _merge_buckets(cited_items, bundle)
    elif bundle.result_type in {"GroupedResult", "RankedResult"}:
        grp_matches = _matching_group_items(bundle, label_text if label_text is not None else scrubbed)
        buckets = _merge_buckets(grp_matches, bundle) if grp_matches else {}
    else:
        buckets = {}

    comp_nums = _bundle_completeness_numbers(bundle)
    retrieved_nums = _bundle_retrieved_count_numbers(bundle, cited_items)

    for nm in _NUMBER_RE.finditer(scrubbed):
        raw_num = nm.group(1).replace(",", "")
        is_pct = nm.group(2) == "%"
        try:
            val = float(raw_num)
        except ValueError:
            continue
        cue = _classify_numeric_cue(scrubbed, nm.start(), nm.end(), val, bundle)
        allowed: set[float] = set()
        if cue == "raw_count":
            allowed = buckets.get("raw_count", set())
            if not allowed and bundle.result_type in {"AggregateResult", "ScalarResult"}:
                if bundle.association_scope in {"ALL", "RAW_WITH_APPROVED", "EXTERNAL_LISTED_ONLY"}:
                    allowed = set(summary_nums)
        elif cue == "approved_count":
            allowed = buckets.get("approved_count", set())
            if not allowed and bundle.result_type in {"AggregateResult", "ScalarResult"}:
                # Permit 'N approved publications' for authoritative AggregateResult/ScalarResult
                # matching the exact scalar_display (never permits fabricated counts or raw-only scopes).
                if bundle.association_scope in {None, "APPROVED_FACULTY"} and bundle.count_unit in {
                    "UNIQUE_PUBLICATIONS",
                    "FACULTY_ASSOCIATIONS",
                    "SHARED_PUBLICATIONS",
                    None,
                }:
                    allowed = set(summary_nums)
        elif cue == "hop_distance":
            allowed = buckets.get("hop_distance", set())
        elif cue == "author_position":
            allowed = buckets.get("author_position", set())
        elif cue == "rank":
            allowed = buckets.get("rank", set())
        elif cue == "requested_top":
            if bundle.result_type == "RankedResult" and bundle.requested_count is not None:
                allowed = {float(bundle.requested_count)}
        elif cue == "omitted_count":
            if bundle.evidence_truncated:
                allowed = {float(bundle.omitted_row_count)}
        elif cue == "completeness":
            allowed = comp_nums
        elif cue == "year":
            filter_years = {float(y) for y in bundle.applied_filter_years}
            if cited_items:
                item_years = buckets.get("year", set())
                allowed = item_years if item_years else filter_years
            elif bundle.result_type in {"GroupedResult", "RankedResult"}:
                allowed = buckets.get("year", set()) | buckets.get("group_key", set()) | filter_years
            else:
                allowed = set(summary_nums) | filter_years
        elif cue == "rel_entry_count":
            if bundle.result_type == "RelationshipSet":
                allowed = {float(len(cited_items))} if cited_items else retrieved_nums
            else:
                allowed = retrieved_nums
        elif cue == "summary_total":
            # Allow overall bundle total_count / actual_count in summary framing (e.g. "Out of 20 publications...")
            # without loosening per-row numeric verification or RelationshipSet entity counts.
            allowed = set()
            if bundle.result_type != "RelationshipSet":
                _add_if_num(bundle.total_count, allowed)
                _add_if_num(bundle.actual_count, allowed)
                if not allowed:
                    allowed = {float(len(bundle.items))}
            elif bundle.total_count is not None:
                allowed.add(float(bundle.total_count))
        elif cue == "retrieved_count":
            if cited_items:
                # Never validate a RelationshipSet claim's entity count with len(cited_items).
                if bundle.result_type != "RelationshipSet":
                    allowed = {float(len(cited_items))}
                else:
                    allowed = buckets.get("agreed_rel_count", set())
            elif bundle.result_type in {"AggregateResult", "ScalarResult", "ComparisonResult"}:
                allowed = set(summary_nums)
            elif bundle.result_type in {"GroupedResult", "RankedResult"}:
                allowed = buckets.get("group_value", set()) if buckets else retrieved_nums
            else:
                allowed = retrieved_nums
        else:
            # Generic / unqualified numeric claim: strict bucket lookup (no year/rank/hop/len leaks).
            if cited_items:
                if bundle.result_type == "RelationshipSet":
                    allowed = buckets.get("agreed_rel_count", set())
                elif bundle.result_type == "RankedResult":
                    allowed = buckets.get("group_value", set())
                elif is_limitation:
                    allowed = comp_nums | ({float(bundle.omitted_row_count)} if bundle.evidence_truncated else set())
                else:
                    allowed = set()
            elif bundle.result_type in {"GroupedResult", "RankedResult"}:
                allowed = buckets.get("group_value", set())
            elif bundle.result_type in {"AggregateResult", "ScalarResult", "ComparisonResult"}:
                allowed = set(summary_nums)
            elif is_limitation:
                allowed = comp_nums | ({float(bundle.omitted_row_count)} if bundle.evidence_truncated else set())
            else:
                allowed = set()

        matched_ok = _number_matches_allowed(val, is_pct, allowed)
        if bundle.result_type == "ComparisonResult" and is_pct and isinstance(bundle.comparison, dict):
            comp_ref = bundle.comparison.get("raw_value")
            if not isinstance(comp_ref, (int, float)) or isinstance(comp_ref, bool):
                comp_ref = bundle.comparison.get("value")
            if isinstance(comp_ref, (int, float)) and not isinstance(comp_ref, bool) and comp_ref < 0:
                clause_text = _clause_containing_span(scrubbed, nm.start(), nm.end())
                dm = _DECREASE_CUE_RE.search(clause_text)
                im = _INCREASE_CUE_RE.search(clause_text)
                has_dec = bool(dm and not _is_negated_locally(clause_text, dm.start(), dm.end()))
                has_inc = bool(im and not _is_negated_locally(clause_text, im.start(), im.end()))
                if has_dec and not has_inc:
                    # Accept positive magnitude for decrease phrasing (e.g. "decreased by 50%"),
                    # while rejecting double negatives like "decreased by -50%" and keeping
                    # parenthetical signed values like "(10 vs 20, -50.0%)" valid.
                    if val > 0:
                        matched_ok = matched_ok or _number_matches_allowed(val, True, {abs(float(comp_ref))})
                    elif val < 0 and re.search(
                        r"\b(?:decreased?|dropped?|declined?|reduced?)\s+by\s*$",
                        scrubbed[max(0, nm.start() - 24):nm.start()],
                        re.IGNORECASE,
                    ):
                        matched_ok = False

        if not matched_ok:
            if (
                not valid_seg_tags
                and bundle.citations
                and not is_limitation
                and bundle.result_type not in {"AggregateResult", "ScalarResult", "ComparisonResult", "GroupedResult"}
            ):
                return "missing_citation", f"Uncited factual claim contains unsupported value '{nm.group(0).strip()}'."
            return "unsupported_number", f"Numeric value '{nm.group(0).strip()}' is not supported by the cited evidence field(s)."
    return None, None


class _NumericCheckError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _matching_group_items(bundle: EvidenceBundle, sentence: str) -> list[dict[str, Any]]:
    """Find GroupedResult row(s) whose group key value(s) or enriched display label appear in `sentence`."""
    if bundle.result_type != "GroupedResult" or not bundle.group_by_fields:
        return []
    low = sentence.lower()
    matched: list[dict[str, Any]] = []
    for item in bundle.items:
        candidates: list[str] = []
        for gf in bundle.group_by_fields:
            bare = gf.split(".", 1)[1] if "." in gf else gf
            val = item.get(gf, item.get(bare))
            if val is not None:
                val_s = str(val).strip()
                if val_s:
                    candidates.append(val_s)
            if bare == "id":
                for lbl_key in (
                    "FacultyProfile.full_name",
                    "full_name",
                    "Publication.title",
                    "title",
                    "Department.name",
                    "name",
                    "label",
                ):
                    lv = item.get(lbl_key)
                    if isinstance(lv, str) and lv.strip():
                        candidates.append(lv.strip())
        for cand in candidates:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(cand.lower())}(?![A-Za-z0-9_])", low):
                matched.append(item)
                break
    return matched


def _mentioned_citation_tags(bundle: EvidenceBundle, text: str) -> list[str]:
    """Return citation tags whose canonical label appears verbatim in `text`."""
    low = text.lower()
    hits: list[str] = []
    for tag, cit in bundle.citation_map.items():
        lbl = str(cit.get("label") or "").strip().lower()
        if len(lbl) >= 4 and lbl in low:
            hits.append(tag)
    return hits


def _clause_containing_span(sentence_text: str, start: int, end: int) -> str:
    """Return the contrastive/independent clause spanning `[start, end)`."""
    pos = 0
    for m in _CLAUSE_SPLIT_RE.finditer(sentence_text):
        if m.start() >= end:
            return sentence_text[pos:m.start()].strip() or sentence_text
        if m.end() <= start:
            pos = m.end()
    return sentence_text[pos:].strip() or sentence_text


def _mask_quotes(text: str, quoted_literals: tuple[str, ...]) -> str:
    masked = re.sub(r'"[^"\n]{2,300}"', " [TITLE] ", text)
    masked = re.sub(r"\u201c[^\u201d\n]{2,300}\u201d", " [TITLE] ", masked)
    for lit in quoted_literals:
        if lit and len(lit) >= 4:
            # Use non-word lookarounds (not \b) so punctuation-bounded titles like "[P99]" or "C++" still match
            # while short literals like "Rank" or "Data" never mask inside "ranked" or "database".
            masked = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(lit)}(?![A-Za-z0-9_])",
                " [LITERAL] ",
                masked,
                flags=re.IGNORECASE,
            )
    return masked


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
        name = (
            item.get("FacultyProfile.full_name")
            or item.get("full_name")
            or item.get("Publication.title")
            or item.get("title")
            or item.get("PublicationAuthor.author_name")
            or item.get("author_name")
            or "Record"
        )
        pub_yr = item.get("Publication.publication_year") or item.get("publication_year")
        if pub_yr is not None and (item.get("Publication.title") or item.get("title")) and "hop_distance" not in item:
            name = f"{name} ({pub_yr})"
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
        title = item.get("Publication.title") or item.get("title")
        yr = item.get("Publication.publication_year") or item.get("publication_year")
        cnt = item.get("count")
        rank_txt = f"Rank {item['rank']}: " if result_type == "RankedResult" and item.get("rank") is not None else ""
        if not title and yr is not None:
            cnt_txt = f" ({cnt} publication(s))" if cnt is not None else ""
            return f"{rank_txt}Year {yr}{cnt_txt}{tag}"
        title = title or "Untitled publication"
        yr_txt = f" ({yr})" if yr is not None else ""
        cnt_txt = f" — {cnt} publication(s)" if result_type == "RankedResult" and cnt is not None else ""
        fac_names = item.get("approved_faculty_names")
        fac_txt = ""
        if isinstance(fac_names, list) and fac_names:
            fac_txt = " — Faculty: " + ", ".join(str(x) for x in fac_names[:5])
            if len(fac_names) > 5:
                fac_txt += f" (+{len(fac_names) - 5} more)"
        return f"{rank_txt}{title}{yr_txt}{cnt_txt}{fac_txt}{tag}"
    if ent == "FacultyProfile":
        name = item.get("FacultyProfile.full_name") or item.get("full_name") or item.get("label") or "Faculty member"
        desig = item.get("FacultyProfile.designation") or item.get("designation")
        cnt = item.get("count")
        rank_txt = f"Rank {item['rank']}: " if result_type == "RankedResult" and item.get("rank") is not None else ""
        cnt_txt = f" ({cnt} publication(s))" if result_type in {"RankedResult", "GroupedResult"} and cnt is not None else ""
        desig_txt = f" — {desig}" if desig else ""
        return f"{rank_txt}{name}{cnt_txt}{desig_txt}{tag}"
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


def _format_aggregate_sentence(bundle: EvidenceBundle, is_lb: bool) -> str:
    """Render natural-language AggregateResult/ScalarResult prose without exposing raw enum tokens."""
    if bundle.has_null_numeric_value:
        return "This value could not be computed from available data (N/A, not zero)."
    raw_val = bundle.scalar_display
    is_one = raw_val == 1 or raw_val == 1.0
    val_s = str(raw_val)
    unit = bundle.count_unit or bundle.metric_unit
    scope = bundle.association_scope
    is_approved = scope == "APPROVED_FACULTY"
    if unit == "UNIQUE_PUBLICATIONS":
        noun_sg = "approved publication" if is_approved else "publication"
        noun_pl = "approved publications" if is_approved else "publications"
    elif unit == "FACULTY_MEMBERS":
        noun_sg, noun_pl = "faculty member", "faculty members"
    elif unit == "FACULTY_ASSOCIATIONS":
        noun_sg = "approved faculty-publication association" if is_approved else "faculty-publication association"
        noun_pl = "approved faculty-publication associations" if is_approved else "faculty-publication associations"
    elif unit == "LISTED_AUTHOR_SLOTS":
        noun_sg, noun_pl = "listed author slot", "listed author slots"
    elif unit == "DISTINCT_AUTHORS":
        noun_sg, noun_pl = "distinct author", "distinct authors"
    elif unit == "EXTERNAL_AUTHORS":
        noun_sg, noun_pl = "external author", "external authors"
    elif unit == "SHARED_PUBLICATIONS":
        noun_sg, noun_pl = "shared publication", "shared publications"
    elif unit == "COLLABORATION_PAIRS":
        noun_sg, noun_pl = "collaboration pair", "collaboration pairs"
    elif unit == "PERCENTAGE":
        return f"The result is {val_s}%."
    elif unit == "DURATION_YEARS":
        return f"The result is {val_s} " + ("year." if is_one else "years.")
    else:
        return f"The result is at least {val_s} (lower bound from an incomplete scan)." if is_lb else f"The result is {val_s}."
    noun = noun_sg if is_one else noun_pl
    if is_lb:
        return f"There are at least {val_s} {noun} matching your query (lower bound from an incomplete scan)."
    verb = "is" if is_one else "are"
    return f"There {verb} {val_s} {noun} matching your query."


def build_deterministic_answer(
    ask_body: dict[str, Any],
    bundle: EvidenceBundle,
    *,
    plan_summary: Any | None = None,
) -> str:
    """Build a strictly grounded, deterministic answer covering every QA-4 status & result type."""
    status = str(ask_body.get("status") or "failed")
    domain_state = ask_body.get("domain_state")
    warnings = [str(w) for w in (ask_body.get("warnings") or []) if w]
    interpreted = str(ask_body.get("interpreted_as") or "").strip()
    expected_shape = getattr(plan_summary, "expected_answer_shape", None) if plan_summary is not None else None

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
            msg = "No publicly visible record matched the requested identifier or name."
            return f"Inconclusive — {msg}" if expected_shape == "yes_no" else msg
        if bundle.flags.get("scan_incomplete"):
            msg = "The scan was incomplete; absence from these results is not definitive."
            return f"Inconclusive — {msg}" if expected_shape == "yes_no" else msg
        base = (
            "No — no publicly visible records matched the factual query."
            if expected_shape == "yes_no"
            else (
                "No publicly visible publications matched all specified entity and filter conditions."
                if plan_summary is not None and getattr(plan_summary, "entity_logic", None) in {"all", "exclude"}
                else "No publicly visible records matched the factual query."
            )
        )
        if bundle.suggestions_count > 0:
            base += f" {bundle.suggestions_count} optional semantic suggestion(s) are shown separately below (not factual matches)."
        return base

    if not bundle.has_factual_data:
        if status == "partial_data":
            clar = ask_body.get("clarification") if isinstance(ask_body.get("clarification"), dict) else {}
            if clar.get("message"):
                return str(clar["message"])
            if ask_body.get("error_code") == "not_found":
                msg = "The bounded search scan reached its budget before completing; absence from this partial scan is not definitive."
                return f"Inconclusive — {msg}" if expected_shape == "yes_no" else msg
            return "Inconclusive — only partial results are available for this request." if expected_shape == "yes_no" else "Only partial results are available for this request."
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
        left_lbl = getattr(plan_summary, "compare_left", None) or "left"
        right_lbl = getattr(plan_summary, "compare_right", None) or "right"
        if mode == "side_by_side":
            diff_txt = ""
            if (
                isinstance(comp.get("left"), (int, float))
                and isinstance(comp.get("right"), (int, float))
                and not isinstance(comp.get("left"), bool)
                and not isinstance(comp.get("right"), bool)
            ):
                diff = comp["left"] - comp["right"]
                diff_txt = f" (difference: {diff:+g})" if isinstance(diff, float) and not diff.is_integer() else f" (difference: {int(diff):+d})"
            parts.append(f"Side-by-side comparison: {left_lbl} = {left_s}, {right_lbl} = {right_s}{diff_txt}.")
        else:
            parts.append(f"Comparison ({mode}): {left_lbl} = {left_s}, {right_lbl} = {right_s}, result = {val_s}.")
    elif rt in {"AggregateResult", "ScalarResult"}:
        agg_sent = _format_aggregate_sentence(bundle, is_lb)
        if expected_shape == "yes_no":
            if bundle.has_null_numeric_value:
                agg_sent = f"Inconclusive — {agg_sent}"
            elif isinstance(bundle.scalar_display, (int, float)) and not isinstance(bundle.scalar_display, bool):
                if bundle.scalar_display > 0:
                    agg_sent = f"Yes — {agg_sent}"
                elif is_lb or flags.get("scan_incomplete"):
                    agg_sent = f"Inconclusive — {agg_sent}"
                else:
                    agg_sent = f"No — {agg_sent}"
        parts.append(agg_sent)
    elif bundle.is_explain_result:
        parts.append(" ".join(str(it.get("summary") or "") for it in bundle.items[:5]).strip() or "Explanation metadata returned.")
    else:
        displayed_items = bundle.items[:6]
        shown = len(displayed_items)
        total = bundle.total_count
        if total is not None:
            total_txt = f"at least {total}" if is_lb else str(total)
            header = f"Found {total_txt} matching record(s)"
            if shown < total:
                header += f" (showing {shown})"
            header += ":"
        else:
            header = f"Retrieved {shown} factual record(s):"
        if expected_shape == "yes_no":
            header = f"Yes — {header}" if shown > 0 else f"Inconclusive — {header}"
        lines = [_build_item_line(it, rt) for it in displayed_items]
        if len(lines) >= 2:
            parts.append(header + "\n" + "\n".join(f"- {ln}" for ln in lines))
        elif len(lines) == 1:
            parts.append(header + " " + lines[0] + ".")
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
        if rt not in {"AggregateResult", "ScalarResult", "ComparisonResult"} and not bundle.is_explain_result:
            if total is not None and total > shown:
                omitted_display = max(bundle.omitted_row_count, total - shown)
            else:
                omitted_display = bundle.omitted_row_count + max(0, len(bundle.items) - shown)
        else:
            omitted_display = bundle.omitted_row_count
        if omitted_display > 0:
            disclosures.append(
                f"Evidence is truncated ({omitted_display} row(s) omitted) and is not a complete list."
            )
        else:
            disclosures.append(
                f"Result set is limited upstream (all {len(bundle.items)} returned row(s) shown); not a complete list."
            )
    if rt == "RankedResult" and bundle.requested_count is not None and (bundle.actual_count or 0) < bundle.requested_count:
        disclosures.append(
            f"Only {bundle.actual_count or 0} matching record(s) were available for the requested top {bundle.requested_count}."
        )
    if disclosures:
        return "\n".join(parts + [" ".join(disclosures)]).strip()
    return "\n".join(parts).strip()


def _check_comparison_direction(sentence: str, comparison: dict[str, Any]) -> str | None:
    left = comparison.get("left")
    right = comparison.get("right")
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return None
    hm = _HIGHER_COMP_RE.search(sentence)
    if hm and not _is_negated_locally(sentence, hm.start(), hm.end()) and left < right:
        return "Claim states higher/more/increased when left value is less than right value."
    lm = _LOWER_COMP_RE.search(sentence)
    if lm and not _is_negated_locally(sentence, lm.start(), lm.end()) and left > right:
        return "Claim states lower/fewer/decreased when left value is greater than right value."
    tm = _TIED_COMP_RE.search(sentence)
    if tm and not _is_negated_locally(sentence, tm.start(), tm.end()) and left != right:
        return "Claim states values are tied/equal when left and right differ."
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


def _verify_segment_unit(
    *,
    text: str,
    list_tags: list[str],
    idx: int,
    bundle: EvidenceBundle,
    valid_tags: set[str],
    summary_nums: set[float],
    is_limitation: bool = False,
) -> tuple[str | None, list[dict[str, Any]], bool]:
    """Verify one answer segment (or `limitations_note`) with strict scoping and per-sentence negation."""
    issues: list[dict[str, Any]] = []
    # Mask double-quoted titles first (preserving entity labels and inline tags for sentence scoping).
    title_masked = _mask_quotes(text, ())
    # Also respect verbatim evidence literals when extracting inline tags so an unquoted title
    # containing "[P99]" never creates a fake citation error.
    literal_masked = _mask_quotes(text, bundle.quoted_literals)
    inline_tags = _TAG_RE.findall(literal_masked)
    all_tags = list(dict.fromkeys(inline_tags + list_tags))

    # 1. Citation validation (never allow unknown tags or suggestions as fact).
    valid_seg_tags: list[str] = []
    invalid_seg_tags: list[str] = []
    for t in all_tags:
        if t in valid_tags:
            valid_seg_tags.append(t)
        else:
            invalid_seg_tags.append(t)

    if bundle.suggestions_count > 0 and (
        any(re.fullmatch(r"S\d+", t, re.IGNORECASE) for t in invalid_seg_tags)
        or re.search(r"\[\s*S\d+\s*\]", literal_masked, re.IGNORECASE)
    ):
        issues.append(_issue(
            "suggestion_cited_as_fact",
            "core",
            "Attempted to cite a semantic suggestion as factual evidence.",
            idx,
        ))
        return None, issues, True

    if invalid_seg_tags:
        if not valid_seg_tags and bundle.citations:
            issues.append(_issue(
                "unknown_citation",
                "core",
                f"Segment cited unknown or non-factual tag(s): {', '.join(invalid_seg_tags)}.",
                idx,
            ))
            return None, issues, True
        issues.append(_issue(
            "invalid_citation_stripped",
            "peripheral",
            f"Removed unverified citation tag(s): {', '.join(invalid_seg_tags)}.",
            idx,
        ))
        for bad in invalid_seg_tags:
            text = text.replace(f"[{bad}]", "").strip()
            title_masked = title_masked.replace(f"[{bad}]", "").strip()

    # 1b. Split into sentences keeping inline tags and entity labels aligned per sentence.
    raw_sentences = _split_sentences(title_masked, bundle.quoted_literals) or [title_masked]
    is_single_sentence = len(raw_sentences) == 1
    valid_inline_tags = [t for t in inline_tags if t in valid_tags]
    has_any_inline_tag = bool(valid_inline_tags)

    # Single coherent uncited claim mentioning exactly one record -> auto-attach deterministically.
    if is_single_sentence and not valid_seg_tags and bundle.citations:
        mentioned_tags = _mentioned_citation_tags(bundle, title_masked)
        if len(mentioned_tags) == 1:
            valid_seg_tags = [mentioned_tags[0]]
            issues.append(_issue(
                "missing_citation_attached",
                "peripheral",
                f"Attached unambiguous citation [{mentioned_tags[0]}] to entity-specific claim.",
                idx,
            ))
        elif len(mentioned_tags) > 1:
            issues.append(_issue(
                "missing_citation",
                "core",
                "Entity-specific claim named multiple records without citation tags.",
                idx,
            ))
            return None, issues, True

    # 2. Verify each sentence with strictly sentence-local citation scope.
    for raw_sent in raw_sentences:
        sent_literal_masked = _mask_quotes(raw_sent, bundle.quoted_literals)
        sent_inline_tags = list(dict.fromkeys(t for t in _TAG_RE.findall(sent_literal_masked) if t in valid_tags))
        sent_mentioned = _mentioned_citation_tags(bundle, raw_sent) if bundle.citations else []

        if is_single_sentence:
            sent_tags = list(valid_seg_tags)
        elif sent_inline_tags:
            # Inline tag(s) in this sentence scope ONLY this sentence.
            sent_tags = sent_inline_tags
        elif has_any_inline_tag:
            # Another sentence carried inline tag(s): NEVER broadcast them onto an uncited sentence.
            sent_tags = []
        elif valid_seg_tags and sent_mentioned and set(sent_mentioned).issubset(set(valid_seg_tags)):
            # Structured citations array with no inline tags anywhere: scope to the mentioned entity tag(s).
            sent_tags = list(dict.fromkeys(sent_mentioned))
        else:
            sent_tags = []

        # Reject an uncited sentence that names record(s) when factual citations exist.
        if not sent_tags and bundle.citations and sent_mentioned:
            issues.append(_issue(
                "missing_citation",
                "core",
                "Sentence referenced record(s) without its own citation tag.",
                idx,
            ))
            return None, issues, True

        # Entity-association check strictly inside THIS sentence's citation set.
        if sent_tags and len(bundle.citations) > 1:
            covered_labels = {
                str(bundle.citation_map[t]["label"]).lower() for t in sent_tags if t in bundle.citation_map
            }
            sent_lower = raw_sent.lower()
            for other_tag, other_cit in bundle.citation_map.items():
                if other_tag in sent_tags:
                    continue
                other_lbl = str(other_cit["label"]).lower()
                if len(other_lbl) >= 6 and other_lbl not in covered_labels and other_lbl in sent_lower:
                    issues.append(_issue(
                        "entity_citation_mismatch",
                        "core",
                        f"Segment referenced '{other_cit['label']}' without citing [{other_tag}].",
                        idx,
                    ))
                    return None, issues, True

        cited_items = _items_for_tags(bundle, sent_tags) if sent_tags else []
        sent = _TAG_RE.sub(" ", sent_literal_masked).strip()
        if not sent:
            continue

        # Evaluate negation-sensitive semantic assertions strictly inside each contrastive clause
        # so negation in one clause cannot suppress an independent positive claim in another.
        clauses = _split_clauses(sent)
        scope_items = cited_items or bundle.items
        has_unverified_assoc = any(
            it.get("is_ambiguous_faculty_match")
            or it.get("match_kind") == "raw_name_match"
            or (it.get("approved_count") == 0 and (it.get("raw_count") or 0) > 0)
            for it in scope_items
        )
        has_hop2 = any(it.get("hop_distance") == 2 for it in scope_items)
        has_missing_ri = bool(bundle.flags.get("missing_research_interests")) or any(
            it.get("entity_name") == "FacultyProfile"
            and not it.get("FacultyProfile.research_interests")
            and not it.get("research_interests")
            for it in scope_items
        )
        has_truncated = bool(
            bundle.evidence_truncated
            or bundle.flags.get("shared_pub_ids_capped")
            or bundle.flags.get("scan_incomplete")
        )

        for clause in clauses:
            for m in _UNSUPPORTED_METRIC_RE.finditer(clause):
                if not _is_negated_locally(clause, m.start(), m.end()):
                    if re.search(r"\d", clause[max(0, m.start() - 20):min(len(clause), m.end() + 25)]):
                        issues.append(_issue(
                            "unsupported_metric_claim",
                            "core",
                            "Claimed a value for an unsupported metric (such as h-index, citation count, or impact factor).",
                            idx,
                        ))
                        return None, issues, True

            if has_unverified_assoc:
                for m in _APPROVED_CLAIM_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "approval_semantics_contradiction",
                            "core",
                            "Described a raw or ambiguous match as an approved/confirmed DDU faculty association.",
                            idx,
                        ))
                        return None, issues, True

            if has_hop2:
                for m in _DIRECT_COAUTHOR_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "hop_distance_contradiction",
                            "core",
                            "Described a 2-hop relationship as a direct co-authorship.",
                            idx,
                        ))
                        return None, issues, True

            if has_missing_ri:
                for m in _NO_EXPERTISE_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "missing_data_negative_claim",
                            "core",
                            "Interpreted missing research interests as absence of expertise.",
                            idx,
                        ))
                        return None, issues, True

            if bundle.flags.get("total_count_is_lower_bound"):
                for m in _EXACT_TOTAL_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "lower_bound_claimed_exact",
                            "core",
                            "Described a lower-bound total as an exact count.",
                            idx,
                        ))
                        return None, issues, True

            if has_truncated:
                for m in _COMPLETE_LIST_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "truncated_claimed_complete",
                            "core",
                            "Described a truncated, capped, or incomplete result as a complete list.",
                            idx,
                        ))
                        return None, issues, True

            if bundle.has_null_numeric_value:
                for m in _ZERO_AGG_RE.finditer(clause):
                    if not _is_negated_locally(clause, m.start(), m.end()):
                        issues.append(_issue(
                            "null_aggregate_claimed_zero",
                            "core",
                            "Stated zero for an undefined/null numeric aggregate (must be N/A).",
                            idx,
                        ))
                        return None, issues, True

            if bundle.result_type == "ComparisonResult" and isinstance(bundle.comparison, dict):
                comp_err = _check_comparison_direction(clause, bundle.comparison)
                if comp_err:
                    issues.append(_issue("comparison_direction_contradiction", "core", comp_err, idx))
                    return None, issues, True

            # Reject negating membership of a positive RecordSet member while preserving
            # legitimate uncertainty, missing-metadata, and approval-status disclosures.
            if (
                not is_limitation
                and bundle.result_type == "RecordSet"
                and not bundle.is_explain_result
                and bundle.entity_name in {"FacultyProfile", "Publication"}
                and cited_items
                and not _DISCLOSURE_UNCERTAINTY_RE.search(clause)
                and _NEGATED_MEMBERSHIP_RE.search(clause)
            ):
                issues.append(_issue(
                    "membership_polarity_contradiction",
                    "core",
                    "Negated membership or publication activity for a record present in the positive matching RecordSet.",
                    idx,
                ))
                return None, issues, True

        if bundle.result_type == "RankedResult" and cited_items:
            rank_err = _check_ranking_positions(sent, cited_items)
            if rank_err:
                issues.append(_issue("ranking_contradiction", "core", rank_err, idx))
                return None, issues, True

        num_err_code, num_err_msg = _validate_sentence_numbers(
            sent,
            cited_items=cited_items,
            valid_seg_tags=sent_tags,
            bundle=bundle,
            summary_nums=summary_nums,
            is_limitation=is_limitation,
            label_text=raw_sent,
        )
        if num_err_code is not None:
            issues.append(_issue(num_err_code, "core", num_err_msg or "Unsupported numeric claim.", idx))
            return None, issues, True

    for t in valid_seg_tags:
        if f"[{t}]" not in text:
            text = f"{text} [{t}]"
    return re.sub(r"\s{2,}", " ", text).strip(), issues, False


def _check_task_fulfillment(
    joined: str,
    bundle: EvidenceBundle,
    plan_summary: Any | None,
) -> list[dict[str, Any]]:
    """Conservative deterministic checks against trusted `PlanExecutionSummary` (Stage D-1)."""
    if plan_summary is None:
        return []
    out: list[dict[str, Any]] = []
    expected_shape = getattr(plan_summary, "expected_answer_shape", None)
    is_lb = bool(bundle.flags.get("total_count_is_lower_bound"))
    is_incomplete = is_lb or bool(bundle.flags.get("scan_incomplete"))

    # 1. yes_no contract: reject direct polarity contradiction or missing framing.
    if expected_shape == "yes_no":
        has_positive = False
        has_exact_zero = False
        if bundle.result_type in {"AggregateResult", "ScalarResult"}:
            if (
                not bundle.has_null_numeric_value
                and isinstance(bundle.scalar_display, (int, float))
                and not isinstance(bundle.scalar_display, bool)
            ):
                if bundle.scalar_display > 0:
                    has_positive = True
                elif not is_incomplete:
                    has_exact_zero = True
        elif bundle.items:
            has_positive = True

        if has_positive and _OPENS_NO_RE.match(joined):
            out.append(_issue(
                "yes_no_polarity_contradiction",
                "core",
                "Answer began with 'No' despite positive matching factual evidence.",
            ))
        elif has_exact_zero and _OPENS_YES_RE.match(joined):
            out.append(_issue(
                "yes_no_polarity_contradiction",
                "core",
                "Answer began with 'Yes' despite zero matching factual evidence.",
            ))
        elif not (_YES_CUE_RE.search(joined) or _NO_CUE_RE.search(joined) or _INCONCLUSIVE_CUE_RE.search(joined)):
            out.append(_issue(
                "missing_yes_no_framing",
                "core",
                "Answer to a yes/no request omitted explicit affirmative, negative, or inconclusive framing.",
            ))

    # 2. table contract: grouped/ranked multi-row answers should use structured rows, not one run-on paragraph.
    if (
        expected_shape == "table"
        and len(bundle.items) >= 3
        and (bundle.result_type in {"GroupedResult", "RankedResult"} or bool(getattr(plan_summary, "group_by", ())))
    ):
        has_table_pipes = "|" in joined and joined.count("|") >= 4
        has_multi_lines = joined.count("\n") >= 2
        if not (has_table_pipes or has_multi_lines):
            out.append(_issue(
                "missing_table_format",
                "core",
                "Answer to a table request collapsed multiple grouped/ranked rows into a single prose block.",
            ))

    # 3. include_related_faculty attribution contract: when approved_faculty_names exist in evidence,
    #    ensure at least one requested faculty name appears in the generated answer.
    if getattr(plan_summary, "include_related_faculty", False):
        expected_names: list[str] = []
        for it in bundle.items:
            if isinstance(it, dict):
                names = it.get("approved_faculty_names")
                if isinstance(names, list):
                    for n in names:
                        if isinstance(n, str) and n.strip():
                            expected_names.append(n.strip())
        if expected_names:
            joined_low = joined.lower()
            matched_any = False
            for name in expected_names:
                if name.lower() in joined_low:
                    matched_any = True
                    break
                toks = [t for t in re.sub(r"[^a-zA-Z0-9\s]", " ", name).split() if len(t) >= 3]
                if toks and re.search(rf"\b{re.escape(toks[-1])}\b", joined_low, re.IGNORECASE):
                    matched_any = True
                    break
            if not matched_any:
                out.append(_issue(
                    "missing_requested_attribution",
                    "core",
                    "Requested faculty attribution was omitted despite approved faculty names existing in evidence.",
                ))

    # 4. Comparison fulfilment: both numeric operands must appear in the answer.
    if (
        (expected_shape == "comparison" or bundle.result_type == "ComparisonResult")
        and isinstance(bundle.comparison, dict)
    ):
        left_v = bundle.comparison.get("left")
        right_v = bundle.comparison.get("right")
        if (
            isinstance(left_v, (int, float))
            and not isinstance(left_v, bool)
            and isinstance(right_v, (int, float))
            and not isinstance(right_v, bool)
        ):
            masked = _TAG_RE.sub(" ", _mask_quotes(joined, bundle.quoted_literals))
            found_vals: list[float] = []
            for nm in _NUMBER_RE.finditer(masked):
                try:
                    found_vals.append(float(nm.group(1).replace(",", "")))
                except ValueError:
                    continue
            has_left = any(_number_matches_allowed(fv, False, {float(left_v)}) for fv in found_vals)
            has_right = any(_number_matches_allowed(fv, False, {float(right_v)}) for fv in found_vals)
            if not (has_left and has_right):
                out.append(_issue(
                    "missing_comparison_operand",
                    "core",
                    "Comparison answer did not include both authoritative operand values.",
                ))

    # 5. Ranking tie disclosure: when 2+ items tie at rank 1, ensure all tied top names appear.
    if bundle.result_type == "RankedResult" and len(bundle.items) >= 2:
        top_tied = [it for it in bundle.items if isinstance(it, dict) and it.get("rank") == 1]
        if len(top_tied) >= 2:
            joined_low = joined.lower()
            missing_tied: list[str] = []
            for it in top_tied:
                lbl = (
                    it.get("FacultyProfile.full_name")
                    or it.get("full_name")
                    or it.get("Publication.title")
                    or it.get("title")
                    or ""
                )
                lbl_s = str(lbl).strip()
                if not lbl_s:
                    continue
                if lbl_s.lower() in joined_low:
                    continue
                toks = [t for t in re.sub(r"[^a-zA-Z0-9\s]", " ", lbl_s).split() if len(t) >= 3]
                if toks and re.search(rf"\b{re.escape(toks[-1])}\b", joined_low, re.IGNORECASE):
                    continue
                missing_tied.append(lbl_s)
            if missing_tied:
                out.append(_issue(
                    "missing_tied_rank_entity",
                    "core",
                    f"Ranking answer omitted tied rank-1 entity/entities: {', '.join(missing_tied[:4])}.",
                ))

    # 6. Result entity-type fulfilment: never accept a different entity type (e.g. PublicationAuthor
    #    or FacultyProfile) as a successful answer when target_entity was Publication/FacultyProfile/Department.
    target_ent = getattr(plan_summary, "target_entity", None)
    intent_val = getattr(plan_summary, "intent", None)
    if (
        target_ent in {"Publication", "FacultyProfile", "Department"}
        and intent_val in {"list", "lookup"}
        and bundle.has_factual_data
        and bundle.result_type in {"RecordSet", "EntitySet", "RelationshipSet"}
        and bundle.entity_name
        and bundle.entity_name != target_ent
    ):
        out.append(_issue(
            "wrong_result_entity_type",
            "core",
            f"Requested '{target_ent}' records, but evidence returned '{bundle.entity_name}'.",
        ))

    # 7. Multi-entity 'all' (intersection) fulfilment: when required faculty names exist in
    #    evidence's approved_faculty_names and include_related_faculty is set, ensure each appears.
    if (
        getattr(plan_summary, "entity_logic", None) == "all"
        and getattr(plan_summary, "include_related_faculty", False)
        and getattr(plan_summary, "required_entities", ())
    ):
        evidence_facs_low: set[str] = set()
        for it in bundle.items:
            if isinstance(it, dict):
                for fn in (it.get("approved_faculty_names") or []):
                    if isinstance(fn, str) and fn.strip():
                        evidence_facs_low.add(fn.strip().lower())
        if evidence_facs_low:
            joined_low = joined.lower()
            missing_req: list[str] = []
            for req in plan_summary.required_entities:
                req_s = str(req).strip()
                if not req_s or req_s.lower() not in evidence_facs_low:
                    continue
                if req_s.lower() in joined_low:
                    continue
                toks = [t for t in re.sub(r"[^a-zA-Z0-9\s]", " ", req_s).split() if len(t) >= 3]
                if toks and re.search(rf"\b{re.escape(toks[-1])}\b", joined_low, re.IGNORECASE):
                    continue
                missing_req.append(req_s)
            if missing_req:
                out.append(_issue(
                    "missing_required_entity",
                    "core",
                    f"Multi-entity intersection answer omitted required faculty name(s): {', '.join(missing_req[:4])}.",
                ))
    return out


def verify_generated_answer(
    *,
    raw_output: dict[str, Any] | None,
    bundle: EvidenceBundle,
    ask_body: dict[str, Any],
    plan_summary: Any | None = None,
) -> VerificationResult:
    """Deterministically verify structured LLM answer segments against typed factual evidence."""
    if not bundle.has_factual_data:
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle, plan_summary=plan_summary),
            verification_status="not_applicable",
            issues=[],
        )

    if not isinstance(raw_output, dict):
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle, plan_summary=plan_summary),
            verification_status="fallback_deterministic",
            issues=[_issue("malformed_answer", "core", "Generated answer payload was missing or invalid.")],
        )

    raw_segments = raw_output.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle, plan_summary=plan_summary),
            verification_status="fallback_deterministic",
            issues=[_issue("empty_segments", "core", "Generated answer contained no structured segments.")],
        )

    issues: list[dict[str, Any]] = []
    has_core_failure = False
    verified_texts: list[str] = []
    verified_segment_texts: list[str] = []
    valid_tags = set(bundle.citation_map.keys())
    summary_nums = _bundle_summary_numbers(bundle)

    for idx, seg in enumerate(raw_segments[:12]):
        if not isinstance(seg, dict):
            issues.append(_issue("invalid_segment", "peripheral", "Skipped non-object answer segment.", idx))
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        list_tags = [str(t).strip().strip("[]") for t in (seg.get("citations") or []) if isinstance(t, str)]
        cleaned, seg_issues, seg_core_fail = _verify_segment_unit(
            text=text,
            list_tags=list_tags,
            idx=idx,
            bundle=bundle,
            valid_tags=valid_tags,
            summary_nums=summary_nums,
            is_limitation=False,
        )
        issues.extend(seg_issues)
        if seg_core_fail:
            has_core_failure = True
            break
        if cleaned:
            verified_texts.append(cleaned)
            verified_segment_texts.append(cleaned)

    # AggregateResult / ScalarResult must communicate the actual numeric scalar value
    # (never accept vague substitutes like "at least one paper" for scalar_value=15).
    if (
        not has_core_failure
        and bundle.result_type in {"AggregateResult", "ScalarResult"}
        and not bundle.has_null_numeric_value
        and isinstance(bundle.scalar_display, (int, float))
        and not isinstance(bundle.scalar_display, bool)
    ):
        scalar_num = float(bundle.scalar_display)
        seg_joined = " ".join(verified_segment_texts)
        seg_masked = _TAG_RE.sub(" ", _mask_quotes(seg_joined, bundle.quoted_literals))
        has_exact_scalar = False
        for nm in _NUMBER_RE.finditer(seg_masked):
            try:
                nv = float(nm.group(1).replace(",", ""))
            except ValueError:
                continue
            if _number_matches_allowed(nv, nm.group(2) == "%", {scalar_num}):
                has_exact_scalar = True
                break
        if not has_exact_scalar:
            is_lb = bool(bundle.flags.get("total_count_is_lower_bound"))
            has_vague_sub = bool(_VAGUE_SCALAR_SUB_RE.search(seg_masked))
            # For exact aggregates/scalars, always require the numeric value.
            # For lower-bound aggregates, reject vague substitutes ("at least one paper")
            # while still allowing pure completeness/uncertainty disclosures (e.g. "not an exact count").
            if not is_lb or has_vague_sub:
                issues.append(_issue(
                    "missing_scalar_value",
                    "core",
                    f"Aggregate/scalar answer omitted the required evidence value ({bundle.scalar_display}).",
                ))
                has_core_failure = True

    lim_note = raw_output.get("limitations_note")
    if not has_core_failure and isinstance(lim_note, str) and lim_note.strip():
        lim_clean, lim_issues, lim_core_fail = _verify_segment_unit(
            text=lim_note.strip(),
            list_tags=[],
            idx=len(raw_segments[:12]),
            bundle=bundle,
            valid_tags=valid_tags,
            summary_nums=summary_nums,
            is_limitation=True,
        )
        issues.extend(lim_issues)
        if lim_core_fail:
            has_core_failure = True
        elif lim_clean:
            verified_texts.append(lim_clean)

    joined = " ".join(verified_texts).strip()
    if not has_core_failure and len(joined.split()) >= 3 and plan_summary is not None:
        task_issues = _check_task_fulfillment(joined, bundle, plan_summary)
        if task_issues:
            issues.extend(task_issues)
            if any(i.get("severity") == "core" for i in task_issues):
                has_core_failure = True

    if has_core_failure or len(joined.split()) < 3:
        if not has_core_failure and len(joined.split()) < 3:
            issues.append(_issue("incoherent_after_strip", "core", "Answer was empty or incoherent after removing invalid content."))
        return VerificationResult(
            answer=build_deterministic_answer(ask_body, bundle, plan_summary=plan_summary),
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
