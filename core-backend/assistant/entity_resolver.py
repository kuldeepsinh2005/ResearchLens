"""Confidence-gated entity resolution for allowlisted ResearchLens entities (QA-3).

Supports all 6 QA-2 ResolutionOutcome values:
  EXACT, NORMALIZED, HIGH_CONFIDENCE, AMBIGUOUS, SUGGESTED, NOT_FOUND.

Enforces public visibility in DB querysets, strips honorific prefixes and conversational
suffixes, applies explicit top-1 vs. top-2 ambiguity margins, and never silently selects
an uncertain or typo candidate.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any
import uuid

from django.contrib.postgres.search import SearchQuery, SearchVector
from django.db import DatabaseError, connection, transaction
from django.db.models import Q
from rest_framework.exceptions import ValidationError as DrfValidationError

from departments.models import Department
from faculty.identifiers import normalize_openalex_id, normalize_orcid
from publications.author_matching import author_names_match_for_slot, normalize_person_name
from publications.models import PublicationAuthor
from publications.retrieval import get_active_public_faculty_queryset
from publications.services import get_public_publications_queryset, normalize_doi, normalize_title

from assistant.registries import get_entity
from assistant.types import CallerScope, ResolutionOutcome

from .runtime_types import (
    ResolutionCandidate,
    ResolutionResultData,
    RuntimeContractError,
    TrustedResolutionBinding,
)

# Explicit, documented similarity and ambiguity-margin thresholds.
HIGH_CONFIDENCE_MIN_SCORE: float = 0.88
HIGH_CONFIDENCE_MIN_MARGIN: float = 0.08
SUGGESTED_MIN_SCORE: float = 0.65
MAX_CANDIDATES: int = 10
PUBLICATION_CANDIDATE_BUDGET: int = 200

_POSSESSIVE_SUFFIX_RE = re.compile(r"['’]s\b", re.IGNORECASE)
_CONVERSATIONAL_SUFFIX_RE = re.compile(
    r"(?:\s+(?:sir|ma['’]?am|madam|ji|mr|mrs|ms|miss|dr|prof|professor|shri|smt|er)\.?)+\s*$",
    re.IGNORECASE,
)


def _strip_conversational_suffix(text: str) -> str:
    cleaned = " ".join((text or "").split()).strip()
    # Iteratively strip trailing possessives ('s) and informal/formal honorific suffixes
    # in any order (e.g. "Brijesh Sir's" -> "Brijesh", "Dr. Mehta's" -> "Dr. Mehta").
    while cleaned:
        updated = _POSSESSIVE_SUFFIX_RE.sub("", cleaned).strip()
        updated = _CONVERSATIONAL_SUFFIX_RE.sub("", updated).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def normalize_faculty_query(raw: str | None) -> str:
    """Strip conversational suffixes, possessives, and honorifics via normalize_person_name()."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    without_suffix = _strip_conversational_suffix(raw)
    return normalize_person_name(without_suffix)


def _parse_uuid_or_none(raw: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(raw.strip())
    except (ValueError, AttributeError):
        return None


def _public_department_qs():
    return Department.objects.filter(is_active=True).order_by("code", "id")


def _public_author_qs():
    public_pub_ids = get_public_publications_queryset().values("id")
    return (
        PublicationAuthor.objects.select_related("publication")
        .filter(publication_id__in=public_pub_ids)
        .order_by("author_name", "author_position", "id")
    )


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _token_surname_hit(norm_query: str, norm_target: str) -> bool:
    """Return True if query matches surname token or first/last initial variant."""
    qt = norm_query.split()
    tt = norm_target.split()
    if not qt or not tt:
        return False
    if len(qt) == 1:
        return qt[0] == tt[-1] or qt[0] == tt[0]
    if qt[-1] == tt[-1] and (qt[0] == tt[0] or (len(qt[0]) == 1 and tt[0].startswith(qt[0]))):
        return True
    return False


def _finalize_scored_candidates(
    entity_name: str,
    raw_query: str,
    exact_hits: list[ResolutionCandidate],
    normalized_hits: list[ResolutionCandidate],
    scored_hits: list[ResolutionCandidate],
    *,
    single_token_query: bool = False,
) -> ResolutionResultData:
    if len(exact_hits) == 1:
        c = exact_hits[0]
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.EXACT,
            resolved_id=c.record_id,
            candidates=(c,),
            match_evidence=(c.match_reason,),
        )
    if len(exact_hits) > 1:
        ordered = tuple(sorted(exact_hits, key=lambda x: (x.display_label, x.record_id))[:MAX_CANDIDATES])
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=ordered,
            match_evidence=(f"Multiple exact matches ({len(exact_hits)}) found.",),
        )

    if len(normalized_hits) == 1:
        c = normalized_hits[0]
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.NORMALIZED,
            resolved_id=c.record_id,
            candidates=(c,),
            match_evidence=(c.match_reason,),
        )
    if len(normalized_hits) > 1:
        ordered = tuple(sorted(normalized_hits, key=lambda x: (x.display_label, x.record_id))[:MAX_CANDIDATES])
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=ordered,
            match_evidence=(f"Multiple normalized matches ({len(normalized_hits)}) found.",),
        )

    ranked = sorted(scored_hits, key=lambda x: (-round(x.score, 6), x.display_label, x.record_id))
    # Deduplicate by record_id keeping best score
    deduped: list[ResolutionCandidate] = []
    seen: set[str] = set()
    for item in ranked:
        if item.record_id not in seen:
            seen.add(item.record_id)
            deduped.append(item)

    if not deduped:
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.NOT_FOUND,
            resolved_id=None,
            candidates=(),
            match_evidence=("No publicly visible candidate matched the query.",),
        )

    top1 = deduped[0]
    top2 = deduped[1] if len(deduped) > 1 else None
    margin = (top1.score - top2.score) if top2 is not None else 1.0

    # Multiple strong candidates (or single-token surname ambiguity) -> AMBIGUOUS
    strong_candidates = [c for c in deduped if c.score >= HIGH_CONFIDENCE_MIN_SCORE]
    if len(strong_candidates) > 1:
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=tuple(strong_candidates[:MAX_CANDIDATES]),
            match_evidence=(f"Multiple high-scoring candidates ({len(strong_candidates)}); explicit selection required.",),
        )

    if top1.score >= HIGH_CONFIDENCE_MIN_SCORE and margin >= HIGH_CONFIDENCE_MIN_MARGIN and not single_token_query:
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.HIGH_CONFIDENCE,
            resolved_id=top1.record_id,
            candidates=(top1,),
            match_evidence=(f"{top1.match_reason} (score={top1.score:.3f}, margin={margin:.3f}).",),
        )

    # Single-token surname/first-name hit(s) without full name -> AMBIGUOUS (if >= 2) or SUGGESTED (if 1)
    if single_token_query and len(deduped) > 1:
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=tuple(deduped[:MAX_CANDIDATES]),
            match_evidence=("Single-token query matched multiple candidates.",),
        )

    if top1.score >= HIGH_CONFIDENCE_MIN_SCORE and top2 is not None and margin < HIGH_CONFIDENCE_MIN_MARGIN:
        return ResolutionResultData(
            entity_name=entity_name,
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=tuple(deduped[:MAX_CANDIDATES]),
            match_evidence=(
                f"Top candidates within ambiguity margin ({margin:.3f} < {HIGH_CONFIDENCE_MIN_MARGIN:.2f}).",
            ),
        )

    return ResolutionResultData(
        entity_name=entity_name,
        query=raw_query,
        outcome=ResolutionOutcome.SUGGESTED,
        resolved_id=None,
        candidates=tuple(deduped[:MAX_CANDIDATES]),
        match_evidence=("Lower-confidence candidate(s) returned as suggestions only; never silently selected.",),
    )


def _resolve_department(raw_query: str) -> ResolutionResultData:
    qs = _public_department_qs()
    parsed_uuid = _parse_uuid_or_none(raw_query)
    if parsed_uuid is not None:
        row = qs.filter(id=parsed_uuid).first()
        if row is not None:
            cand = ResolutionCandidate(
                "Department",
                str(row.id),
                f"{row.code} — {row.name}",
                1.0,
                "exact_uuid",
                {"code": row.code, "name": row.name},
            )
            return _finalize_scored_candidates("Department", raw_query, [cand], [], [])
        return ResolutionResultData("Department", raw_query, ResolutionOutcome.NOT_FOUND, None, (), ("UUID not found among active departments.",))

    cleaned = " ".join(raw_query.split()).strip()
    norm_q = cleaned.lower()
    exact: list[ResolutionCandidate] = []
    normalized: list[ResolutionCandidate] = []
    scored: list[ResolutionCandidate] = []

    for dept in qs:
        label = f"{dept.code} — {dept.name}"
        extra = {"code": dept.code, "name": dept.name}
        if dept.code.lower() == norm_q or dept.name.lower() == norm_q:
            exact.append(ResolutionCandidate("Department", str(dept.id), label, 1.0, "exact_code_or_name", extra))
            continue
        norm_name = " ".join(re.sub(r"[^\w\s]", " ", dept.name.lower()).split())
        norm_q_alpha = " ".join(re.sub(r"[^\w\s]", " ", norm_q).split())
        if norm_q_alpha and (norm_name == norm_q_alpha or dept.code.lower() == norm_q_alpha):
            normalized.append(ResolutionCandidate("Department", str(dept.id), label, 1.0, "normalized_name", extra))
            continue
        sim = max(_similarity(norm_q_alpha, norm_name), _similarity(norm_q_alpha, dept.code.lower()))
        if sim >= SUGGESTED_MIN_SCORE:
            scored.append(
                ResolutionCandidate(
                    "Department",
                    str(dept.id),
                    label,
                    min(sim, HIGH_CONFIDENCE_MIN_SCORE - 0.01),
                    "fuzzy_department",
                    extra,
                )
            )

    return _finalize_scored_candidates("Department", raw_query, exact, normalized, scored)


def _safe_normalize_orcid(raw: str) -> str | None:
    try:
        return normalize_orcid(raw)
    except (DrfValidationError, ValueError):
        return None


def _safe_normalize_openalex_id(raw: str) -> str | None:
    try:
        return normalize_openalex_id(raw)
    except (DrfValidationError, ValueError):
        return None


def _resolve_faculty(raw_query: str) -> ResolutionResultData:
    qs = get_active_public_faculty_queryset()
    parsed_uuid = _parse_uuid_or_none(raw_query)
    if parsed_uuid is not None:
        row = qs.filter(id=parsed_uuid).first()
        if row is not None:
            cand = ResolutionCandidate(
                "FacultyProfile",
                str(row.id),
                row.full_name,
                1.0,
                "exact_uuid",
                {"department_code": row.department.code, "designation": row.designation},
            )
            return _finalize_scored_candidates("FacultyProfile", raw_query, [cand], [], [])
        return ResolutionResultData("FacultyProfile", raw_query, ResolutionOutcome.NOT_FOUND, None, (), ("UUID not found among active public faculty.",))

    cleaned = " ".join(raw_query.split()).strip()
    norm_orcid = _safe_normalize_orcid(cleaned)
    norm_openalex = _safe_normalize_openalex_id(cleaned)
    norm_q = normalize_faculty_query(cleaned)
    q_tokens = norm_q.split()
    single_token = len(q_tokens) == 1
    first_initial_only = len(q_tokens) >= 2 and len(q_tokens[0]) <= 1

    exact: list[ResolutionCandidate] = []
    normalized: list[ResolutionCandidate] = []
    scored: list[ResolutionCandidate] = []
    unique_token_hits: list[ResolutionCandidate] = []

    for prof in qs:
        extra = {"department_code": prof.department.code, "designation": prof.designation}
        if (
            (prof.orcid and norm_orcid and prof.orcid.lower() == norm_orcid.lower())
            or (prof.scholar_id and prof.scholar_id.strip().lower() == cleaned.lower())
            or (prof.openalex_id and norm_openalex and prof.openalex_id.lower() == norm_openalex.lower())
            or prof.full_name.strip().lower() == cleaned.lower()
        ):
            exact.append(ResolutionCandidate("FacultyProfile", str(prof.id), prof.full_name, 1.0, "exact_name_or_identifier", extra))
            continue

        norm_name = normalize_person_name(prof.full_name)
        if norm_q and norm_name == norm_q:
            normalized.append(ResolutionCandidate("FacultyProfile", str(prof.id), prof.full_name, 1.0, "normalized_person_name", extra))
            continue

        if single_token and norm_q:
            name_tokens = norm_name.split()
            if name_tokens and (norm_q == name_tokens[0] or norm_q == name_tokens[-1]):
                unique_token_hits.append(
                    ResolutionCandidate("FacultyProfile", str(prof.id), prof.full_name, 0.92, "unique_token_match", extra)
                )

        if norm_q and not single_token and author_names_match_for_slot(norm_q, norm_name):
            # Initial-only queries (e.g. 'A. Patel' against stored 'Dr. A. K. Patel') must NOT
            # reach HIGH_CONFIDENCE even when author_names_match_for_slot() returns True.
            score = (HIGH_CONFIDENCE_MIN_SCORE - 0.01) if first_initial_only else 0.93
            reason = "initial_only_slot_variant" if first_initial_only else "initial_or_middle_variant"
            scored.append(ResolutionCandidate("FacultyProfile", str(prof.id), prof.full_name, score, reason, extra))
            continue

        if norm_q and _token_surname_hit(norm_q, norm_name):
            if first_initial_only:
                # Initial-only queries (e.g. 'A. Patel') must NOT auto-resolve to HIGH_CONFIDENCE.
                sim = min(max(_similarity(norm_q, norm_name), 0.82), HIGH_CONFIDENCE_MIN_SCORE - 0.01)
            else:
                sim = max(_similarity(norm_q, norm_name), 0.78 if single_token else 0.89)
            scored.append(ResolutionCandidate("FacultyProfile", str(prof.id), prof.full_name, sim, "surname_or_initial_token_match", extra))
            continue

        sim = _similarity(norm_q, norm_name)
        if sim >= SUGGESTED_MIN_SCORE:
            # Typo/fuzzy matches are always SUGGESTED only — never silently resolved as HIGH_CONFIDENCE.
            scored.append(
                ResolutionCandidate(
                    "FacultyProfile",
                    str(prof.id),
                    prof.full_name,
                    min(sim, HIGH_CONFIDENCE_MIN_SCORE - 0.01),
                    "fuzzy_person_name",
                    extra,
                )
            )

    # Resolve a single-token exact first/last name ONLY when strictly 1 active public
    # faculty member matches that token (shared surnames like Shah/Patel/Pandya stay AMBIGUOUS).
    if single_token and not exact and not normalized and len(unique_token_hits) == 1:
        only = unique_token_hits[0]
        return ResolutionResultData(
            entity_name="FacultyProfile",
            query=raw_query,
            outcome=ResolutionOutcome.HIGH_CONFIDENCE,
            resolved_id=only.record_id,
            candidates=(only,),
            match_evidence=(
                f"unique_token_match: exactly 1 active public faculty member matches token '{norm_q}'.",
            ),
        )

    return _finalize_scored_candidates(
        "FacultyProfile",
        raw_query,
        exact,
        normalized,
        scored,
        single_token_query=single_token,
    )


def _resolve_publication(raw_query: str) -> ResolutionResultData:
    qs = get_public_publications_queryset()
    parsed_uuid = _parse_uuid_or_none(raw_query)
    if parsed_uuid is not None:
        row = qs.filter(id=parsed_uuid).first()
        if row is not None:
            cand = ResolutionCandidate(
                "Publication",
                str(row.id),
                row.title,
                1.0,
                "exact_uuid",
                {"publication_year": row.publication_year, "doi": row.doi, "venue_name": row.venue_name},
            )
            return _finalize_scored_candidates("Publication", raw_query, [cand], [], [])
        return ResolutionResultData("Publication", raw_query, ResolutionOutcome.NOT_FOUND, None, (), ("UUID not found among public publications.",))

    cleaned = " ".join(raw_query.split()).strip()
    norm_doi = normalize_doi(cleaned)
    norm_q_title = normalize_title(cleaned)

    def _pub_extra(p: Any) -> dict[str, Any]:
        return {"publication_year": p.publication_year, "doi": p.doi, "venue_name": p.venue_name}

    # 1. Fast exact normalized DOI lookup
    if norm_doi and ("10." in norm_doi):
        doi_rows = list(qs.filter(normalized_doi=norm_doi)[:MAX_CANDIDATES])
        if doi_rows:
            cands = [
                ResolutionCandidate("Publication", str(p.id), p.title, 1.0, "exact_normalized_doi", _pub_extra(p))
                for p in doi_rows
            ]
            return _finalize_scored_candidates("Publication", raw_query, cands, [], [])

    # 2. Fast indexed exact / normalized full-title lookup before candidate retrieval
    if cleaned or norm_q_title:
        eq_q = Q(title__iexact=cleaned)
        if norm_q_title:
            eq_q |= Q(normalized_title=norm_q_title)
        eq_rows = list(
            qs.filter(eq_q).only("id", "title", "normalized_title", "publication_year", "doi", "venue_name")[: MAX_CANDIDATES + 1]
        )
        if eq_rows:
            exact_hits: list[ResolutionCandidate] = []
            norm_hits: list[ResolutionCandidate] = []
            for p in eq_rows[:MAX_CANDIDATES]:
                if p.title.strip().lower() == cleaned.lower():
                    exact_hits.append(ResolutionCandidate("Publication", str(p.id), p.title, 1.0, "exact_title", _pub_extra(p)))
                elif norm_q_title and p.normalized_title == norm_q_title:
                    norm_hits.append(ResolutionCandidate("Publication", str(p.id), p.title, 1.0, "normalized_title", _pub_extra(p)))
            if exact_hits or norm_hits:
                if len(eq_rows) > MAX_CANDIDATES:
                    return ResolutionResultData(
                        entity_name="Publication",
                        query=raw_query,
                        outcome=ResolutionOutcome.AMBIGUOUS,
                        resolved_id=None,
                        candidates=tuple((exact_hits + norm_hits)[:MAX_CANDIDATES]),
                        match_evidence=("Multiple exact or normalized publication title matches found.",),
                    )
                return _finalize_scored_candidates("Publication", raw_query, exact_hits, norm_hits, [])

    if not norm_q_title:
        return ResolutionResultData(
            entity_name="Publication",
            query=raw_query,
            outcome=ResolutionOutcome.NOT_FOUND,
            resolved_id=None,
            candidates=(),
            match_evidence=("No searchable publication title text provided.",),
        )

    # 3. Bounded SQL candidate retrieval (PostgreSQL GIN FTS -> icontains -> token -> typo anchor).
    #    Avoids loading the entire corpus into Python while keeping public visibility enforced.
    budget = PUBLICATION_CANDIDATE_BUDGET
    only_fields = ("id", "title", "normalized_title", "publication_year", "doi", "venue_name")
    q_tokens = [tok for tok in norm_q_title.split() if len(tok) >= 2]
    sig_tokens = [tok for tok in norm_q_title.split() if len(tok) >= 3]
    rows: list[Any] = []
    retrieval_stage = "none"

    # 3a. PostgreSQL FTS over existing GIN index `idx_pub_norm_title_fts` (config='simple')
    if connection.vendor == "postgresql" and norm_q_title:
        try:
            sv = SearchVector("normalized_title", config="simple")
            sq = SearchQuery(norm_q_title, config="simple", search_type="plain")
            with transaction.atomic():
                rows = list(qs.annotate(_title_sv=sv).filter(_title_sv=sq).only(*only_fields)[: budget + 1])
            if rows:
                retrieval_stage = "fts"
        except DatabaseError:
            rows = []

    # 3b. Bounded substring fallback on normalized_title
    if not rows and norm_q_title:
        try:
            with transaction.atomic():
                rows = list(qs.filter(normalized_title__icontains=norm_q_title).only(*only_fields)[: budget + 1])
            if rows:
                retrieval_stage = "phrase_icontains"
        except DatabaseError:
            rows = []

    # 3c. Bounded token fallback (all significant tokens first, then any significant token)
    if not rows and sig_tokens:
        try:
            and_q = Q()
            for tok in sig_tokens[:8]:
                and_q &= Q(normalized_title__icontains=tok)
            with transaction.atomic():
                rows = list(qs.filter(and_q).only(*only_fields)[: budget + 1])
            if rows:
                retrieval_stage = "token_and"
            else:
                or_q = Q()
                for tok in sig_tokens[:8]:
                    or_q |= Q(normalized_title__icontains=tok)
                with transaction.atomic():
                    rows = list(qs.filter(or_q).only(*only_fields)[: budget + 1])
                if rows:
                    retrieval_stage = "token_or"
        except DatabaseError:
            rows = []

    # 3d. Bounded 3-char prefix/suffix anchor fallback strictly for typos when lexical stages returned 0 rows
    if not rows and sig_tokens:
        try:
            anchor_q = Q()
            for tok in sig_tokens[:6]:
                anchor_q |= (
                    Q(normalized_title__istartswith=tok[:3])
                    | Q(normalized_title__icontains=f" {tok[:3]}")
                    | Q(normalized_title__iendswith=tok[-3:])
                    | Q(normalized_title__icontains=f"{tok[-3:]} ")
                )
            with transaction.atomic():
                rows = list(qs.filter(anchor_q).only(*only_fields)[: budget + 1])
            if rows:
                retrieval_stage = "typo_anchor"
        except DatabaseError:
            rows = []

    truncated = len(rows) > budget
    if truncated:
        rows = rows[:budget]

    exact: list[ResolutionCandidate] = []
    normalized: list[ResolutionCandidate] = []
    phrase_hits: list[ResolutionCandidate] = []
    scored: list[ResolutionCandidate] = []
    phrase_re = re.compile(rf"(?<![a-z0-9]){re.escape(norm_q_title)}(?![a-z0-9])") if len(q_tokens) >= 2 else None

    for pub in rows:
        extra = _pub_extra(pub)
        if pub.title.strip().lower() == cleaned.lower():
            exact.append(ResolutionCandidate("Publication", str(pub.id), pub.title, 1.0, "exact_title", extra))
            continue
        if pub.normalized_title == norm_q_title:
            normalized.append(ResolutionCandidate("Publication", str(pub.id), pub.title, 1.0, "normalized_title", extra))
            continue

        is_phrase_hit = bool(phrase_re and phrase_re.search(pub.normalized_title or ""))
        sim = _similarity(norm_q_title, pub.normalized_title)
        if is_phrase_hit:
            phrase_hits.append(
                ResolutionCandidate(
                    "Publication",
                    str(pub.id),
                    pub.title,
                    min(max(sim, 0.78), HIGH_CONFIDENCE_MIN_SCORE - 0.01),
                    "partial_title_match",
                    extra,
                )
            )
            continue

        if sim >= SUGGESTED_MIN_SCORE:
            scored.append(
                ResolutionCandidate(
                    "Publication",
                    str(pub.id),
                    pub.title,
                    min(sim, HIGH_CONFIDENCE_MIN_SCORE - 0.01),
                    "fuzzy_title",
                    extra,
                )
            )
        elif retrieval_stage in {"fts", "token_and"} and len(q_tokens) >= 2:
            # All query tokens matched in SQL (reordered fragment) -> keep as SUGGESTED only.
            token_overlap = len(set(q_tokens) & set((pub.normalized_title or "").split())) / max(len(set(q_tokens)), 1)
            if token_overlap >= 0.75:
                scored.append(
                    ResolutionCandidate(
                        "Publication",
                        str(pub.id),
                        pub.title,
                        min(max(sim, 0.70), HIGH_CONFIDENCE_MIN_SCORE - 0.01),
                        "partial_token_match",
                        extra,
                    )
                )

    # Clear unique partial-title phrase (>= 3 tokens, single candidate in non-truncated retrieval)
    # resolves to HIGH_CONFIDENCE; shorter generic fragments (1-2 tokens) or multiple hits stay
    # SUGGESTED / AMBIGUOUS and are NEVER silently auto-selected.
    if (
        not truncated
        and not exact
        and not normalized
        and len(phrase_hits) == 1
        and len(scored) == 0
        and len(q_tokens) >= 3
    ):
        only = phrase_hits[0]
        promoted = ResolutionCandidate(
            only.entity_name,
            only.record_id,
            only.display_label,
            0.89,
            "unique_partial_title_phrase",
            only.extra,
        )
        return ResolutionResultData(
            entity_name="Publication",
            query=raw_query,
            outcome=ResolutionOutcome.HIGH_CONFIDENCE,
            resolved_id=promoted.record_id,
            candidates=(promoted,),
            match_evidence=(
                f"unique_partial_title_phrase via bounded {retrieval_stage} retrieval ({len(q_tokens)} tokens matched exactly 1 public publication).",
            ),
        )

    combined_scored = phrase_hits + scored
    if truncated and not exact and not normalized:
        ordered = tuple(sorted(combined_scored, key=lambda x: (-round(x.score, 6), x.display_label, x.record_id))[:MAX_CANDIDATES])
        evidence_msg = (
            f"Candidate population exceeded resolution budget ({budget}); result is truncated and not auto-resolved."
            if ordered
            else f"Bounded resolution budget ({budget}) exceeded with no qualifying candidates scored; NOT_FOUND is not definitive."
        )
        return ResolutionResultData(
            entity_name="Publication",
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS if len(ordered) > 1 else (ResolutionOutcome.SUGGESTED if ordered else ResolutionOutcome.NOT_FOUND),
            resolved_id=None,
            candidates=ordered,
            match_evidence=(evidence_msg,),
        )

    # Two or more contiguous phrase hits must remain strictly AMBIGUOUS (never auto-selected).
    if not exact and not normalized and len(phrase_hits) > 1:
        ordered = tuple(sorted(phrase_hits + scored, key=lambda x: (-round(x.score, 6), x.display_label, x.record_id))[:MAX_CANDIDATES])
        return ResolutionResultData(
            entity_name="Publication",
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=ordered,
            match_evidence=(f"Partial title fragment matched multiple public publications ({len(phrase_hits)}); explicit selection required.",),
        )

    res = _finalize_scored_candidates("Publication", raw_query, exact, normalized, combined_scored)
    if truncated and res.outcome in {ResolutionOutcome.EXACT, ResolutionOutcome.NORMALIZED}:
        return ResolutionResultData(
            entity_name="Publication",
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=res.candidates,
            match_evidence=(f"Candidate population exceeded resolution budget ({budget}); uniqueness cannot be guaranteed.",),
        )
    return res


def _resolve_publication_author(raw_query: str) -> ResolutionResultData:
    qs = _public_author_qs()

    def _safe_author_extra(row: PublicationAuthor) -> dict[str, Any]:
        # Public candidate metadata must NEVER expose faculty FK existence or moderation state.
        return {
            "publication_id": str(row.publication_id),
            "author_position": row.author_position,
        }

    parsed_uuid = _parse_uuid_or_none(raw_query)
    if parsed_uuid is not None:
        row = qs.filter(id=parsed_uuid).first()
        if row is not None:
            cand = ResolutionCandidate(
                "PublicationAuthor",
                str(row.id),
                row.author_name,
                1.0,
                "exact_uuid",
                _safe_author_extra(row),
            )
            return _finalize_scored_candidates("PublicationAuthor", raw_query, [cand], [], [])
        return ResolutionResultData("PublicationAuthor", raw_query, ResolutionOutcome.NOT_FOUND, None, (), ("UUID not found among public publication authors.",))

    norm_q = normalize_faculty_query(raw_query)
    q_tokens = [tok for tok in norm_q.split() if len(tok) >= 2]
    single_token = len(norm_q.split()) == 1
    first_initial_only = len(norm_q.split()) >= 2 and len(norm_q.split()[0]) <= 1

    # Primary bounded SQL substring pre-filter (avoids skipping R-Z rows past row 500)
    pre_q = Q(author_name__icontains=raw_query.strip())
    for tok in q_tokens:
        pre_q |= Q(author_name__icontains=tok)
    candidate_qs = qs.filter(pre_q) if q_tokens or raw_query.strip() else qs
    budget = 500
    rows = list(candidate_qs[: budget + 1])

    # Single bounded prefix/suffix anchor fallback for single-word typos (e.g. 'Rajeshwr' -> 'Rajeshwar',
    # including honorific-prefixed stored names such as 'Dr. Rajeshwar').
    # Triggered ONLY when primary icontains returns 0 rows; never unbounded, no pg_trgm required.
    used_anchor_fallback = False
    if not rows and q_tokens:
        anchor_q = Q()
        for tok in q_tokens:
            if len(tok) >= 3:
                anchor_q |= (
                    Q(author_name__istartswith=tok[:3])
                    | Q(author_name__icontains=f" {tok[:3]}")
                    | Q(author_name__iendswith=tok[-3:])
                    | Q(author_name__icontains=f"{tok[-3:]} ")
                )
        if anchor_q:
            used_anchor_fallback = True
            rows = list(qs.filter(anchor_q)[: budget + 1])

    truncated = len(rows) > budget
    if truncated:
        rows = rows[:budget]

    exact: list[ResolutionCandidate] = []
    normalized: list[ResolutionCandidate] = []
    scored: list[ResolutionCandidate] = []

    for row in rows:
        extra = _safe_author_extra(row)
        if row.author_name.strip().lower() == raw_query.strip().lower():
            exact.append(ResolutionCandidate("PublicationAuthor", str(row.id), row.author_name, 1.0, "exact_author_name", extra))
            continue
        norm_name = normalize_person_name(row.author_name)
        if norm_q and norm_name == norm_q:
            normalized.append(ResolutionCandidate("PublicationAuthor", str(row.id), row.author_name, 1.0, "normalized_author_name", extra))
            continue
        sim = _similarity(norm_q, norm_name)
        if sim >= SUGGESTED_MIN_SCORE:
            # Fuzzy typo and initial-only matches are always capped below HIGH_CONFIDENCE.
            capped = min(sim, HIGH_CONFIDENCE_MIN_SCORE - 0.01)
            scored.append(
                ResolutionCandidate(
                    "PublicationAuthor",
                    str(row.id),
                    row.author_name,
                    capped,
                    "initial_only_match" if first_initial_only else "fuzzy_author_name",
                    extra,
                )
            )

    if truncated and len(exact) == 0 and len(normalized) == 0:
        ordered = tuple(sorted(scored, key=lambda x: (-x.score, x.display_label, x.record_id))[:MAX_CANDIDATES])
        evidence_msg = (
            f"Candidate population exceeded resolution budget ({budget}); result is truncated and not auto-resolved."
            if ordered
            else f"Bounded resolution budget ({budget}) exceeded with no qualifying candidates scored; NOT_FOUND is not definitive."
        )
        return ResolutionResultData(
            entity_name="PublicationAuthor",
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS if len(ordered) > 1 else (ResolutionOutcome.SUGGESTED if ordered else ResolutionOutcome.NOT_FOUND),
            resolved_id=None,
            candidates=ordered,
            match_evidence=(evidence_msg,),
        )

    res = _finalize_scored_candidates("PublicationAuthor", raw_query, exact, normalized, scored, single_token_query=single_token)
    if truncated and res.outcome in {ResolutionOutcome.EXACT, ResolutionOutcome.NORMALIZED}:
        # Do not silently assert uniqueness when additional candidates beyond budget exist
        return ResolutionResultData(
            entity_name="PublicationAuthor",
            query=raw_query,
            outcome=ResolutionOutcome.AMBIGUOUS,
            resolved_id=None,
            candidates=res.candidates,
            match_evidence=(
                f"Candidate population exceeded resolution budget ({budget}); exact/normalized uniqueness cannot be guaranteed.",
            ),
        )
    if used_anchor_fallback and res.outcome == ResolutionOutcome.NOT_FOUND:
        return ResolutionResultData(
            entity_name="PublicationAuthor",
            query=raw_query,
            outcome=ResolutionOutcome.NOT_FOUND,
            resolved_id=None,
            candidates=(),
            match_evidence=("No candidate matched within bounded substring or prefix/suffix anchor search.",),
        )
    return res


def resolve_entity(
    entity_name: str,
    query: str | None,
    *,
    caller_scope: CallerScope | None = None,
) -> ResolutionResultData:
    """Resolve a user-supplied identifier or name strictly within publicly visible rows."""
    _ = caller_scope or CallerScope(mode="PUBLIC")
    spec = get_entity(entity_name)
    if spec is None:
        raise RuntimeContractError(f"Cannot resolve unregistered or denied entity '{entity_name}'.")
    if not isinstance(query, str) or not query.strip():
        return ResolutionResultData(
            entity_name=entity_name,
            query=query or "",
            outcome=ResolutionOutcome.NOT_FOUND,
            resolved_id=None,
            candidates=(),
            match_evidence=("Empty resolution query.",),
        )

    cleaned = query.strip()
    if entity_name == "Department":
        return _resolve_department(cleaned)
    if entity_name == "FacultyProfile":
        return _resolve_faculty(cleaned)
    if entity_name == "Publication":
        return _resolve_publication(cleaned)
    if entity_name == "PublicationAuthor":
        return _resolve_publication_author(cleaned)

    raise RuntimeContractError(f"Unsupported entity for resolution: '{entity_name}'.")


def bind_resolution_result(
    resolution: ResolutionResultData,
    *,
    caller_scope: CallerScope,
) -> TrustedResolutionBinding:
    """Create an internal TrustedResolutionBinding only for confident resolved outcomes."""
    if resolution.resolved_id is None or resolution.outcome not in {
        ResolutionOutcome.EXACT,
        ResolutionOutcome.NORMALIZED,
        ResolutionOutcome.HIGH_CONFIDENCE,
    }:
        raise RuntimeContractError(
            f"Cannot bind unresolved entity outcome '{resolution.outcome.value}'.",
            code="unresolved_binding",
        )
    label = resolution.candidates[0].display_label if resolution.candidates else resolution.query
    return TrustedResolutionBinding(
        entity_name=resolution.entity_name,
        resolved_id=resolution.resolved_id,
        outcome=resolution.outcome,
        caller_scope=caller_scope,
        canonical_label=label,
    )
