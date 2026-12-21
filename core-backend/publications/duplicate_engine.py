"""Phase 4A.2 centralized duplicate detection engine with PostgreSQL FTS retrieval.

Uses core PostgreSQL 16 full-text search (`to_tsvector('simple', normalized_title)`)
with a GIN expression index (`idx_pub_norm_title_fts`) for exact whole-token matching
via pairwise AND combinations joined by OR. No pg_trgm, Redis, Celery, or embeddings.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from itertools import combinations
from typing import Any

from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import Case, F, FloatField, IntegerField, Q, Value, When

from .author_matching import normalize_person_name
from .models import Publication
from .services import normalize_doi, normalize_title

MAX_CANDIDATES = 100

# Calibratable classification thresholds (named constants for regression tuning)
STRONG_AUTHOR_OVERLAP_SAME_VENUE = 0.67
STRONG_AUTHOR_OVERLAP_MISSING_VENUE = 1.0
FUZZY_SEQ_RATIO_THRESHOLD = 0.85
FUZZY_TOKEN_JACCARD_THRESHOLD = 0.65
FUZZY_TOKEN_CONTAINMENT_THRESHOLD = 0.90
FUZZY_MIN_CONTAINMENT_TOKENS = 4

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "based",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "study",
        "the",
        "to",
        "using",
        "via",
        "vs",
        "with",
    }
)


def extract_significant_tokens(norm_title: str, *, max_tokens: int = 5) -> list[str]:
    """Return deduplicated significant alphanumeric title tokens (len >= 4), longest first."""
    if not norm_title:
        return []
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in norm_title.split():
        if len(tok) < 4 or tok in _STOPWORDS or not tok.isalnum():
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    tokens.sort(key=lambda t: (-len(t), t))
    return tokens[:max_tokens]


def build_pairwise_token_tsquery_string(tokens: list[str]) -> str | None:
    """Build pairwise AND combinations joined by OR for whole-token FTS matching.

    Example for ['keystroke', 'dynamics', 'trajectories']:
        "(keystroke & dynamics) | (keystroke & trajectories) | (dynamics & trajectories)"

    Never constructs a broad OR across all tokens.
    """
    clean = [t for t in tokens if t and t.isalnum()]
    if not clean:
        return None
    if len(clean) == 1:
        return clean[0]
    pairs = [f"({a} & {b})" for a, b in combinations(clean, 2)]
    return " | ".join(pairs)


def _normalize_author_list(author_names: list[str]) -> list[str]:
    normalized: list[str] = []
    for name in author_names:
        norm = normalize_person_name(name)
        if norm:
            normalized.append(norm)
    return normalized


def _is_defensible_author_variant(norm_a: str, norm_b: str) -> bool:
    """Match exact full names or defensible first/middle initial variants (never surname-only)."""
    if norm_a == norm_b:
        return True
    a_tokens = norm_a.split()
    b_tokens = norm_b.split()
    if len(a_tokens) < 2 or len(b_tokens) < 2:
        return False
    if a_tokens[-1] != b_tokens[-1]:
        return False

    first_a, first_b = a_tokens[0], b_tokens[0]
    first_ok = first_a == first_b or (
        (len(first_a) == 1 or len(first_b) == 1) and first_a[0] == first_b[0]
    )
    if not first_ok:
        return False

    mid_a, mid_b = a_tokens[1:-1], b_tokens[1:-1]
    if mid_a and mid_b:
        if len(mid_a) != len(mid_b):
            return False
        for ma, mb in zip(mid_a, mid_b):
            if ma != mb and not ((len(ma) == 1 or len(mb) == 1) and ma[0] == mb[0]):
                return False
    return True


def _count_compatible_authors(cand_names: list[str], pub_names: list[str]) -> tuple[int, int]:
    """One-to-one conservative author matching returning (exact_matches, variant_matches)."""
    if not cand_names or not pub_names:
        return 0, 0
    remaining_pub = list(range(len(pub_names)))
    exact_matched = 0
    variant_matched = 0
    unmatched_cand: list[int] = []

    for c_idx, c_norm in enumerate(cand_names):
        found_pos = None
        for pos, p_idx in enumerate(remaining_pub):
            if c_norm == pub_names[p_idx]:
                found_pos = pos
                break
        if found_pos is not None:
            remaining_pub.pop(found_pos)
            exact_matched += 1
        else:
            unmatched_cand.append(c_idx)

    for c_idx in unmatched_cand:
        c_norm = cand_names[c_idx]
        found_pos = None
        for pos, p_idx in enumerate(remaining_pub):
            if _is_defensible_author_variant(c_norm, pub_names[p_idx]):
                found_pos = pos
                break
        if found_pos is not None:
            remaining_pub.pop(found_pos)
            variant_matched += 1

    return exact_matched, variant_matched


def _serialize_candidate_pub(pub: Publication) -> dict[str, Any]:
    return {
        "id": str(pub.id),
        "title": pub.title,
        "doi": pub.doi,
        "normalized_doi": pub.normalized_doi,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "venue_type": pub.venue_type,
        "source_url": pub.source_url,
        "metadata_source": pub.metadata_source,
        "authors": [
            {
                "author_name": author.author_name,
                "author_position": author.author_position,
                "faculty_profile_id": str(author.faculty_id) if author.faculty_id else None,
            }
            for author in sorted(pub.authors.all(), key=lambda a: a.author_position)
        ],
    }


def _extract_candidate_author_names(candidate: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for entry in candidate.get("authors") or []:
        if isinstance(entry, dict):
            val = (entry.get("name") or entry.get("author_name") or "").strip()
            if val:
                names.append(val)
        elif isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
    return names


def build_candidate_retrieval_queryset(
    candidate: dict[str, Any],
    *,
    max_candidates: int = MAX_CANDIDATES,
    exclude_publication_id=None,
):
    """Build a bounded PostgreSQL queryset using DOI, exact title, and pairwise-AND FTS tokens.

    Applies LIMIT (`[:max_candidates]`) directly at the SQL level so Python never loads an
    unbounded set of publications. Missing-year candidates and records remain retrievable.
    """
    norm_doi = normalize_doi(candidate.get("doi"))
    norm_title = normalize_title(candidate.get("title"))
    pub_year = candidate.get("publication_year")
    if not isinstance(pub_year, int) or isinstance(pub_year, bool) or pub_year < 1:
        pub_year = None

    tokens = extract_significant_tokens(norm_title)
    raw_tsquery = build_pairwise_token_tsquery_string(tokens)

    match_filter = Q()
    has_condition = False
    if norm_doi:
        match_filter |= Q(normalized_doi=norm_doi)
        has_condition = True
    if norm_title:
        match_filter |= Q(normalized_title=norm_title)
        has_condition = True
    if raw_tsquery:
        # Must match the exact SearchVector expression used by idx_pub_norm_title_fts
        if len(tokens) == 1 and pub_year is not None:
            match_filter |= Q(
                _title_fts=SearchQuery(raw_tsquery, search_type="raw", config="simple"),
                publication_year__in=(pub_year - 1, pub_year, pub_year + 1),
            )
            has_condition = True
        elif len(tokens) >= 2:
            match_filter |= Q(
                _title_fts=SearchQuery(raw_tsquery, search_type="raw", config="simple")
            )
            has_condition = True

    if not has_condition:
        return Publication.objects.none()

    qs = Publication.objects.annotate(
        _title_fts=SearchVector("normalized_title", config="simple")
    ).filter(match_filter)

    if exclude_publication_id is not None:
        qs = qs.exclude(pk=exclude_publication_id)

    doi_whens = [When(normalized_doi=norm_doi, then=Value(0))] if norm_doi else []
    title_whens = [When(normalized_title=norm_title, then=Value(0))] if norm_title else []
    year_whens = (
        [
            When(publication_year=pub_year, then=Value(0)),
            When(publication_year__in=(pub_year - 1, pub_year + 1), then=Value(1)),
        ]
        if pub_year is not None
        else []
    )

    rank_whens = []
    if raw_tsquery:
        rank_query = SearchQuery(" | ".join(tokens), search_type="raw", config="simple")
        rank_expr = SearchRank(F("_title_fts"), rank_query)
    else:
        rank_expr = Value(0.0, output_field=FloatField())

    qs = (
        qs.annotate(
            _doi_rank=Case(*doi_whens, default=Value(1), output_field=IntegerField()),
            _title_rank=Case(*title_whens, default=Value(1), output_field=IntegerField()),
            _fts_rank=rank_expr,
            _year_rank=Case(*year_whens, default=Value(2), output_field=IntegerField()),
        )
        .order_by("_doi_rank", "_title_rank", "-_fts_rank", "_year_rank", "created_at", "id")
        .prefetch_related("authors")[:max_candidates]
    )
    return qs


def retrieve_duplicate_candidates(
    candidate: dict[str, Any],
    *,
    max_candidates: int = MAX_CANDIDATES,
    exclude_publication_id=None,
) -> list[Publication]:
    """Execute bounded database-level candidate retrieval."""
    return list(
        build_candidate_retrieval_queryset(
            candidate,
            max_candidates=max_candidates,
            exclude_publication_id=exclude_publication_id,
        )
    )


def evaluate_record_pair(
    record_a: dict[str, Any],
    record_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare two normalized metadata dicts without requiring DB persistence."""
    cand_doi = normalize_doi(record_a.get("doi"))
    pub_doi = normalize_doi(record_b.get("normalized_doi") or record_b.get("doi"))
    if cand_doi and pub_doi:
        doi_match = "EXACT" if cand_doi == pub_doi else "CONFLICT"
    else:
        doi_match = "MISSING"

    cand_norm_title = normalize_title(record_a.get("title"))
    pub_norm_title = record_b.get("normalized_title") or normalize_title(record_b.get("title"))
    title_exact = bool(cand_norm_title and pub_norm_title and cand_norm_title == pub_norm_title)

    if cand_norm_title and pub_norm_title:
        title_seq_ratio = SequenceMatcher(None, cand_norm_title, pub_norm_title).ratio()
        toks_a = set(cand_norm_title.split())
        toks_b = set(pub_norm_title.split())
        sig_a = {t for t in toks_a if len(t) >= 4 and t not in _STOPWORDS}
        sig_b = {t for t in toks_b if len(t) >= 4 and t not in _STOPWORDS}
        min_tokens = min(len(toks_a), len(toks_b))
        min_sig_tokens = min(len(sig_a), len(sig_b))
        sig_union_len = len(sig_a | sig_b)
        sig_inter_len = len(sig_a & sig_b)
        title_token_jaccard = sig_inter_len / sig_union_len if sig_union_len else 0.0
        title_token_containment = sig_inter_len / min_sig_tokens if min_sig_tokens else 0.0
    else:
        title_seq_ratio = 0.0
        title_token_jaccard = 0.0
        title_token_containment = 0.0
        min_tokens = 0
        min_sig_tokens = 0

    cand_year = record_a.get("publication_year")
    if not isinstance(cand_year, int) or isinstance(cand_year, bool) or cand_year < 1:
        cand_year = None
    pub_year_raw = record_b.get("publication_year")
    pub_year = pub_year_raw if (isinstance(pub_year_raw, int) and not isinstance(pub_year_raw, bool) and pub_year_raw >= 1) else None
    year_diff = abs(cand_year - pub_year) if (cand_year is not None and pub_year is not None) else None

    cand_venue = normalize_title(record_a.get("venue_name"))
    pub_venue = normalize_title(record_b.get("venue_name"))
    if cand_venue and pub_venue:
        venue_match = "EXACT" if cand_venue == pub_venue else "CONFLICT"
    else:
        venue_match = "MISSING"

    cand_norm_authors = _normalize_author_list(_extract_candidate_author_names(record_a))
    pub_norm_authors = _normalize_author_list(_extract_candidate_author_names(record_b))
    cand_total = len(cand_norm_authors)
    pub_total = len(pub_norm_authors)
    max_authors = max(cand_total, pub_total)
    exact_matched, variant_matched = _count_compatible_authors(cand_norm_authors, pub_norm_authors)
    author_exact_overlap = (exact_matched / max_authors) if max_authors else 0.0

    # Visible discrepancies (never silently ignored, especially on EXACT_DOI_MATCH)
    discrepancies: list[str] = []
    if doi_match == "EXACT":
        if not title_exact and title_seq_ratio < FUZZY_SEQ_RATIO_THRESHOLD:
            discrepancies.append("TITLE_MISMATCH")
        if year_diff is not None and year_diff > 1:
            discrepancies.append("YEAR_MISMATCH")
        if venue_match == "CONFLICT":
            discrepancies.append("VENUE_CONFLICT")
        if max_authors > 0 and (exact_matched + variant_matched) == 0 and cand_total > 0 and pub_total > 0:
            discrepancies.append("LOW_AUTHOR_OVERLAP")

    matched_rules: list[str] = []
    if doi_match == "EXACT":
        matched_rules.append("DOI_EXACT")
    if title_exact:
        matched_rules.append("TITLE_EXACT")
    elif title_seq_ratio >= FUZZY_SEQ_RATIO_THRESHOLD:
        matched_rules.append("TITLE_SEQ_RATIO")
    if not title_exact and title_token_jaccard >= FUZZY_TOKEN_JACCARD_THRESHOLD:
        matched_rules.append("TOKEN_JACCARD_REORDER")
    if (
        not title_exact
        and title_token_containment >= FUZZY_TOKEN_CONTAINMENT_THRESHOLD
        and min_sig_tokens >= FUZZY_MIN_CONTAINMENT_TOKENS
        and (exact_matched + variant_matched) >= 1
    ):
        matched_rules.append("TOKEN_CONTAINMENT")

    evidence = {
        "doi_match": doi_match,
        "title_exact": title_exact,
        "title_seq_ratio": round(title_seq_ratio, 4),
        "title_token_jaccard": round(title_token_jaccard, 4),
        "title_token_containment": round(title_token_containment, 4),
        "min_tokens": min_tokens,
        "min_sig_tokens": min_sig_tokens,
        "year_diff": year_diff,
        "author_exact_matches": exact_matched,
        "author_variant_matches": variant_matched,
        "author_exact_overlap": round(author_exact_overlap, 4),
        "venue_match": venue_match,
        "metadata_discrepancies": discrepancies,
        "matched_rules": matched_rules,
    }

    # Determine pair tier
    if doi_match == "EXACT":
        tier = "EXACT_DOI_MATCH"
        safe_to_reuse = len(discrepancies) == 0
        requires_review = len(discrepancies) > 0
        summary = (
            f"Exact normalized DOI match ({cand_doi})."
            if not discrepancies
            else f"Exact normalized DOI match ({cand_doi}) with metadata discrepancies: {', '.join(discrepancies)}."
        )
    elif (
        title_exact
        and year_diff == 0
        and doi_match != "CONFLICT"
        and venue_match != "CONFLICT"
        and cand_total > 0
        and pub_total > 0
        and (
            (
                venue_match == "EXACT"
                and author_exact_overlap >= STRONG_AUTHOR_OVERLAP_SAME_VENUE
                and (exact_matched >= 2 if max_authors >= 2 else exact_matched == 1)
            )
            or (
                venue_match == "MISSING"
                and author_exact_overlap >= STRONG_AUTHOR_OVERLAP_MISSING_VENUE
            )
        )
    ):
        tier = "STRONG_BIBLIOGRAPHIC_MATCH"
        safe_to_reuse = True
        requires_review = False
        summary = (
            "Exact normalized title, matching publication year, no DOI or venue conflict, "
            "and sufficient exact normalized full-name author match."
        )
    elif doi_match != "CONFLICT" and (
        title_exact
        or (
            (
                (year_diff is not None and year_diff <= 1)
                or (year_diff is None and (exact_matched + variant_matched) >= 1)
            )
            and (
                title_seq_ratio >= FUZZY_SEQ_RATIO_THRESHOLD
                or title_token_jaccard >= FUZZY_TOKEN_JACCARD_THRESHOLD
                or (
                    title_token_containment >= FUZZY_TOKEN_CONTAINMENT_THRESHOLD
                    and min_sig_tokens >= FUZZY_MIN_CONTAINMENT_TOKENS
                    and (exact_matched + variant_matched) >= 1
                )
            )
        )
    ):
        tier = "FUZZY_DUPLICATE_CANDIDATE"
        safe_to_reuse = False
        requires_review = True
        summary = f"Potential duplicate requiring human review (rules: {', '.join(matched_rules) or 'TITLE_SIMILARITY'})."
    else:
        tier = "NEW"
        safe_to_reuse = False
        requires_review = False
        summary = "No matching canonical publication found."

    evidence["summary"] = summary
    return {
        "tier": tier,
        "safe_to_reuse": safe_to_reuse,
        "requires_review": requires_review,
        "evidence": evidence,
        "summary": summary,
    }


def evaluate_publication_pair(
    candidate: dict[str, Any],
    pub: Publication,
) -> dict[str, Any]:
    """Compare a candidate dict against a canonical Publication and return explainable evidence."""
    pub_record = {
        "doi": pub.doi,
        "normalized_doi": pub.normalized_doi,
        "title": pub.title,
        "normalized_title": pub.normalized_title,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "authors": [
            {"author_name": a.author_name}
            for a in sorted(pub.authors.all(), key=lambda a: a.author_position)
        ],
    }
    return evaluate_record_pair(candidate, pub_record)


def classify_candidate(
    candidate: dict[str, Any],
    *,
    existing_publications: list[Publication] | None = None,
    max_candidates: int = MAX_CANDIDATES,
    exclude_publication_id=None,
) -> dict[str, Any]:
    """Centralized read-only duplicate classification with explainable evidence."""
    pubs = (
        [p for p in existing_publications if str(p.id) != str(exclude_publication_id)]
        if existing_publications is not None
        else retrieve_duplicate_candidates(
            candidate,
            max_candidates=max_candidates,
            exclude_publication_id=exclude_publication_id,
        )
    )

    exact_doi_hits: list[tuple[Publication, dict[str, Any]]] = []
    strong_hits: list[tuple[Publication, dict[str, Any]]] = []
    fuzzy_hits: list[tuple[Publication, dict[str, Any]]] = []

    for pub in pubs:
        res = evaluate_publication_pair(candidate, pub)
        if res["tier"] == "EXACT_DOI_MATCH":
            exact_doi_hits.append((pub, res))
        elif res["tier"] == "STRONG_BIBLIOGRAPHIC_MATCH":
            strong_hits.append((pub, res))
        elif res["tier"] == "FUZZY_DUPLICATE_CANDIDATE":
            fuzzy_hits.append((pub, res))

    if exact_doi_hits:
        pub, res = exact_doi_hits[0]
        return {
            "classification": "EXACT_DOI_MATCH",
            "matching_publication_id": str(pub.id),
            "candidate_publication_ids": [str(pub.id)],
            "candidates": [{**_serialize_candidate_pub(pub), "evidence": res["evidence"]}],
            "safe_to_reuse": res["safe_to_reuse"],
            "requires_review": res["requires_review"],
            "reason": res["summary"],
            "evidence": res["evidence"],
        }

    if len(strong_hits) == 1:
        pub, res = strong_hits[0]
        return {
            "classification": "STRONG_BIBLIOGRAPHIC_MATCH",
            "matching_publication_id": str(pub.id),
            "candidate_publication_ids": [str(pub.id)],
            "candidates": [{**_serialize_candidate_pub(pub), "evidence": res["evidence"]}],
            "safe_to_reuse": True,
            "requires_review": False,
            "reason": res["summary"],
            "evidence": res["evidence"],
        }

    if len(strong_hits) > 1:
        return {
            "classification": "FUZZY_DUPLICATE_CANDIDATE",
            "matching_publication_id": None,
            "candidate_publication_ids": [str(p.id) for p, _ in strong_hits],
            "candidates": [
                {**_serialize_candidate_pub(p), "evidence": r["evidence"]}
                for p, r in strong_hits
            ],
            "safe_to_reuse": False,
            "requires_review": True,
            "reason": (
                "Multiple canonical publications satisfy strong bibliographic criteria; "
                "human review required."
            ),
            "evidence": strong_hits[0][1]["evidence"],
        }

    if fuzzy_hits:
        return {
            "classification": "FUZZY_DUPLICATE_CANDIDATE",
            "matching_publication_id": None,
            "candidate_publication_ids": [str(p.id) for p, _ in fuzzy_hits],
            "candidates": [
                {**_serialize_candidate_pub(p), "evidence": r["evidence"]}
                for p, r in fuzzy_hits
            ],
            "safe_to_reuse": False,
            "requires_review": True,
            "reason": fuzzy_hits[0][1]["summary"],
            "evidence": fuzzy_hits[0][1]["evidence"],
        }

    return {
        "classification": "NEW",
        "matching_publication_id": None,
        "candidate_publication_ids": [],
        "candidates": [],
        "safe_to_reuse": False,
        "requires_review": False,
        "reason": "No matching canonical publication found.",
        "evidence": None,
    }
