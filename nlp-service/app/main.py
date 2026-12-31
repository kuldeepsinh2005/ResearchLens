"""Stateless FastAPI NLP assistance service for ResearchLens (Phase 11).

Provides deterministic, local NLP suggestions for author-matching assistance
and research-topic extraction. Owns no database credentials and performs no
canonical writes or approval actions.
"""

from __future__ import annotations

import os
import re
import unicodedata
from contextlib import asynccontextmanager
from difflib import SequenceMatcher
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .embeddings import (
    MAX_BATCH_SIZE,
    MAX_TEXT_LENGTH,
    EmbeddingInferenceError,
    EmbeddingModelUnavailableError,
    embedding_service,
    inference_limiter,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Skip automatic model download/load only when explicitly disabled (e.g. unit tests).
    if os.getenv("EMBEDDING_LOAD_ON_STARTUP", "true").strip().lower() not in {"0", "false", "no"}:
        embedding_service.load()
    yield


app = FastAPI(
    title="ResearchLens NLP Assistance Service",
    version="1.1.0",
    description=(
        "Stateless NLP assistance for author matching, topic extraction, "
        "and text embedding generation."
    ),
    lifespan=lifespan,
)

_PREFIX_RE = re.compile(r"^(?:dr|prof|mr|mrs|ms|miss|shri|smt|er)\.?(?:\s+|$)", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^\w\s]")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

_STOPWORDS = frozenset(
    {
        "a", "about", "above", "across", "after", "again", "against", "all", "almost",
        "alone", "along", "already", "also", "although", "always", "among", "an", "and",
        "another", "any", "are", "around", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "cannot", "could",
        "did", "do", "does", "doing", "done", "down", "during", "each", "either",
        "enough", "especially", "etc", "even", "ever", "every", "for", "from", "further",
        "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
        "himself", "his", "how", "however", "i", "if", "in", "into", "is", "it", "its",
        "itself", "just", "least", "less", "like", "likely", "made", "make", "many",
        "may", "me", "might", "more", "most", "mostly", "much", "must", "my", "myself",
        "near", "neither", "new", "next", "no", "non", "nor", "not", "now", "of", "off",
        "often", "on", "once", "one", "only", "or", "other", "others", "our", "ours",
        "out", "over", "own", "paper", "particular", "per", "proposed", "provide",
        "provides", "rather", "recent", "research", "result", "results", "same", "several",
        "shall", "she", "should", "show", "shown", "shows", "since", "so", "some", "such",
        "study", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "therefore", "these", "they", "this", "those", "though", "through",
        "throughout", "thus", "to", "too", "toward", "towards", "under", "until", "up",
        "upon", "use", "used", "using", "various", "very", "via", "was", "we", "well",
        "were", "what", "when", "where", "whereas", "which", "while", "who", "whom",
        "whose", "why", "will", "with", "within", "without", "work", "works", "would",
        "yet", "you", "your", "yours",
    }
)

_GENERIC_SINGLE_WORDS = frozenset(
    {
        "approach", "approaches", "method", "methods", "methodology", "model", "models",
        "system", "systems", "framework", "frameworks", "technique", "techniques",
        "analysis", "evaluation", "application", "applications", "design", "survey",
        "review", "overview", "novel", "effective", "efficient", "improved", "based",
        "performance", "data", "problem", "problems", "solution", "solutions",
    }
)


class FacultyCandidateInput(BaseModel):
    faculty_profile_id: str
    full_name: str
    department_code: str | None = None
    # Accepted for contract compatibility; intentionally unused so research interests
    # alone never fabricate or inflate author-identity similarity.
    research_interests: str | None = None


class AuthorMatchRequest(BaseModel):
    author_name: str = ""
    affiliation: str | None = None
    # Accepted for contract compatibility; intentionally unused because co-author
    # strings alone are not treated as an independent identity signal here.
    coauthors: list[str] = Field(default_factory=list)
    candidates: list[FacultyCandidateInput] = Field(default_factory=list)


class AuthorMatchCandidateResult(BaseModel):
    faculty_profile_id: str
    full_name: str
    similarity_score: float
    supporting_signals: list[str]


class AuthorMatchResponse(BaseModel):
    author_name: str
    ranked_candidates: list[AuthorMatchCandidateResult]
    ambiguous: bool
    advisory_only: bool = True


class ExtractTopicsRequest(BaseModel):
    title: str
    abstract: str | None = None


class ExtractTopicsResponse(BaseModel):
    topics: list[str]


def _normalize_person_name(name: str | None) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_ish = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    text = _WHITESPACE_RE.sub(" ", ascii_ish).strip()
    while True:
        match = _PREFIX_RE.match(text)
        if not match:
            break
        text = text[match.end() :].strip()
    if "," in text:
        parts = [p.strip() for p in text.split(",", 1)]
        if parts[0] and parts[1]:
            text = f"{parts[1]} {parts[0]}"
            while True:
                match = _PREFIX_RE.match(text)
                if not match:
                    break
                text = text[match.end() :].strip()
    lowercased = text.lower()
    no_punct = _NON_ALNUM_SPACE_RE.sub(" ", lowercased).replace("_", " ")
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def _score_candidate(
    norm_author: str,
    affiliation: str | None,
    candidate: FacultyCandidateInput,
) -> AuthorMatchCandidateResult:
    norm_candidate = _normalize_person_name(candidate.full_name)
    if not norm_author or not norm_candidate:
        return AuthorMatchCandidateResult(
            faculty_profile_id=candidate.faculty_profile_id,
            full_name=candidate.full_name,
            similarity_score=0.0,
            supporting_signals=[],
        )

    signals: list[str] = []
    if norm_author == norm_candidate:
        signals.append("exact_normalized_name")
        score = 0.99
    else:
        a_tokens = norm_author.split()
        c_tokens = norm_candidate.split()
        char_ratio = SequenceMatcher(None, norm_author, norm_candidate).ratio()
        score = round(char_ratio * 0.65, 4)

        same_surname = len(a_tokens) >= 2 and len(c_tokens) >= 2 and a_tokens[-1] == c_tokens[-1]
        given_match = False

        if same_surname:
            a_first = a_tokens[0]
            c_first = c_tokens[0]
            if a_first == c_first:
                given_match = True
                signals.append("first_and_surname_match")
                score = max(score, 0.88)
            elif a_first[0] == c_first[0] and (len(a_first) == 1 or len(c_first) == 1):
                given_match = True
                signals.append("initial_and_surname_match")
                score = max(score, 0.78)
            else:
                # Surname-only coincidence must never score as a reliable identity match
                score = min(score, 0.35)
                signals.append("surname_only_overlap_insufficient")
        elif char_ratio >= 0.85:
            signals.append("high_character_similarity")
            score = max(score, round(char_ratio * 0.9, 4))

        # Contextual signals are only added when there is already a plausible name link
        if given_match or char_ratio >= 0.8:
            if affiliation and candidate.department_code:
                if candidate.department_code.lower() in affiliation.lower():
                    signals.append("department_code_in_affiliation")
                    score = min(0.95, round(score + 0.04, 4))

    return AuthorMatchCandidateResult(
        faculty_profile_id=candidate.faculty_profile_id,
        full_name=candidate.full_name,
        similarity_score=round(min(max(score, 0.0), 0.99), 4),
        supporting_signals=signals,
    )


@app.get("/health/")
async def health() -> dict[str, str]:
    return {"service": "nlp", "status": "ok"}


@app.get("/health/ready/")
async def health_ready():
    status = embedding_service.status()
    if not status["ready"]:
        return JSONResponse(
            status_code=503,
            content={"service": "nlp", "status": "not_ready", **status},
        )
    return {"service": "nlp", "status": "ready", **status}


class GenerateEmbeddingsRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    is_query: bool = False

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, text in enumerate(values):
            if not isinstance(text, str):
                raise ValueError(f"texts[{idx}] must be a string.")
            stripped = text.strip()
            if not stripped:
                raise ValueError(f"texts[{idx}] must not be empty.")
            if len(stripped) > MAX_TEXT_LENGTH:
                raise ValueError(
                    f"texts[{idx}] exceeds maximum length of {MAX_TEXT_LENGTH} characters."
                )
            cleaned.append(stripped)
        return cleaned


class GenerateEmbeddingsResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[list[float]]


@app.post("/nlp/embeddings/generate/", response_model=GenerateEmbeddingsResponse)
def generate_embeddings(payload: GenerateEmbeddingsRequest):
    permit = inference_limiter.try_acquire()
    if permit is None:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "1"},
            content={
                "detail": "NLP inference service is currently busy. Please retry shortly.",
                "code": "nlp_overloaded",
            },
        )
    try:
        vectors = embedding_service.embed_texts(payload.texts, is_query=payload.is_query)
    except EmbeddingModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except EmbeddingInferenceError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        # Hold the permit until synchronous model.encode() returns or raises;
        # HTTP coroutine cancellation never frees capacity prematurely.
        permit.release()

    return GenerateEmbeddingsResponse(
        model=embedding_service.model_name,
        dimensions=embedding_service.dimensions,
        embeddings=vectors,
    )


@app.post("/nlp/author-match/", response_model=AuthorMatchResponse)
def author_match(payload: AuthorMatchRequest) -> AuthorMatchResponse:
    norm_author = _normalize_person_name(payload.author_name)
    scored = [
        _score_candidate(norm_author, payload.affiliation, candidate)
        for candidate in payload.candidates
    ]
    # Keep only candidates with meaningful similarity (> 0.35) or any non-empty signal
    relevant = [
        item
        for item in scored
        if item.similarity_score > 0.35
    ]
    relevant.sort(key=lambda item: (-item.similarity_score, item.faculty_profile_id))

    if not relevant:
        ambiguous = True
    elif len(relevant) == 1:
        ambiguous = relevant[0].similarity_score < 0.85
    else:
        top = relevant[0].similarity_score
        second = relevant[1].similarity_score
        ambiguous = top < 0.85 or (top - second) < 0.1

    return AuthorMatchResponse(
        author_name=payload.author_name,
        ranked_candidates=relevant[:10],
        ambiguous=ambiguous,
        advisory_only=True,
    )


def _extract_phrases(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_ish = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    tokens = _TOKEN_RE.findall(ascii_ish.lower())

    phrases: list[str] = []
    # 1. Technical bigrams (two consecutive non-stopwords, not purely numeric)
    for i in range(len(tokens) - 1):
        t1, t2 = tokens[i], tokens[i + 1]
        if (
            t1 not in _STOPWORDS
            and t2 not in _STOPWORDS
            and len(t1) >= 2
            and len(t2) >= 2
            and not (t1.isdigit() and t2.isdigit())
        ):
            phrases.append(f"{t1} {t2}")

    # 2. Informative single technical tokens
    for tok in tokens:
        if (
            tok not in _STOPWORDS
            and tok not in _GENERIC_SINGLE_WORDS
            and len(tok) >= 3
            and not tok.isdigit()
        ):
            phrases.append(tok)

    return phrases


@app.post("/nlp/extract-topics/", response_model=ExtractTopicsResponse)
def extract_topics(payload: ExtractTopicsRequest) -> ExtractTopicsResponse:
    title_text = (payload.title or "").strip()
    abstract_text = (payload.abstract or "").strip()

    counts: dict[str, int] = {}
    first_pos: dict[str, int] = {}
    pos = 0

    for phrase in _extract_phrases(title_text):
        counts[phrase] = counts.get(phrase, 0) + 3
        if phrase not in first_pos:
            first_pos[phrase] = pos
        pos += 1

    if abstract_text:
        for phrase in _extract_phrases(abstract_text):
            counts[phrase] = counts.get(phrase, 0) + 1
            if phrase not in first_pos:
                first_pos[phrase] = pos
            pos += 1

    # Prefer higher weighted score, multi-word phrases on ties, then earlier appearance
    ordered = sorted(
        counts.keys(),
        key=lambda p: (-counts[p], -len(p.split()), first_pos[p], p),
    )

    # Avoid redundant single words already covered by a higher-ranked bigram
    selected: list[str] = []
    covered_words: set[str] = set()
    for term in ordered:
        words = term.split()
        if len(words) == 1 and term in covered_words:
            continue
        selected.append(term)
        if len(words) > 1:
            covered_words.update(words)
        if len(selected) >= 12:
            break

    return ExtractTopicsResponse(topics=selected)
