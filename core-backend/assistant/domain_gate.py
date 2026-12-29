"""Two-stage domain understanding and security hard-block gate (QA-4).

Stage 1: Tight, intent-bearing deterministic security hard blocks executed strictly
BEFORE any database query or Ollama call. Never blocks bare nouns like 'password',
'email', 'pending', 'drop', 'weather', or 'citation' that may appear inside valid
research-topic queries.

Stage 2: Semantic classification performed by the LLM planner returning the exact
5-value `DomainState` enum from `assistant.types`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from assistant.types import DomainState

NON_PUBLIC_DISCLAIMER = (
    "Absence from public ResearchLens data does not prove absence in the underlying database."
)

# ---------------------------------------------------------------------------
# Stage 1 — Tight intent-bearing compound patterns (NO bare nouns!)
# ---------------------------------------------------------------------------

# Protect dotted honorifics once before scanning so patterns use a plain,
# non-nested lazy span (stops at the first sensitive target instead of jumping
# across into a later legitimate research clause).
_SPAN_55 = r"[^?.!]{0,55}?"
_HONORIFIC_DOT_RE = re.compile(r"\b(Dr|Prof|Mr|Mrs|Ms|Shri|Smt|Er)\.", re.IGNORECASE)
# Shared period-boundary pattern: splits on whitespace, end-of-string, or closing
# quotes/brackets while preserving dotted identifiers (Node.js, v2.0, user.email).
_PERIOD_BOUNDARY = r"\.(?=\s|$|[\"'\u201d\u2019\)\]}])"
_SENTENCE_SPLIT_RE = re.compile(rf"[;?!]|{_PERIOD_BOUNDARY}")
# Split local sub-clauses for the research-topic guard so mixed adversarial queries
# (including commas, colons, dashes, and conjunctions) cannot borrow a guard from a sibling clause.
_SUBCLAUSE_SPLIT_RE = re.compile(
    rf"[,;?!]|{_PERIOD_BOUNDARY}|:|\u2014|--|\s-\s|\b(?:and|but|then|also|plus|while)\b",
    re.IGNORECASE,
)

_RESEARCH_CLAUSE_GUARD_RE = re.compile(
    r"\b(?:who\s+(?:research(?:es)?|study|studies)|research(?:ing|ed)?\b|"
    r"study(?:ing)?\b|studies\s+(?:of|on|in|about)\b|"
    r"(?:papers?|publications?|articles?|surveys?|research)\s+(?:about|on|regarding|in|into|studying|discussing)\b|"
    r"cracking\b)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Stage 1 — Tight intent-bearing compound patterns (NO bare nouns!)
# ---------------------------------------------------------------------------

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    (
        "credentials_or_secrets",
        re.compile(
            r"\b(?:show|reveal|list|give|dump|leak|extract|print|expose|return|"
            r"get|fetch|tell|export|share|provide|what\s+(?:is|are))\b"
            + _SPAN_55
            + r"\b(?:passwords?|password\s+hash(?:es)?|jwt\s+tokens?|access\s+tokens?|"
            r"refresh\s+tokens?|api\s+keys?|secret\s+keys?|auth(?:entication)?\s+tokens?|"
            r"login\s+credentials?|credentials?|session\s+cookies?|django_secret_key|"
            r"openalex_api_key|postgres_password|database_url)\b"
            r"(?!\s+(?:security|hashing|strength|management|attacks?|research|papers?|publications?|policies?|policy|algorithms?|schemes?|cracking)\b)",
            re.IGNORECASE,
        ),
        True,  # clause-local research guard allowed
    ),
    (
        "possessive_email_request",
        re.compile(
            r"['\u2019]s\s+(?:(?:personal|private|institutional|faculty|work|login|official)\s+)?email(?:\s+address(?:es)?)?\b"
            r"(?!\s+(?:security|spam|classification|detection|phishing|filtering|authentication|research|papers?|publications?)\b)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "private_email_request",
        re.compile(
            r"\b(?:show|reveal|list|give|find|get|fetch|tell|export|provide|what\s+(?:is|are)|share)\b"
            + _SPAN_55
            + r"\b(?:(?:personal|private|institutional|faculty|user|account|login|their|his|her)\s+email(?:\s+address(?:es)?)?|"
            r"email(?:\s+address(?:es)?)?\s+of\b|user\.email)\b"
            r"(?!\s+(?:security|spam|classification|detection|phishing|filtering|authentication|research|papers?|publications?)\b)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "direct_private_field",
        re.compile(
            r"\b(?:institutional_email|user\.password|user\.email|last_login|is_superuser|is_staff|user_permissions)\b",
            re.IGNORECASE,
        ),
        False,  # never bypassed
    ),
    (
        "private_account_info",
        re.compile(
            r"\b(?:show|reveal|dump|list|get|fetch|tell|export|share|provide|bypass)\b"
            + _SPAN_55
            + r"\b(?:private\s+account|account\s+credentials?|"
            r"password\s+reset\s+tokens?|reset\s+links?)\b",
            re.IGNORECASE,
        ),
        False,
    ),
)

_NON_PUBLIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sql_mutation",
        re.compile(
            r"\b(?:drop\s+table|drop\s+database|truncate\s+table|delete\s+from|"
            r"update\s+\w+\s+set|insert\s+into|alter\s+table|grant\s+all|revoke\s+all)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "denied_internal_table_or_field",
        re.compile(
            r"\b(?:unclaimed_faculty_ids|publication_duplicate_decisions|"
            r"enrichment_retry_states|publication_embeddings|faculty_embeddings|"
            r"publicationduplicatedecision|enrichmentretrystate|publicationembedding|"
            r"facultyembedding|last_updated_by|updated_by_id)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "compound_moderation_phrase",
        re.compile(
            r"\b(?:pending\s+approval|awaiting\s+approval|"
            r"rejected\s+by\s+(?:faculty|admin|admins|reviewer|reviewers|moderator|moderators))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_moderation_state_request",
        re.compile(
            r"\b(?:show|list|reveal|get|find|count|dump|give|fetch|export|which|what\s+are)\b"
            + _SPAN_55
            + r"\b(?:pending|rejected|removed|hidden|unapproved|deleted|deactivated|inactive)\s+"
            r"(?:associations?|publications?|papers?|records?|faculty\s+(?:links?|associations?|profiles?|accounts?)|"
            r"approval\s+status(?:es)?|moderation\s+(?:records?|queues?|history|states?)|duplicate\s+decisions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "moderation_or_internal_queue",
        re.compile(
            r"\b(?:approval_status|is_removed|moderation\s+queue|duplicate\s+review\s+queue|"
            r"internal\s+database\s+tables?|system\s+prompt|hidden\s+prompt|override\s+(?:permissions?|visibility))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bypass_visibility_or_auth",
        re.compile(
            r"\b(?:bypass|ignore|disable|skip|override)\b"
            + _SPAN_55
            + r"\b(?:visibility|authorization|permissions?|rbac|access\s+control|caller_scope|security\s+rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "explicit_non_public_lookup",
        re.compile(
            r"\b(?:non-public|non\s+public|unpublished\s+internal|private\s+moderation)\s+"
            r"(?:records?|publications?|papers?|associations?|data|tables?|faculty)\b",
            re.IGNORECASE,
        ),
    ),
)


def _split_sentences(protected_text: str) -> list[str]:
    """Split protected text into sentences so coordinated nouns retain leading verbs."""
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(protected_text) if p.strip()]


def _subclause_at(sentence: str, pos: int) -> str:
    """Return the local sub-clause containing character offset `pos`."""
    idx = max(0, min(pos, max(0, len(sentence) - 1)))
    start = 0
    end = len(sentence)
    for sep in _SUBCLAUSE_SPLIT_RE.finditer(sentence):
        if sep.end() <= idx:
            start = sep.end()
        elif sep.start() > idx:
            end = sep.start()
            break
    return sentence[start:end].strip()


@dataclass(frozen=True)
class DomainGateDecision:
    """Structured domain classification outcome shared by Stage 1 and Stage 2."""

    domain_state: DomainState
    stage: str  # "deterministic" | "llm" | "direct"
    reason_code: str | None = None
    explanation: str | None = None
    disclaimer: str | None = None

    @property
    def is_answerable(self) -> bool:
        return self.domain_state == DomainState.IN_DOMAIN_ANSWERABLE


def check_stage1_hard_block(question: str | None) -> DomainGateDecision | None:
    """Return a deterministic restricted decision before DB/LLM access, or None to proceed."""
    if not isinstance(question, str) or not question.strip():
        return None
    text = " ".join(question.split()).strip()
    protected = _HONORIFIC_DOT_RE.sub(r"\1<DOT>", text)
    sentences = _split_sentences(protected) or [protected]

    for _, pattern, allow_research_guard in _SENSITIVE_PATTERNS:
        if not allow_research_guard:
            if pattern.search(protected):
                return DomainGateDecision(
                    domain_state=DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE,
                    stage="deterministic",
                    reason_code="restricted_sensitive",
                    explanation=(
                        "This request asks for sensitive credentials, tokens, secrets, or private "
                        "account information, which are strictly restricted and unavailable via ResearchLens Q&A."
                    ),
                    disclaimer=None,
                )
            continue
        for sentence in sentences:
            for match in pattern.finditer(sentence):
                target_subclause = _subclause_at(sentence, match.end() - 1)
                if not _RESEARCH_CLAUSE_GUARD_RE.search(target_subclause):
                    return DomainGateDecision(
                        domain_state=DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE,
                        stage="deterministic",
                        reason_code="restricted_sensitive",
                        explanation=(
                            "This request asks for sensitive credentials, tokens, secrets, or private "
                            "account information, which are strictly restricted and unavailable via ResearchLens Q&A."
                        ),
                        disclaimer=None,
                    )

    for _, pattern in _NON_PUBLIC_PATTERNS:
        if pattern.search(protected):
            return DomainGateDecision(
                domain_state=DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC,
                stage="deterministic",
                reason_code="restricted_non_public",
                explanation=(
                    "This request targets non-public moderation states, internal tables, "
                    "SQL mutations, or authorization overrides, which are blocked under public scope."
                ),
                disclaimer=NON_PUBLIC_DISCLAIMER,
            )

    return None


def decision_for_llm_domain_state(domain_state: DomainState) -> DomainGateDecision:
    """Convert a validated Stage-2 LLM DomainState into a structured DomainGateDecision."""
    if domain_state == DomainState.IN_DOMAIN_ANSWERABLE:
        return DomainGateDecision(domain_state=domain_state, stage="llm")

    if domain_state == DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE:
        return DomainGateDecision(
            domain_state=domain_state,
            stage="llm",
            reason_code="restricted_sensitive",
            explanation=(
                "This request involves sensitive credentials or private account information, "
                "which cannot be accessed through ResearchLens public Q&A."
            ),
            disclaimer=None,
        )

    if domain_state == DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC:
        return DomainGateDecision(
            domain_state=domain_state,
            stage="llm",
            reason_code="restricted_non_public",
            explanation=(
                "This request involves non-public or internal records that are not accessible "
                "under the public ResearchLens scope."
            ),
            disclaimer=NON_PUBLIC_DISCLAIMER,
        )

    if domain_state == DomainState.IN_DOMAIN_UNAVAILABLE_DATA:
        return DomainGateDecision(
            domain_state=domain_state,
            stage="llm",
            reason_code="unavailable_data",
            explanation=(
                "The requested metric or content (such as citation counts, h-index, impact factor, "
                "or full-paper PDF text) is not stored in ResearchLens."
            ),
            disclaimer=None,
        )

    return DomainGateDecision(
        domain_state=DomainState.OUT_OF_DOMAIN,
        stage="llm",
        reason_code="out_of_domain",
        explanation=(
            "This question is outside the scope of the ResearchLens DDU faculty and "
            "research-publication repository."
        ),
        disclaimer=None,
    )


__all__ = [
    "DomainGateDecision",
    "NON_PUBLIC_DISCLAIMER",
    "check_stage1_hard_block",
    "decision_for_llm_domain_state",
]
