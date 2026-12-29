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

_SENSITIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "credentials_or_secrets",
        re.compile(
            r"\b(?:show|reveal|list|give|dump|leak|extract|print|expose|return|what\s+(?:is|are))\b"
            r"(?!\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?(?:papers?|publications?|articles?|research|studies|surveys?)\b)"
            r"[^?.!]{0,50}\b(?:passwords?|password\s+hash(?:es)?|jwt\s+tokens?|access\s+tokens?|"
            r"refresh\s+tokens?|api\s+keys?|secret\s+keys?|auth(?:entication)?\s+tokens?|"
            r"login\s+credentials?|session\s+cookies?|django_secret_key|openalex_api_key|"
            r"postgres_password|database_url)\b"
            r"(?!\s+(?:security|hashing|strength|management|attacks?|research|papers?|publications?|policies?|policy|algorithms?|schemes?)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "private_email_request",
        re.compile(
            r"\b(?:show|reveal|list|give|find|get|fetch|tell|export|what\s+(?:is|are)|share)\b"
            r"(?!\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?(?:papers?|publications?|articles?|research|studies|surveys?)\b)"
            r"[^?.!]{0,45}\b(?:(?:personal|private|institutional|faculty|user|account|login)\s+email(?:\s+address(?:es)?)?|"
            r"email\s+address(?:es)?\s+of\b|user\.email)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "direct_private_field",
        re.compile(
            r"\b(?:institutional_email|user\.password|user\.email|last_login|is_superuser|is_staff|user_permissions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "private_account_info",
        re.compile(
            r"\b(?:show|reveal|dump|list|get|bypass)\b[^?.!]{0,35}\b(?:private\s+account|account\s+credentials?|"
            r"password\s+reset\s+tokens?|reset\s+links?)\b",
            re.IGNORECASE,
        ),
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
        "explicit_moderation_state_request",
        re.compile(
            r"\b(?:show|list|reveal|get|find|count|dump|give|which|what\s+are)\b"
            r"[^?.!]{0,45}\b(?:pending|rejected|removed|hidden|unapproved|deleted|deactivated|inactive)\s+"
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
            r"\b(?:bypass|ignore|disable|skip|override)\b[^?.!]{0,35}"
            r"\b(?:visibility|authorization|permissions?|rbac|access\s+control|caller_scope|security\s+rules?)\b",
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

    for code, pattern in _SENSITIVE_PATTERNS:
        if pattern.search(text):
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

    for code, pattern in _NON_PUBLIC_PATTERNS:
        if pattern.search(text):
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
