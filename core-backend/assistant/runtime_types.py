"""Typed runtime contexts, bindings, results, and errors for the QA-3 execution engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from django.utils import timezone

from assistant.config import (
    DB_STATEMENT_TIMEOUT_MS,
    FACULTY_VECTOR_MIN_SIMILARITY,
    MAX_INTERMEDIATE_RECORDS,
    MAX_OUTPUT_FACULTY,
    MAX_OUTPUT_PUBLICATIONS,
    MAX_OUTPUT_TABLE_ROWS,
    PUBLICATION_VECTOR_MIN_SIMILARITY,
)
from assistant.types import (
    CallerScope,
    DomainState,
    ObservationStatus,
    ProvenanceEnvelope,
    ResolutionOutcome,
    ResultType,
)


class ExecutionError(RuntimeError):
    """Base error raised for controlled QA-3 runtime failures."""

    def __init__(self, message: str, *, code: str = "execution_error") -> None:
        super().__init__(message)
        self.code = code


class QueryTimeoutError(ExecutionError):
    """Raised when a PostgreSQL query exceeds its transaction-local statement_timeout."""

    def __init__(self, message: str = "Query exceeded statement timeout.") -> None:
        super().__init__(message, code="query_timeout")


class RuntimeContractError(ExecutionError):
    """Raised when runtime inputs, entities, fields, or bindings violate QA-2 contracts."""

    def __init__(self, message: str, *, code: str = "contract_error") -> None:
        super().__init__(message, code=code)


@dataclass(frozen=True)
class ExecutionContext:
    """Trusted server-side execution configuration and caller scope."""

    caller_scope: CallerScope = field(default_factory=CallerScope)
    db_statement_timeout_ms: int = DB_STATEMENT_TIMEOUT_MS
    max_intermediate_records: int = MAX_INTERMEDIATE_RECORDS
    max_output_publications: int = MAX_OUTPUT_PUBLICATIONS
    max_output_faculty: int = MAX_OUTPUT_FACULTY
    max_output_table_rows: int = MAX_OUTPUT_TABLE_ROWS
    publication_vector_min_similarity: float | None = PUBLICATION_VECTOR_MIN_SIMILARITY
    faculty_vector_min_similarity: float | None = FACULTY_VECTOR_MIN_SIMILARITY
    reference_date: date | None = None

    def local_today(self) -> date:
        """Return reference date or current local date in Django's configured TIME_ZONE (Asia/Kolkata)."""
        if self.reference_date is not None:
            return self.reference_date
        return timezone.localdate()


@dataclass(frozen=True)
class TrustedResolutionBinding:
    """Internal server-side binding from a resolved entity outcome to a verified UUID.

    This object cannot be constructed from planner JSON; it is produced only by
    `bind_resolution_result()` after confidence-gated resolution succeeds.
    """

    entity_name: str
    resolved_id: str
    outcome: ResolutionOutcome
    caller_scope: CallerScope
    canonical_label: str

    def __post_init__(self) -> None:
        if self.outcome not in {
            ResolutionOutcome.EXACT,
            ResolutionOutcome.NORMALIZED,
            ResolutionOutcome.HIGH_CONFIDENCE,
        }:
            raise RuntimeContractError(
                f"Cannot create TrustedResolutionBinding for unresolved outcome '{self.outcome.value}'.",
                code="unresolved_binding",
            )
        if not self.resolved_id or not isinstance(self.resolved_id, str):
            raise RuntimeContractError("TrustedResolutionBinding requires a non-empty resolved_id.")


@dataclass(frozen=True)
class ResolutionCandidate:
    """Public-safe candidate record returned inside ResolutionResult."""

    entity_name: str
    record_id: str
    display_label: str
    score: float
    match_reason: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_name": self.entity_name,
            "id": self.record_id,
            "display_label": self.display_label,
            "score": round(self.score, 4),
            "match_reason": self.match_reason,
            **self.extra,
        }


@dataclass(frozen=True)
class ResolutionResultData:
    """Typed payload of a standalone resolve_entity operation."""

    entity_name: str
    query: str
    outcome: ResolutionOutcome
    resolved_id: str | None = None
    candidates: tuple[ResolutionCandidate, ...] = ()
    match_evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_name": self.entity_name,
            "query": self.query,
            "outcome": self.outcome.value,
            "resolved_id": self.resolved_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "match_evidence": list(self.match_evidence),
        }


@dataclass
class RuntimeResult:
    """Typed intermediate or final runtime result produced by executing one QueryNode."""

    result_type: ResultType
    status: ObservationStatus
    provenance: ProvenanceEnvelope
    entity_name: str | None = None
    entity_names: tuple[str, ...] = ()
    # Underlying lazy/scoped ID set or materialized rows (bounded by MAX_INTERMEDIATE_RECORDS)
    source_queryset: Any | None = None
    rows: list[dict[str, Any]] = field(default_factory=list)
    # Scalar / comparison / resolution / suggestion payloads
    scalar_value: Any | None = None
    scalar_alias: str = "value"
    comparison: dict[str, Any] | None = None
    resolution: ResolutionResultData | None = None
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    # Metadata carried across operators without polluting planner contracts
    projected_fields: tuple[str, ...] | None = None
    group_by_fields: tuple[str, ...] = ()
    formula: str | None = None
    operands: tuple[Any, ...] = ()
    total_count: int | None = None
    completeness: dict[str, Any] = field(default_factory=dict)
    # Used internally to support GROUP -> AGGREGATE and pre-date completeness checks
    group_buckets: dict[tuple[Any, ...], list[str]] | None = None
    group_specs: tuple[Any, ...] = ()
    group_by_raw: tuple[str, ...] = ()
    relationship_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_type": self.result_type.value,
            "status": self.status.value,
            "entity_name": self.entity_name,
            "entity_names": list(self.entity_names),
            "rows": list(self.rows),
            "scalar_value": self.scalar_value,
            "comparison": self.comparison,
            "resolution": self.resolution.to_dict() if self.resolution else None,
            "suggestions": list(self.suggestions),
            "group_by_fields": list(self.group_by_fields),
            "formula": self.formula,
            "operands": list(self.operands),
            "total_count": self.total_count,
            "completeness": dict(self.completeness),
            "relationship_name": self.relationship_name,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class ExecutionObservation:
    """Complete execution output returned for a compiled QueryPlan."""

    plan_id: str
    domain_state: DomainState
    status: ObservationStatus
    final_result: RuntimeResult | None
    node_provenance: dict[str, ProvenanceEnvelope]
    total_duration_ms: float
    warnings: tuple[str, ...] = ()
    error: str | None = None
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "domain_state": self.domain_state.value,
            "status": self.status.value,
            "final_result": self.final_result.to_dict() if self.final_result else None,
            "node_provenance": {k: v.to_dict() for k, v in self.node_provenance.items()},
            "total_duration_ms": self.total_duration_ms,
            "warnings": list(self.warnings),
            "error": self.error,
            "error_code": self.error_code,
        }
