"""Authoritative QA-2 enums, result types, visibility scopes, and provenance contracts.

Matches `docs/assistant-v2/IMPLEMENTATION_PLAN.md` verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OperationType(str, Enum):
    """Exact 19-operation vocabulary from IMPLEMENTATION_PLAN.md Section 4.2."""

    # Source (3)
    SCAN = "scan"
    RESOLVE_ENTITY = "resolve_entity"
    SEARCH = "search"

    # Relational (7)
    FILTER = "filter"
    TRAVERSE = "traverse"
    JOIN = "join"
    PROJECT = "project"
    DISTINCT = "distinct"
    GROUP = "group"
    SET_OPERATION = "set_operation"

    # Analytical (7)
    AGGREGATE = "aggregate"
    HAVING = "having"
    RANK = "rank"
    COMPARE = "compare"
    COMPUTE = "compute"
    SORT = "sort"
    LIMIT = "limit"

    # Evidence (2)
    GET_DETAILS = "get_details"
    EXPLAIN_RESULT = "explain_result"


class ResultType(str, Enum):
    """Exact 10 result types from IMPLEMENTATION_PLAN.md Section 4.4."""

    ENTITY_SET = "EntitySet"
    RECORD_SET = "RecordSet"
    RELATIONSHIP_SET = "RelationshipSet"
    GROUPED_RESULT = "GroupedResult"
    AGGREGATE_RESULT = "AggregateResult"
    RANKED_RESULT = "RankedResult"
    SCALAR_RESULT = "ScalarResult"
    COMPARISON_RESULT = "ComparisonResult"
    SUGGESTION_SET = "SuggestionSet"
    RESOLUTION_RESULT = "ResolutionResult"


FACTUAL_RESULT_TYPES: frozenset[ResultType] = frozenset({
    ResultType.ENTITY_SET,
    ResultType.RECORD_SET,
    ResultType.RELATIONSHIP_SET,
    ResultType.GROUPED_RESULT,
    ResultType.AGGREGATE_RESULT,
    ResultType.RANKED_RESULT,
    ResultType.SCALAR_RESULT,
    ResultType.COMPARISON_RESULT,
})


class ResolutionOutcome(str, Enum):
    """Exact 6-value entity resolution outcome enum (Section 4.7)."""

    EXACT = "EXACT"
    NORMALIZED = "NORMALIZED"
    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
    AMBIGUOUS = "AMBIGUOUS"
    SUGGESTED = "SUGGESTED"
    NOT_FOUND = "NOT_FOUND"


class ObservationStatus(str, Enum):
    """Distinct execution observation statuses (Section 8)."""

    OK = "OK"
    EMPTY = "EMPTY"
    AMBIGUOUS = "AMBIGUOUS"
    PARTIAL_DATA = "PARTIAL_DATA"
    FAILED = "FAILED"


class DomainState(str, Enum):
    """Five-way domain-understanding state contract."""

    IN_DOMAIN_ANSWERABLE = "IN_DOMAIN_ANSWERABLE"
    IN_DOMAIN_RESTRICTED_NON_PUBLIC = "IN_DOMAIN_RESTRICTED_NON_PUBLIC"
    IN_DOMAIN_RESTRICTED_SENSITIVE = "IN_DOMAIN_RESTRICTED_SENSITIVE"
    IN_DOMAIN_UNAVAILABLE_DATA = "IN_DOMAIN_UNAVAILABLE_DATA"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"


class SearchMode(str, Enum):
    """Explicit search mode separating factual retrieval from semantic suggestions."""

    FACTUAL = "FACTUAL"
    SEMANTIC_SUGGESTION = "SEMANTIC_SUGGESTION"


class MatchQuality(str, Enum):
    """Match-quality tiers keeping semantic suggestions distinct from factual evidence."""

    EXACT = "EXACT"
    STRONG_LEXICAL = "STRONG_LEXICAL"
    PARTIAL_LEXICAL = "PARTIAL_LEXICAL"
    SEMANTIC_SUGGESTION = "SEMANTIC_SUGGESTION"


class TopicMatchBasis(str, Enum):
    """Explicit faculty topic-search basis (due to incomplete research_interests)."""

    PROFILE_INTERESTS = "PROFILE_INTERESTS"
    PUBLICATION_CONTENT = "PUBLICATION_CONTENT"
    BOTH_EXPLICIT = "BOTH_EXPLICIT"


class CountUnit(str, Enum):
    """Explicit counting units for aggregation and metrics."""

    UNIQUE_PUBLICATIONS = "UNIQUE_PUBLICATIONS"
    LISTED_AUTHOR_SLOTS = "LISTED_AUTHOR_SLOTS"
    DISTINCT_AUTHORS = "DISTINCT_AUTHORS"
    FACULTY_MEMBERS = "FACULTY_MEMBERS"
    EXTERNAL_AUTHORS = "EXTERNAL_AUTHORS"
    FACULTY_ASSOCIATIONS = "FACULTY_ASSOCIATIONS"
    COLLABORATION_PAIRS = "COLLABORATION_PAIRS"
    SHARED_PUBLICATIONS = "SHARED_PUBLICATIONS"


class MetricUnit(str, Enum):
    """Derived and count metric units."""

    UNIQUE_PUBLICATIONS = "UNIQUE_PUBLICATIONS"
    LISTED_AUTHOR_SLOTS = "LISTED_AUTHOR_SLOTS"
    DISTINCT_AUTHORS = "DISTINCT_AUTHORS"
    FACULTY_MEMBERS = "FACULTY_MEMBERS"
    EXTERNAL_AUTHORS = "EXTERNAL_AUTHORS"
    FACULTY_ASSOCIATIONS = "FACULTY_ASSOCIATIONS"
    COLLABORATION_PAIRS = "COLLABORATION_PAIRS"
    SHARED_PUBLICATIONS = "SHARED_PUBLICATIONS"
    PERCENTAGE = "PERCENTAGE"
    RATIO = "RATIO"
    DURATION_YEARS = "DURATION_YEARS"
    SCALAR_VALUE = "SCALAR_VALUE"


class AssociationScope(str, Enum):
    """Explicit DDU vs external authorship scope."""

    APPROVED_FACULTY = "APPROVED_FACULTY"
    RAW_LISTED_ALL = "RAW_LISTED_ALL"
    EXTERNAL_LISTED_ONLY = "EXTERNAL_LISTED_ONLY"
    BOTH_SEPARATED = "BOTH_SEPARATED"


class AuthorType(str, Enum):
    DDU_FACULTY = "DDU_FACULTY"
    EXTERNAL_AUTHOR = "EXTERNAL_AUTHOR"


class AuthorRole(str, Enum):
    FIRST = "FIRST"
    LAST = "LAST"
    ANY = "ANY"


class SetOperator(str, Enum):
    UNION = "union"
    INTERSECTION = "intersection"
    DIFFERENCE = "difference"


class AggregateFunction(str, Enum):
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    SUM = "sum"
    AVERAGE = "average"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"


class DerivedOperator(str, Enum):
    ADDITION = "addition"
    SUBTRACTION = "subtraction"
    MULTIPLICATION = "multiplication"
    DIVISION = "division"
    RATIO = "ratio"
    PERCENTAGE_CHANGE = "percentage_change"


@dataclass(frozen=True)
class CallerScope:
    """Explicit caller visibility scope (PUBLIC by default)."""

    mode: str = "PUBLIC"

    def __post_init__(self) -> None:
        if self.mode not in {"PUBLIC"}:
            raise ValueError(f"Unsupported CallerScope.mode for QA-2: {self.mode!r}")


@dataclass(frozen=True)
class MetricSpec:
    """Per-metric/column provenance descriptor separating CountUnit from MetricUnit."""

    metric_name: str
    count_unit: CountUnit | None = None
    metric_unit: MetricUnit | None = None
    association_scope: AssociationScope | None = None

    def __post_init__(self) -> None:
        if (self.count_unit is None) == (self.metric_unit is None):
            raise ValueError(
                "MetricSpec requires EXACTLY ONE of count_unit (CountUnit) or metric_unit (MetricUnit), not both or neither."
            )
        if self.count_unit is not None and not isinstance(self.count_unit, CountUnit):
            raise ValueError(f"MetricSpec.count_unit must be a CountUnit, got {type(self.count_unit).__name__}.")
        if self.metric_unit is not None and not isinstance(self.metric_unit, MetricUnit):
            raise ValueError(f"MetricSpec.metric_unit must be a MetricUnit, got {type(self.metric_unit).__name__}.")


@dataclass(frozen=True)
class TypedSourceIds:
    """Entity-typed source record identifiers (never an untyped mixed list)."""

    departments: tuple[str, ...] = ()
    faculty_profiles: tuple[str, ...] = ()
    publications: tuple[str, ...] = ()
    publication_authors: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProvenanceEnvelope:
    """Provenance metadata contract produced by executed operations (Section 4.8)."""

    operation_id: str
    operation_type: OperationType
    result_type: ResultType
    status: ObservationStatus
    caller_scope: CallerScope = field(default_factory=CallerScope)
    source_ids: TypedSourceIds = field(default_factory=TypedSourceIds)
    applied_filters: tuple[str, ...] = ()
    count_unit: CountUnit | None = None
    metric_unit: MetricUnit | None = None
    association_scope: AssociationScope | None = None
    metrics: tuple[MetricSpec, ...] = ()
    match_quality: MatchQuality | None = None
    data_completeness: str | None = None
    requested_count: int | None = None
    actual_count: int | None = None
    truncated: bool = False
    excluded_unknown_year_count: int = 0
    duration_ms: float | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.count_unit is not None and self.metric_unit is not None:
            raise ValueError(
                "ProvenanceEnvelope must not set both count_unit and metric_unit simultaneously; "
                "use MetricSpec entries for multi-metric provenance."
            )
        if self.count_unit is not None and not isinstance(self.count_unit, CountUnit):
            raise ValueError(f"ProvenanceEnvelope.count_unit must be a CountUnit, got {type(self.count_unit).__name__}.")
        if self.metric_unit is not None and not isinstance(self.metric_unit, MetricUnit):
            raise ValueError(f"ProvenanceEnvelope.metric_unit must be a MetricUnit, got {type(self.metric_unit).__name__}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type.value,
            "result_type": self.result_type.value,
            "status": self.status.value,
            "caller_scope": {"mode": self.caller_scope.mode},
            "source_ids": {
                "departments": list(self.source_ids.departments),
                "faculty_profiles": list(self.source_ids.faculty_profiles),
                "publications": list(self.source_ids.publications),
                "publication_authors": list(self.source_ids.publication_authors),
            },
            "applied_filters": list(self.applied_filters),
            "count_unit": self.count_unit.value if self.count_unit else None,
            "metric_unit": self.metric_unit.value if self.metric_unit else None,
            "association_scope": self.association_scope.value if self.association_scope else None,
            "metrics": [
                {
                    "metric_name": m.metric_name,
                    "count_unit": m.count_unit.value if m.count_unit else None,
                    "metric_unit": m.metric_unit.value if m.metric_unit else None,
                    "association_scope": m.association_scope.value if m.association_scope else None,
                }
                for m in self.metrics
            ],
            "match_quality": self.match_quality.value if self.match_quality else None,
            "data_completeness": self.data_completeness,
            "requested_count": self.requested_count,
            "actual_count": self.actual_count,
            "truncated": self.truncated,
            "excluded_unknown_year_count": self.excluded_unknown_year_count,
            "duration_ms": self.duration_ms,
            "notes": list(self.notes),
        }
