"""Declarative relationship registry (zero ORM execution in QA-2).

Distinguishes the three core authorship paths strictly:
  1. `listed_authors`: Publication -> PublicationAuthor (includes external authors)
  2. `approved_faculty`: Publication -> FacultyProfile (verified DDU associations)
  3. `raw_matched_faculty`: conservative normalized name matching (never promoted to approved)
"""

from __future__ import annotations

from dataclasses import dataclass

from assistant.config import DEFAULT_AUTHOR_SCOPE, DEFAULT_RANK_BY, MAX_TRAVERSAL_DEPTH
from assistant.types import AssociationScope, AuthorRole, AuthorType, ResultType


@dataclass(frozen=True)
class RelationshipSpec:
    name: str
    source_entity: str
    target_entity: str
    direction: str  # "forward" | "reverse" | "symmetric"
    cardinality: str  # "one_to_many" | "many_to_one" | "many_to_many"
    association_scope: AssociationScope
    visibility_constraints: tuple[str, ...]
    dedup_key: str
    allowed_directions: frozenset[str]
    max_depth: int
    result_type: ResultType
    identity_semantics: str
    supported_author_roles: frozenset[AuthorRole] = frozenset()
    supported_author_types: frozenset[AuthorType] = frozenset()
    default_author_scope: str = DEFAULT_AUTHOR_SCOPE
    default_rank_by: str = DEFAULT_RANK_BY


RELATIONSHIP_REGISTRY: dict[str, RelationshipSpec] = {
    "listed_authors": RelationshipSpec(
        name="listed_authors",
        source_entity="Publication",
        target_entity="PublicationAuthor",
        direction="forward",
        cardinality="one_to_many",
        association_scope=AssociationScope.RAW_LISTED_ALL,
        visibility_constraints=(
            "Parent publication must be publicly visible",
            "External authors (faculty_id IS NULL) remain visible",
        ),
        dedup_key="publication_id,author_position",
        allowed_directions=frozenset({"forward", "reverse"}),
        max_depth=MAX_TRAVERSAL_DEPTH,
        result_type=ResultType.RELATIONSHIP_SET,
        identity_semantics=(
            "Ordered author slots (1-based author_position). External authors are grouped conservatively "
            "by normalized full name; ambiguous initial-only external names are never silently merged."
        ),
        supported_author_roles=frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}),
        supported_author_types=frozenset({AuthorType.DDU_FACULTY, AuthorType.EXTERNAL_AUTHOR}),
    ),
    "approved_faculty": RelationshipSpec(
        name="approved_faculty",
        source_entity="Publication",
        target_entity="FacultyProfile",
        direction="forward",
        cardinality="many_to_many",
        association_scope=AssociationScope.APPROVED_FACULTY,
        visibility_constraints=(
            "PublicationAuthor.faculty_id IS NOT NULL",
            "PublicationAuthor.approval_status = 'APPROVED'",
            "PublicationAuthor.is_removed = False",
            "FacultyProfile.is_active = True",
            "User.is_active = True",
            "Department.is_active = True",
            "Publication satisfies public visibility requirements",
        ),
        dedup_key="publication_id,faculty_id",
        allowed_directions=frozenset({"forward", "reverse"}),
        max_depth=MAX_TRAVERSAL_DEPTH,
        result_type=ResultType.RELATIONSHIP_SET,
        identity_semantics="Verified DDU faculty associations only; PENDING/REJECTED/removed rows strictly excluded.",
        supported_author_roles=frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}),
        supported_author_types=frozenset({AuthorType.DDU_FACULTY}),
    ),
    "raw_matched_faculty": RelationshipSpec(
        name="raw_matched_faculty",
        source_entity="Publication",
        target_entity="FacultyProfile",
        direction="forward",
        cardinality="many_to_many",
        association_scope=AssociationScope.BOTH_SEPARATED,
        visibility_constraints=(
            "Publication satisfies public visibility requirements",
            "FacultyProfile is active public (is_active=True, user.is_active=True, department.is_active=True)",
            "Conservative normalized name match only; NEVER promoted to APPROVED association",
        ),
        dedup_key="publication_id,faculty_id",
        allowed_directions=frozenset({"forward", "reverse"}),
        max_depth=MAX_TRAVERSAL_DEPTH,
        result_type=ResultType.RELATIONSHIP_SET,
        identity_semantics="Conservative slot-level name matching tagged separately from approved_faculty.",
        supported_author_roles=frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}),
        supported_author_types=frozenset({AuthorType.DDU_FACULTY}),
    ),
    "faculty_department": RelationshipSpec(
        name="faculty_department",
        source_entity="FacultyProfile",
        target_entity="Department",
        direction="forward",
        cardinality="many_to_one",
        association_scope=AssociationScope.APPROVED_FACULTY,
        visibility_constraints=("FacultyProfile.is_active = True", "Department.is_active = True"),
        dedup_key="faculty_id,department_id",
        allowed_directions=frozenset({"forward", "reverse"}),
        max_depth=1,
        result_type=ResultType.ENTITY_SET,
        identity_semantics="Department membership stored on FacultyProfile (never on User for FACULTY role).",
    ),
    "coauthored_with": RelationshipSpec(
        name="coauthored_with",
        source_entity="FacultyProfile",
        target_entity="FacultyProfile",
        direction="symmetric",
        cardinality="many_to_many",
        association_scope=AssociationScope.BOTH_SEPARATED,
        visibility_constraints=(
            "Shared public publications only",
            "Reports approved and raw co-authorship counts separately",
        ),
        dedup_key="faculty_a_id,faculty_b_id,publication_id",
        allowed_directions=frozenset({"symmetric"}),
        max_depth=MAX_TRAVERSAL_DEPTH,
        result_type=ResultType.RELATIONSHIP_SET,
        identity_semantics=(
            "Internal DDU faculty collaboration only (2-hop path via public Publication). "
            "Uses default_author_scope='DDU_FACULTY' and DEFAULT_RANK_BY='RAW_WITH_APPROVED'."
        ),
        supported_author_roles=frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}),
        supported_author_types=frozenset({AuthorType.DDU_FACULTY}),
        default_author_scope="DDU_FACULTY",
        default_rank_by=DEFAULT_RANK_BY,
    ),
    "coauthored_with_listed": RelationshipSpec(
        name="coauthored_with_listed",
        source_entity="FacultyProfile",
        target_entity="PublicationAuthor",
        direction="forward",
        cardinality="many_to_many",
        association_scope=AssociationScope.RAW_LISTED_ALL,
        visibility_constraints=(
            "Shared public publications only",
            "Active public source FacultyProfile (is_active=True, user.is_active=True, department.is_active=True)",
            "External authors (faculty_id IS NULL) remain visible via PublicationAuthor rows",
            "Raw listed authorship is NEVER promoted to an APPROVED faculty association",
        ),
        dedup_key="source_faculty_id,publication_id,partner_key",
        allowed_directions=frozenset({"forward"}),
        max_depth=MAX_TRAVERSAL_DEPTH,
        result_type=ResultType.RELATIONSHIP_SET,
        identity_semantics=(
            "All listed co-author collaboration (DDU faculty and external authors). "
            "DDU and external authors remain distinguishable. External authors are represented "
            "by PublicationAuthor records and grouped conservatively by normalized full name; "
            "ambiguous initial-only names are never silently merged. Raw listed authorship is "
            "never promoted to approved faculty association."
        ),
        supported_author_roles=frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}),
        supported_author_types=frozenset({AuthorType.DDU_FACULTY, AuthorType.EXTERNAL_AUTHOR}),
        default_author_scope=DEFAULT_AUTHOR_SCOPE,
        default_rank_by=DEFAULT_RANK_BY,
    ),
}


def get_relationship(name: str) -> RelationshipSpec | None:
    return RELATIONSHIP_REGISTRY.get(name)
