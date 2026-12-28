"""Allowlisted logical entities and explicitly denied internal tables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EntitySpec:
    name: str
    django_model_label: str
    db_table: str
    primary_key_field: str
    public_visibility_rule: str
    is_searchable: bool


ALLOWED_ENTITIES: dict[str, EntitySpec] = {
    "Department": EntitySpec(
        name="Department",
        django_model_label="departments.Department",
        db_table="departments",
        primary_key_field="id",
        public_visibility_rule="is_active=True",
        is_searchable=False,
    ),
    "FacultyProfile": EntitySpec(
        name="FacultyProfile",
        django_model_label="faculty.FacultyProfile",
        db_table="faculty_profiles",
        primary_key_field="id",
        public_visibility_rule="is_active=True AND user.is_active=True AND department.is_active=True",
        is_searchable=True,
    ),
    "Publication": EntitySpec(
        name="Publication",
        django_model_label="publications.Publication",
        db_table="publications",
        primary_key_field="id",
        public_visibility_rule=(
            "EXISTS(PublicationAuthor with faculty.is_active=True AND faculty.user.is_active=True "
            "AND faculty.department.is_active=True AND approval_status='APPROVED' AND is_removed=False)"
        ),
        is_searchable=True,
    ),
    "PublicationAuthor": EntitySpec(
        name="PublicationAuthor",
        django_model_label="publications.PublicationAuthor",
        db_table="publication_authors",
        primary_key_field="id",
        public_visibility_rule=(
            "Parent publication is publicly visible; external authors (faculty_id IS NULL) are visible "
            "as listed authors; DDU faculty rows expose association state ONLY when APPROVED AND is_removed=False."
        ),
        is_searchable=False,
    ),
}

DENIED_ENTITIES: frozenset[str] = frozenset({
    "User",
    "Group",
    "Permission",
    "Session",
    "PublicationDuplicateDecision",
    "EnrichmentRetryState",
    "PublicationEmbedding",
    "FacultyEmbedding",
    "users",
    "publication_duplicate_decisions",
    "enrichment_retry_states",
    "publication_embeddings",
    "faculty_embeddings",
})


def get_entity(name: str) -> EntitySpec | None:
    return ALLOWED_ENTITIES.get(name)
