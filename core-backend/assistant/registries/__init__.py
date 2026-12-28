"""Allowlisted domain, field, and relationship registries for ResearchLens Q&A v2."""

from .entities import ALLOWED_ENTITIES, DENIED_ENTITIES, EntitySpec, get_entity
from .fields import DENIED_FIELDS, FIELD_REGISTRY, FieldSpec, get_field, is_denied_field
from .relationships import RELATIONSHIP_REGISTRY, RelationshipSpec, get_relationship

__all__ = [
    "ALLOWED_ENTITIES",
    "DENIED_ENTITIES",
    "EntitySpec",
    "get_entity",
    "DENIED_FIELDS",
    "FIELD_REGISTRY",
    "FieldSpec",
    "get_field",
    "is_denied_field",
    "RELATIONSHIP_REGISTRY",
    "RelationshipSpec",
    "get_relationship",
]
