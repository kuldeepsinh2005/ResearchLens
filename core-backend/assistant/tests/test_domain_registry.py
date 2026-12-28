from django.test import SimpleTestCase

from assistant.registries import ALLOWED_ENTITIES, DENIED_ENTITIES, DENIED_FIELDS, get_field


class TestDomainRegistry(SimpleTestCase):
    def test_allowed_entities_and_verified_schema_nullability(self):
        self.assertEqual(
            set(ALLOWED_ENTITIES.keys()),
            {"Department", "FacultyProfile", "Publication", "PublicationAuthor"},
        )
        # Verified schema facts:
        self.assertFalse(get_field("Publication", "publication_year").nullable)
        self.assertTrue(get_field("Publication", "publication_date").nullable)
        # Distinct URL / source fields
        self.assertIsNotNone(get_field("Publication", "source_url"))
        self.assertIsNotNone(get_field("Publication", "paper_url"))
        self.assertIsNotNone(get_field("Publication", "metadata_source"))
        # Restricted moderation fields cannot be filtered/projected publicly
        self.assertFalse(get_field("PublicationAuthor", "approval_status").filterable)
        self.assertFalse(get_field("PublicationAuthor", "is_removed").filterable)

    def test_denied_entities_and_sensitive_fields(self):
        for ent in ("User", "PublicationDuplicateDecision", "EnrichmentRetryState", "PublicationEmbedding", "FacultyEmbedding"):
            self.assertIn(ent, DENIED_ENTITIES)
        for fld in (
            "User.email",
            "User.password",
            "User.groups",
            "User.user_permissions",
            "FacultyProfile.institutional_email",
            "Publication.last_updated_by",
            "Publication.normalized_doi",
            "Publication.normalized_title",
            "PublicationAuthor.unclaimed_faculty_ids",
            "PublicationAuthor.updated_by",
            "PublicationEmbedding.embedding",
            "FacultyEmbedding.embedding",
        ):
            self.assertIn(fld, DENIED_FIELDS)
