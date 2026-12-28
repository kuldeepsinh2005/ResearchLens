from django.test import SimpleTestCase

from assistant.registries import RELATIONSHIP_REGISTRY, get_relationship
from assistant.types import AssociationScope, AuthorRole, AuthorType


class TestRelationshipRegistry(SimpleTestCase):
    def test_authorship_paths_strictly_separated(self):
        listed = get_relationship("listed_authors")
        approved = get_relationship("approved_faculty")
        raw = get_relationship("raw_matched_faculty")
        self.assertIsNotNone(listed)
        self.assertIsNotNone(approved)
        self.assertIsNotNone(raw)

        self.assertEqual(listed.association_scope, AssociationScope.RAW_LISTED_ALL)
        self.assertIn(AuthorType.EXTERNAL_AUTHOR, listed.supported_author_types)
        self.assertIn(AuthorRole.FIRST, listed.supported_author_roles)
        self.assertIn(AuthorRole.LAST, listed.supported_author_roles)

        self.assertEqual(approved.association_scope, AssociationScope.APPROVED_FACULTY)
        self.assertEqual(approved.supported_author_types, frozenset({AuthorType.DDU_FACULTY}))

        self.assertEqual(raw.association_scope, AssociationScope.BOTH_SEPARATED)
        self.assertIn("NEVER promoted", raw.visibility_constraints[-1])

        # Multi-hop contract
        coauth = RELATIONSHIP_REGISTRY["coauthored_with"]
        self.assertEqual(coauth.max_depth, 2)
        self.assertEqual(coauth.default_author_scope, "ALL")
        self.assertEqual(coauth.default_rank_by, "RAW_WITH_APPROVED")
