from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


class TestSecurityValidation(SimpleTestCase):
    def test_sql_orm_and_dotted_paths_rejected(self):
        for bad_field in (
            "SELECT * FROM users",
            "title; DROP TABLE publications",
            "title -- comment",
            "publication__faculty__id",
            "os.system()",
        ):
            with self.assertRaises(QueryPlanValidationError, msg=bad_field):
                compile_plan({
                    "plan_id": "sec1",
                    "domain_state": "IN_DOMAIN_ANSWERABLE",
                    "output_node_id": "n2",
                    "nodes": [
                        {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                        {"id": "n2", "op": "filter", "inputs": ["n1"], "output_type": "RecordSet", "args": {"field": bad_field, "predicate_op": "eq", "value": "x"}},
                    ],
                })

    def test_denied_entities_and_fields_rejected(self):
        for bad_entity in ("User", "PublicationDuplicateDecision", "EnrichmentRetryState", "PublicationEmbedding"):
            with self.assertRaises(QueryPlanValidationError, msg=bad_entity):
                compile_plan({
                    "plan_id": "sec_ent",
                    "domain_state": "IN_DOMAIN_ANSWERABLE",
                    "output_node_id": "n1",
                    "nodes": [
                        {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": bad_entity}},
                    ],
                })

        for ent, bad_field in (
            ("FacultyProfile", "institutional_email"),
            ("Publication", "normalized_doi"),
            ("Publication", "last_updated_by"),
            ("PublicationAuthor", "unclaimed_faculty_ids"),
        ):
            with self.assertRaises(QueryPlanValidationError, msg=f"{ent}.{bad_field}"):
                compile_plan({
                    "plan_id": "sec_fld",
                    "domain_state": "IN_DOMAIN_ANSWERABLE",
                    "output_node_id": "n2",
                    "nodes": [
                        {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": ent}},
                        {"id": "n2", "op": "project", "inputs": ["n1"], "output_type": "RecordSet", "args": {"fields": [bad_field]}},
                    ],
                })
