from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


class TestStructuralValidation(SimpleTestCase):
    def test_duplicate_ids_dangling_ref_and_cycle(self):
        # Duplicate
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "dup",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n1",
                "nodes": [
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                ],
            })
        # Dangling
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "dang",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n1",
                "nodes": [
                    {"id": "n1", "op": "filter", "inputs": ["missing"], "output_type": "RecordSet", "args": {"field": "publication_year", "predicate_op": "eq", "value": 2025}},
                ],
            })
        # Cycle
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "cyc",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "a",
                "nodes": [
                    {"id": "a", "op": "filter", "inputs": ["b"], "output_type": "RecordSet", "args": {"field": "publication_year", "predicate_op": "eq", "value": 2025}},
                    {"id": "b", "op": "filter", "inputs": ["a"], "output_type": "RecordSet", "args": {"field": "publication_year", "predicate_op": "eq", "value": 2025}},
                ],
            })

    def test_bool_rejected_where_int_required(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "boolint",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n2",
                "nodes": [
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                    {"id": "n2", "op": "limit", "inputs": ["n1"], "output_type": "RecordSet", "args": {"limit": True}},
                ],
            })
