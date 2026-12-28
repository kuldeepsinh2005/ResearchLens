from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.planner_schema import PLANNER_JSON_SCHEMA
from assistant.types import DomainState, OperationType, ResultType


class TestPlannerSchema(SimpleTestCase):
    def test_schema_is_flat_and_ollama_friendly(self):
        self.assertFalse(PLANNER_JSON_SCHEMA["additionalProperties"])
        raw = str(PLANNER_JSON_SCHEMA)
        for forbidden in ("oneOf", "if", "then", "minimum", "maximum", "minLength"):
            self.assertNotIn(f"'{forbidden}'", raw)
        self.assertEqual(len(OperationType), 19)
        self.assertEqual(len(ResultType), 10)
        self.assertEqual(len(DomainState), 5)

    def test_valid_single_node_and_explicit_null_optionals(self):
        plan = compile_plan({
            "plan_id": "p1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {
                    "id": "n1",
                    "op": "scan",
                    "inputs": [],
                    "output_type": "EntitySet",
                    "args": {"entity": "Publication", "field": None, "limit": None},
                }
            ],
        })
        self.assertEqual(plan.topological_order, ("n1",))
        self.assertNotIn("field", plan.nodes[0].args)

    def test_invalid_json_unknown_property_and_invalid_enum(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan("{not valid json")
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "p1",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n1",
                "extra_key": True,
                "nodes": [],
            })
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "p1",
                "domain_state": "BOGUS_STATE",
                "output_node_id": "n1",
                "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}}],
            })
