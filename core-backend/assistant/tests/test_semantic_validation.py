from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import FieldDataType, PredicateOperator, validate_predicate_operand


class TestSemanticValidation(SimpleTestCase):
    def test_suggestion_set_cannot_enter_factual_ops(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "s1",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n2",
                "nodes": [
                    {"id": "n1", "op": "search", "inputs": [], "output_type": "SuggestionSet", "args": {"entity": "Publication", "query": "ai"}},
                    {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
                ],
            })

    def test_aggregate_requires_count_or_metric_unit(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({
                "plan_id": "agg1",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n2",
                "nodes": [
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                    {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {}},
                ],
            })

    def test_predicate_operands_and_null_vs_blank(self):
        # between valid & invalid
        self.assertEqual(validate_predicate_operand(PredicateOperator.BETWEEN, [2020, 2025], FieldDataType.INTEGER, nullable=False), [])
        self.assertTrue(validate_predicate_operand(PredicateOperator.BETWEEN, [2025, 2020], FieldDataType.INTEGER, nullable=False))
        self.assertTrue(validate_predicate_operand(PredicateOperator.BETWEEN, [True, 2025], FieldDataType.INTEGER, nullable=False))
        # in / not_in
        self.assertEqual(validate_predicate_operand(PredicateOperator.IN, ["JOURNAL", "PATENT"], FieldDataType.ENUM, nullable=True, allowed_enum_values=frozenset({"JOURNAL", "PATENT"})), [])
        self.assertTrue(validate_predicate_operand(PredicateOperator.IN, [], FieldDataType.STRING, nullable=True))
        self.assertTrue(validate_predicate_operand(PredicateOperator.IN, ["x"] * 51, FieldDataType.STRING, nullable=True))
        # contains / starts_with
        self.assertEqual(validate_predicate_operand(PredicateOperator.CONTAINS, "nlp", FieldDataType.STRING_LIST, nullable=False), [])
        self.assertTrue(validate_predicate_operand(PredicateOperator.STARTS_WITH, "n", FieldDataType.STRING_LIST, nullable=False))
        self.assertTrue(validate_predicate_operand(PredicateOperator.CONTAINS, "1", FieldDataType.INTEGER, nullable=False))
        # is_null vs is_blank
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_NULL, None, FieldDataType.DATE, nullable=True), [])
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_BLANK, None, FieldDataType.INTEGER, nullable=False))
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_BLANK, None, FieldDataType.STRING_LIST, nullable=False), [])
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_NOT_BLANK, None, FieldDataType.TEXT, nullable=True), [])
        # Future-proof nullable publication_year contract test
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_NULL, None, FieldDataType.INTEGER, nullable=True), [])

    def test_percentage_change_derived_contract(self):
        plan = compile_plan({
            "plan_id": "pct",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n5",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "filter", "inputs": ["n1"], "output_type": "RecordSet", "args": {"field": "publication_year", "predicate_op": "eq", "value": 2024}},
                {"id": "n3", "op": "aggregate", "inputs": ["n2"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
                {"id": "n4", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
                {"id": "n5", "op": "compute", "inputs": ["n3", "n4"], "output_type": "ScalarResult", "args": {"derived_op": "percentage_change", "left_ref": "n3", "right_ref": "n4", "metric_unit": "PERCENTAGE"}},
            ],
        })
        self.assertEqual(plan.nodes[-1].args["derived_op"], "percentage_change")
