"""Regression tests for QA-2 Final Validation Corrections (Findings 1–6)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import FieldDataType, PredicateOperator, validate_predicate_operand
from assistant.types import (
    AssociationScope,
    CountUnit,
    MetricSpec,
    MetricUnit,
    ObservationStatus,
    OperationType,
    ProvenanceEnvelope,
    ResultType,
)


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "test",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2ValidationHardening(SimpleTestCase):
    # --- Finding 1: Complete field-level security across operations ---
    def test_moderation_and_sensitive_fields_blocked_across_operations(self):
        restricted_cases = [
            [_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"), _n("n2", "sort", ["n1"], "RecordSet", field="approval_status")],
            [_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"), _n("n2", "sort", ["n1"], "RecordSet", field="PublicationAuthor.is_removed")],
            [_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"), _n("n2", "get_details", ["n1"], "RecordSet", fields=["approval_status"])],
            [_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"), _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="PublicationAuthor.approval_status")],
            [_n("n1", "scan", [], "EntitySet", entity="FacultyProfile"), _n("n2", "sort", ["n1"], "RecordSet", field="institutional_email")],
            [_n("n1", "scan", [], "EntitySet", entity="Publication"), _n("n2", "get_details", ["n1"], "RecordSet", fields=["Publication.last_updated_by"])],
            [_n("n1", "scan", [], "EntitySet", entity="Publication"), _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", field="PublicationAuthor.is_removed")],
        ]
        for nodes in restricted_cases:
            with self.assertRaises(QueryPlanValidationError, msg=str(nodes[-1])):
                compile_plan(_plan(nodes))

    # --- Finding 2: Strict nullability enforcement ---
    def test_null_and_blank_semantics_enforced_by_nullability(self):
        # Non-nullable int: BOTH is_null and is_not_null rejected
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_NULL, None, FieldDataType.INTEGER, nullable=False))
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_NOT_NULL, None, FieldDataType.INTEGER, nullable=False))
        # Nullable date/text/string: is_null and is_not_null allowed
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_NULL, None, FieldDataType.DATE, nullable=True), [])
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_NOT_NULL, None, FieldDataType.TEXT, nullable=True), [])
        # Non-nullable string_list (keywords): is_blank allowed, is_null rejected, non-null operand rejected
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_NULL, None, FieldDataType.STRING_LIST, nullable=False))
        self.assertEqual(validate_predicate_operand(PredicateOperator.IS_BLANK, None, FieldDataType.STRING_LIST, nullable=False), [])
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_BLANK, [], FieldDataType.STRING_LIST, nullable=False))

    # --- Finding 3: SearchMode separates EntitySet vs SuggestionSet ---
    def test_factual_and_semantic_search_modes_and_isolation(self):
        factual = compile_plan(_plan([_n("n1", "search", [], "EntitySet", entity="Publication", query="nlp", search_mode="FACTUAL")]))
        self.assertEqual(factual.nodes[0].output_type, ResultType.ENTITY_SET)

        semantic = compile_plan(_plan([_n("n1", "search", [], "SuggestionSet", entity="Publication", query="nlp", search_mode="SEMANTIC_SUGGESTION")]))
        self.assertEqual(semantic.nodes[0].output_type, ResultType.SUGGESTION_SET)

        # Mismatched search_mode vs output_type rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([_n("n1", "search", [], "EntitySet", entity="Publication", query="nlp", search_mode="SEMANTIC_SUGGESTION")]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([_n("n1", "search", [], "SuggestionSet", entity="Publication", query="nlp", search_mode="FACTUAL")]))

        # SuggestionSet blocked from factual operations
        for op, out_t, kwargs in (
            ("filter", "RecordSet", {"field": "publication_year", "predicate_op": "eq", "value": 2025}),
            ("aggregate", "AggregateResult", {"count_unit": "UNIQUE_PUBLICATIONS"}),
            ("rank", "RankedResult", {"ranking_basis": "count"}),
        ):
            with self.assertRaises(QueryPlanValidationError, msg=op):
                compile_plan(_plan([
                    _n("n1", "search", [], "SuggestionSet", entity="Publication", query="nlp", search_mode="SEMANTIC_SUGGESTION"),
                    _n("n2", op, ["n1"], out_t, **kwargs),
                ]))

    # --- Finding 4: Complete operation argument validation ---
    def test_join_having_compare_sort_get_details_explain_validation(self):
        # Valid join
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
        ]))
        # Invalid join (missing relationship / bad mode)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", join_mode="cross"),
            ]))

        # Valid having on aggregate alias
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
            _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=2),
        ]))
        # Incompatible compare units rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # get_details limit bounded
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "get_details", ["n1"], "RecordSet", fields=["title"], limit=999),
            ]))

        # explain_result invalid target rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "explain_result", ["n1"], "RecordSet", explain_target="python_internals"),
            ]))

        # compute rejects count_unit (must use metric_unit)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", count_unit="UNIQUE_PUBLICATIONS", left_ref="n2", constant=1),
            ]))

    # --- Finding 5: Deep immutability ---
    def test_compiled_plan_is_deeply_immutable(self):
        raw = _plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="keywords", predicate_op="in", value=["nlp", "ai"]),
        ])
        plan = compile_plan(raw)
        # Mutating original input MUST NOT affect compiled plan
        raw["nodes"][1]["args"]["value"].append("MUTATED")
        self.assertEqual(plan.nodes[1].args["value"], ("nlp", "ai"))
        # Mutating compiled args or metadata raises TypeError
        with self.assertRaises(TypeError):
            plan.nodes[1].args["field"] = "title"
        with self.assertRaises(TypeError):
            plan.metadata["injected"] = True
        # Serialization still works cleanly
        serialized = plan.to_dict()
        self.assertEqual(serialized["nodes"][1]["args"]["value"], ["nlp", "ai"])

    # --- Finding 6: Strict CountUnit vs MetricUnit provenance typing ---
    def test_count_unit_and_metric_unit_strict_typing(self):
        with self.assertRaises(ValueError):
            MetricSpec("bad", count_unit=MetricUnit.PERCENTAGE)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ProvenanceEnvelope(
                operation_id="n1",
                operation_type=OperationType.AGGREGATE,
                result_type=ResultType.AGGREGATE_RESULT,
                status=ObservationStatus.OK,
                count_unit=MetricUnit.RATIO,  # type: ignore[arg-type]
            )
        ms = MetricSpec("pct", metric_unit=MetricUnit.PERCENTAGE, association_scope=AssociationScope.APPROVED_FACULTY)
        self.assertIsNone(ms.count_unit)
        self.assertEqual(ms.metric_unit, MetricUnit.PERCENTAGE)
