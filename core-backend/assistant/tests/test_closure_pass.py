"""Regression tests for QA-2 Final Validation Closure (Corrections 1–6)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "cl",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2ClosurePass(SimpleTestCase):
    # --- Correction 1 & 6: Factual search requires entity; empty context rejects qualified field ---
    def test_factual_search_requires_entity_and_semantic_allows_query_only(self):
        # Factual search without entity rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([_n("n1", "search", [], "EntitySet", query="machine learning", search_mode="FACTUAL")]))
        # Semantic suggestion search query-only allowed -> SuggestionSet
        compile_plan(_plan([_n("n1", "search", [], "SuggestionSet", query="machine learning", search_mode="SEMANTIC_SUGGESTION")]))
        # Factual search with entity -> project qualified field succeeds
        compile_plan(_plan([
            _n("n1", "search", [], "EntitySet", entity="Publication", query="ml", search_mode="FACTUAL"),
            _n("n2", "project", ["n1"], "RecordSet", fields=["Publication.title"]),
        ]))
        # Factual search with entity -> unrelated qualified field rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", entity="Publication", query="ml", search_mode="FACTUAL"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["FacultyProfile.full_name"]),
            ]))

    # --- Correction 2 & 3: Aggregate fn <-> unit compatibility & no invented types ---
    def test_aggregate_fn_unit_compatibility_and_no_invented_aliases(self):
        # average with count_unit rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", aggregate_fn="average", field="publication_year"),
            ]))
        # count with metric_unit rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="PERCENTAGE", aggregate_fn="count"),
            ]))
        # count_distinct without field rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", aggregate_fn="count_distinct"),
            ]))
        # valid count_distinct with field accepted
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", aggregate_fn="count_distinct", field="venue_type"),
        ]))
        # Unresolved field -> no invented alias for having
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="minimum", field="nonexistent"),
                _n("n3", "having", ["n2"], "GroupedResult", field="minimum", predicate_op="gte", value=1),
            ]))

    # --- Correction 4: Compute ref & operand validation ---
    def test_compute_validates_upstream_refs_and_constants(self):
        # Valid compute referencing real upstream aggregate nodes
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="percentage_change", left_ref="n2.count", right_ref="n3.count", metric_unit="PERCENTAGE"),
        ]))
        # Nonexistent left_ref rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="missing", constant=2),
            ]))
        # Unproduced alias rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2.average", constant=2),
            ]))
        # Bool constant rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2", constant=True),
            ]))

    # --- Correction 5: Set-operation projected schema compatibility ---
    def test_set_operation_projected_schema_compatibility(self):
        # Compatible projections accepted
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
            _n("n3", "project", ["n1"], "RecordSet", fields=["title"]),
            _n("n4", "set_operation", ["n2", "n3"], "RecordSet", set_op="union"),
        ]))
        # Incompatible projections rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "project", ["n1"], "RecordSet", fields=["venue_name"]),
                _n("n4", "set_operation", ["n2", "n3"], "RecordSet", set_op="union"),
            ]))
