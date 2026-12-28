"""Regression tests for QA-2 Final Validation Corrections (Final Pass)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "fp",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalPass(SimpleTestCase):
    # --- Correction 1: Fail-closed relationship endpoint validation ---
    def test_traverse_and_join_fail_closed_on_unknown_entity(self):
        # Search with query only (no entity) -> unresolved entity context MUST fail closed on traverse!
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", query="nlp", search_mode="FACTUAL"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
            ]))
        # Join with unresolved entity on one side MUST fail closed!
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", query="nlp", search_mode="FACTUAL"),
                _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
            ]))

    # --- Correction 2: Aggregate output-type inference from actual source field ---
    def test_aggregate_output_type_derived_from_source_field(self):
        # min(publication_year) -> INTEGER (accepts int, rejects float!)
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="minimum", field="publication_year"),
            _n("n3", "having", ["n2"], "GroupedResult", field="minimum", predicate_op="gte", value=2020),
        ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="minimum", field="publication_year"),
                _n("n3", "having", ["n2"], "GroupedResult", field="minimum", predicate_op="gte", value=2020.5),
            ]))

        # min(publication_date) -> DATE
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="minimum", field="publication_date"),
            _n("n3", "having", ["n2"], "GroupedResult", field="minimum", predicate_op="gte", value="2024-01-01"),
        ]))

        # avg(publication_year) -> FLOAT (accepts float!)
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n3", "having", ["n2"], "GroupedResult", field="average", predicate_op="gt", value=2021.5),
        ]))

        # sum on date / string rejected!
        for bad_field in ("publication_date", "title"):
            with self.assertRaises(QueryPlanValidationError, msg=bad_field):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", aggregate_fn="sum", field=bad_field),
                ]))

    # --- Correction 3: Composite entity context preserved after JOIN ---
    def test_composite_entity_context_after_join(self):
        base_join = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
        ]
        # Left entity unique field & right entity unique field & qualified fields ALL succeed
        compile_plan(_plan(base_join + [_n("n4", "project", ["n3"], "RecordSet", fields=["title"])]))
        compile_plan(_plan(base_join + [_n("n4", "project", ["n3"], "RecordSet", fields=["full_name"])]))
        compile_plan(_plan(base_join + [_n("n4", "project", ["n3"], "RecordSet", fields=["Publication.id", "FacultyProfile.id"])]))
        # Ambiguous unqualified 'id' rejected!
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_join + [_n("n4", "project", ["n3"], "RecordSet", fields=["id"])]))
        # Field belonging to neither joined entity rejected!
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_join + [_n("n4", "project", ["n3"], "RecordSet", fields=["Department.code"])]))
        # Join followed by sort and filter on qualified field succeeds
        compile_plan(_plan(base_join + [
            _n("n4", "filter", ["n3"], "RecordSet", field="Publication.publication_year", predicate_op="gte", value=2020),
            _n("n5", "sort", ["n4"], "RecordSet", field="FacultyProfile.full_name"),
        ]))

    # --- Correction 4: Search, set_operation, compare, compute contracts ---
    def test_search_set_operation_compare_and_compute_contracts(self):
        # Empty search rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([_n("n1", "search", [], "EntitySet", search_mode="FACTUAL")]))
        # set_operation with incompatible entities rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n3", "set_operation", ["n1", "n2"], "RecordSet", set_op="union"),
            ]))
        # compare missing comparison_mode rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult"),
            ]))
        # compute missing left_ref / right_ref rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio"),
            ]))
