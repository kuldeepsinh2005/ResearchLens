"""Regression tests for QA-2 Final Acceptance Corrections (A, B, C)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "acc",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalAcceptance(SimpleTestCase):
    # --- Correction A: Compute operand exclusivity ---
    def test_compute_requires_exactly_one_right_operand(self):
        base = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ]
        # right_ref only -> OK
        compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO")]))
        # constant only -> OK (for supported constant-based op; constant-based ratio is explicitly rejected)
        compile_plan(_plan(base[:2] + [_n("n4", "compute", ["n2"], "ScalarResult", derived_op="division", left_ref="n2.count", constant=10, metric_unit="UNIQUE_PUBLICATIONS")]))
        # constant-based ratio -> REJECT (QA2-FINAL-12)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base[:2] + [_n("n4", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2.count", constant=10, metric_unit="RATIO")]))
        # BOTH right_ref and constant -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", constant=10, metric_unit="RATIO")]))
        # NEITHER -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base[:2] + [_n("n4", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2.count", metric_unit="RATIO")]))
        # ComparisonResult has no produced typed aliases -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base + [
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
                _n("n5", "compute", ["n4"], "ScalarResult", derived_op="ratio", left_ref="n4.value", constant=2),
            ]))

    # --- Correction B: Set-operation schema propagation ---
    def test_set_operation_schema_propagation_through_filter_sort_limit(self):
        # Identical through filter -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
            _n("n3", "filter", ["n2"], "RecordSet", field="title", predicate_op="contains", value="a"),
            _n("n4", "project", ["n1"], "RecordSet", fields=["title"]),
            _n("n5", "sort", ["n4"], "RecordSet", field="title"),
            _n("n6", "set_operation", ["n3", "n5"], "RecordSet", set_op="union"),
        ]))
        # Different through filter -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "filter", ["n2"], "RecordSet", field="title", predicate_op="contains", value="a"),
                _n("n4", "project", ["n1"], "RecordSet", fields=["venue_name"]),
                _n("n5", "limit", ["n4"], "RecordSet", limit=5),
                _n("n6", "set_operation", ["n3", "n5"], "RecordSet", set_op="intersection"),
            ]))
        # Transforming op (traverse) -> unknown schema -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n3", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n4", "set_operation", ["n2", "n3"], "RecordSet", set_op="difference"),
            ]))

    # --- Correction C: Metric unit & source-field semantics ---
    def test_average_publication_year_rejects_percentage_and_ratio(self):
        for bad_unit in ("PERCENTAGE", "RATIO"):
            with self.assertRaises(QueryPlanValidationError, msg=bad_unit):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit=bad_unit, aggregate_fn="average", field="publication_year"),
                ]))
        # SCALAR_VALUE -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
        ]))
