"""Regression tests for QA-2 Final Correctness Closure at baseline 19f8c39 (QA2-12..QA2-16)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.ir import OPERATION_SPECS
from assistant.types import OperationType, ResultType


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "fc",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalClosure19f8c39(SimpleTestCase):
    # --- QA2-12: RANK output type derived from ranking_basis ---
    def test_rank_preserves_ranking_basis_type(self):
        from assistant.expressions import FieldDataType
        from assistant.validators.semantic import _upstream_produced_metrics

        nodes_yr = {
            "n1": _n("n1", "scan", [], "EntitySet", entity="Publication"),
            "n2": _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="publication_year", requested_k=3),
        }
        m_yr = _upstream_produced_metrics(nodes_yr["n2"], nodes_yr, {})
        self.assertEqual(m_yr["rank"], FieldDataType.INTEGER)
        self.assertEqual(m_yr["value"], FieldDataType.INTEGER)

        nodes_dt = {
            "n1": _n("n1", "scan", [], "EntitySet", entity="Publication"),
            "n2": _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="publication_date", requested_k=3),
        }
        m_dt = _upstream_produced_metrics(nodes_dt["n2"], nodes_dt, {})
        self.assertEqual(m_dt["rank"], FieldDataType.INTEGER)
        self.assertEqual(m_dt["value"], FieldDataType.DATE)

        nodes_unk = {
            "n1": _n("n1", "scan", [], "EntitySet", entity="Publication"),
            "n2": _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="does_not_exist", requested_k=3),
        }
        m_unk = _upstream_produced_metrics(nodes_unk["n2"], nodes_unk, {})
        self.assertNotIn("value", m_unk)

    # --- QA2-13: DISTINCT explicit field schema validation ---
    def test_distinct_rejects_field_removed_by_upstream_project(self):
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "project", ["n1"], "RecordSet", fields=["title", "venue_name"]),
            _n("n3", "distinct", ["n2"], "RecordSet", fields=["title"]),
        ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "distinct", ["n2"], "RecordSet", fields=["venue_name"]),
            ]))
        # Unknown upstream schema fails closed on explicit DISTINCT fields
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n3", "distinct", ["n2"], "RecordSet", fields=["full_name"]),
            ]))

    # --- QA2-14: MINIMUM / MAXIMUM metric_unit compatibility ---
    def test_min_max_reject_percentage_and_ratio_units(self):
        for fn in ("minimum", "maximum"):
            for bad_unit in ("PERCENTAGE", "RATIO"):
                with self.assertRaises(QueryPlanValidationError, msg=f"{fn}/{bad_unit}"):
                    compile_plan(_plan([
                        _n("n1", "scan", [], "EntitySet", entity="Publication"),
                        _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit=bad_unit, aggregate_fn=fn, field="publication_year"),
                    ]))
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn=fn, field="publication_year"),
            ]))

    # --- QA2-15: COMPUTE no longer advertises COMPARISON_RESULT ---
    def test_compute_does_not_accept_comparison_result(self):
        self.assertNotIn(ResultType.COMPARISON_RESULT, OPERATION_SPECS[OperationType.COMPUTE].accepted_inputs)

    # --- QA2-16: COMPARE preserves provenance through RANK ---
    def test_compare_rejects_mismatched_units_through_rank(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="count", requested_k=3),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n5", "rank", ["n4"], "RankedResult", ranking_basis="count", requested_k=3),
                _n("n6", "compare", ["n3", "n5"], "ComparisonResult", comparison_mode="difference"),
            ]))
        # Count vs metric comparison rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
            ]))
