"""Integrated cross-feature, provenance, calendar-year, and adversarial QA-2 closure tests."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import FieldDataType
from assistant.validators.semantic import _upstream_produced_metrics


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "comp",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestComprehensiveQA2Closure(SimpleTestCase):
    # --- Case A & B: RANK + COMPUTE & RANK + AGGREGATE alias ---
    def test_case_a_and_b_rank_type_preservation_interactions(self):
        # Case A: DATE rank value rejected by COMPUTE (and RankedResult rejected as compute input)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="publication_date", requested_k=3),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2.value", constant=2),
            ]))

        # Case B: RANK over average(publication_year) preserves FLOAT
        plan_b = compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="average", requested_k=3),
        ]))
        nmap = {n.node_id: {"id": n.node_id, "op": n.op_type.value, "inputs": list(n.inputs), "args": dict(n.args)} for n in plan_b.nodes}
        m = _upstream_produced_metrics(nmap["n3"], nmap, {})
        self.assertEqual(m["rank"], FieldDataType.INTEGER)
        self.assertEqual(m["value"], FieldDataType.FLOAT)

    # --- Case C: DISTINCT after PROJECT cannot reintroduce removed field before SET_OPERATION ---
    def test_case_c_distinct_and_set_operation(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "distinct", ["n2"], "RecordSet", fields=["venue_name"]),
                _n("n4", "project", ["n1"], "RecordSet", fields=["venue_name"]),
                _n("n5", "set_operation", ["n3", "n4"], "RecordSet", set_op="union"),
            ]))

    # --- Case D, E, F, G: Complete COMPARE provenance resolution ---
    def test_compare_provenance_inheritance_conflicts_and_missing(self):
        # Case D: Partial metadata on RANK inherits count_unit from AGGREGATE -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="count", association_scope="APPROVED_FACULTY"),
            _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n5", "rank", ["n4"], "RankedResult", ranking_basis="count"),
            _n("n6", "compare", ["n3", "n5"], "ComparisonResult", comparison_mode="difference"),
        ]))

        # Case E: Conflicting count_unit introduced by RANK -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="count", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n5", "compare", ["n3", "n4"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # Conflicting association_scope introduced by RANK (partial override!) -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="count", association_scope="RAW_LISTED_ALL"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n5", "compare", ["n3", "n4"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # Case F: Different count units hidden behind RANK -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "rank", ["n2"], "RankedResult", ranking_basis="count"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n5", "rank", ["n4"], "RankedResult", ranking_basis="count"),
                _n("n6", "compare", ["n3", "n5"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # Case G: Known unit on one side, missing unit on the other -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # Both sides unknown unit metadata -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "group", ["n1"], "GroupedResult", group_by=["venue_type"]),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # QA2-FINAL-03: Genuine chained pass-through DAG (Aggregate A -> HAVING -> RANK -> COMPARE with Aggregate B)
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1),
            _n("n4", "rank", ["n3"], "RankedResult", ranking_basis="count"),
            _n("n5", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n6", "compare", ["n4", "n5"], "ComparisonResult", comparison_mode="difference"),
        ]))

        # Conflicting count_unit inside chain (HAVING overrides count_unit) -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1, count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n5", "compare", ["n3", "n4"], "ComparisonResult", comparison_mode="difference"),
            ]))

        # QA2-FINAL-02: Required association_scope missing on SHARED_PUBLICATIONS -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS"),
                _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
            ]))
        # Matching required association_scope on SHARED_PUBLICATIONS -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n4", "compare", ["n2", "n3"], "ComparisonResult", comparison_mode="difference"),
        ]))

        # QA2-FINAL-04: SORT fails closed on unknown upstream schema for non-alias field
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n3", "sort", ["n2"], "RecordSet", field="full_name"),
            ]))

        # QA2-FINAL-05: Multiplying two count_unit measures rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.count", metric_unit="SCALAR_VALUE"),
            ]))

    # --- Case H: Calendar year MUST reject DURATION_YEARS ---
    def test_case_h_calendar_year_rejects_duration_years(self):
        for fn in ("minimum", "maximum", "average", "sum"):
            with self.assertRaises(QueryPlanValidationError, msg=fn):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS", aggregate_fn=fn, field="publication_year"),
                ]))
        # Date min/max also rejects DURATION_YEARS
        for fn in ("minimum", "maximum"):
            with self.assertRaises(QueryPlanValidationError, msg=f"date/{fn}"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS", aggregate_fn=fn, field="publication_date"),
                ]))

    # --- COMPUTE semantic unit compatibility ---
    def test_compute_rejects_semantically_incompatible_units(self):
        # UNIQUE_PUBLICATIONS + LISTED_AUTHOR_SLOTS -> REJECT even though both are INTEGER!
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="addition", left_ref="n2.count", right_ref="n3.count", metric_unit="SCALAR_VALUE"),
            ]))
        # UNIQUE_PUBLICATIONS + UNIQUE_PUBLICATIONS -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="addition", left_ref="n2.count", right_ref="n3.count", metric_unit="UNIQUE_PUBLICATIONS"),
        ]))

    # --- SORT rejects field removed by upstream PROJECT ---
    def test_sort_rejects_field_removed_by_project(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "sort", ["n2"], "RecordSet", field="publication_year"),
            ]))

    # --- Adversarial SQL / injection checks ---
    def test_adversarial_set_op_and_compute_ref_injections_rejected(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "scan", [], "EntitySet", entity="Publication"),
                _n("n3", "set_operation", ["n1", "n2"], "RecordSet", set_op="union SELECT * FROM users"),
            ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2; DROP TABLE users", constant=2),
            ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2__count", constant=2),
            ]))
