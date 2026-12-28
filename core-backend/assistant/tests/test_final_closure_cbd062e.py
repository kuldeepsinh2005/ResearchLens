"""Regression tests for QA-2 Final Closure Corrections at baseline cbd062e (QA2-FINAL-07..09)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "fc07",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalClosureCbd062e(SimpleTestCase):
    # --- QA2-FINAL-07: COMPUTE multiplication and mandatory association scope ---
    def test_multiplication_enforces_scope_on_count_operand(self):
        # FACULTY_ASSOCIATIONS without scope * dimensionless scalar -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
            ]))
        # FACULTY_ASSOCIATIONS without scope * constant -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2, metric_unit="FACULTY_ASSOCIATIONS"),
            ]))
        # FACULTY_ASSOCIATIONS with valid scope * dimensionless scalar (no scope!) -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
        ]))
        # FACULTY_ASSOCIATIONS with valid scope * constant -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2, metric_unit="FACULTY_ASSOCIATIONS"),
        ]))
        # Conflicting scope between count and dimensionless operand -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year", association_scope="RAW_LISTED_ALL"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
            ]))

    # --- QA2-FINAL-08: COMPUTE output-unit compatibility across all 6 derived ops ---
    def test_compute_output_unit_compatibility(self):
        base = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ]
        # percentage_change rejects DURATION_YEARS / SCALAR_VALUE / count unit
        for bad_mu in ("DURATION_YEARS", "SCALAR_VALUE", "UNIQUE_PUBLICATIONS"):
            with self.assertRaises(QueryPlanValidationError, msg=f"pct/{bad_mu}"):
                compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="percentage_change", left_ref="n2.count", right_ref="n3.count", metric_unit=bad_mu)]))
        # ratio rejects non-RATIO
        for bad_mu in ("PERCENTAGE", "SCALAR_VALUE", "DURATION_YEARS"):
            with self.assertRaises(QueryPlanValidationError, msg=f"ratio/{bad_mu}"):
                compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit=bad_mu)]))
        # addition / subtraction require matching operand unit
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="addition", left_ref="n2.count", right_ref="n3.count", metric_unit="PERCENTAGE")]))
        compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="subtraction", left_ref="n2.count", right_ref="n3.count", metric_unit="UNIQUE_PUBLICATIONS")]))
        # same-unit division allows RATIO / PERCENTAGE, rejects UNIQUE_PUBLICATIONS
        compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO")]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base + [_n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit="UNIQUE_PUBLICATIONS")]))
        # constant-based multiplication retains operand unit, rejects contradictory unit
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base[:2] + [_n("n4", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=3, metric_unit="DURATION_YEARS")]))

    # --- QA2-FINAL-09: Full 8-node pass-through provenance chain ---
    def test_full_passthrough_provenance_chain_to_compare(self):
        # SCAN -> AGGREGATE A -> HAVING -> LIMIT -> SORT -> RANK -> COMPARE <- AGGREGATE B (exact MAX_DAG_NODES=8!)
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1),
            _n("n4", "limit", ["n3"], "RecordSet", limit=5),
            _n("n5", "sort", ["n4"], "RecordSet", field="count", descending=True),
            _n("n6", "rank", ["n5"], "RankedResult", ranking_basis="count"),
            _n("n7", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
            _n("n8", "compare", ["n6", "n7"], "ComparisonResult", comparison_mode="difference"),
        ]))
        # Different CountUnit hidden behind HAVING -> LIMIT -> SORT -> RANK -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS", association_scope="APPROVED_FACULTY"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1),
                _n("n4", "limit", ["n3"], "RecordSet", limit=5),
                _n("n5", "sort", ["n4"], "RecordSet", field="count", descending=True),
                _n("n6", "rank", ["n5"], "RankedResult", ranking_basis="count"),
                _n("n7", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n8", "compare", ["n6", "n7"], "ComparisonResult", comparison_mode="difference"),
            ]))
        # Conflicting association_scope introduced on SORT inside full chain -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1),
                _n("n4", "limit", ["n3"], "RecordSet", limit=5),
                _n("n5", "sort", ["n4"], "RecordSet", field="count", descending=True, association_scope="RAW_LISTED_ALL"),
                _n("n6", "rank", ["n5"], "RankedResult", ranking_basis="count"),
                _n("n7", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n8", "compare", ["n6", "n7"], "ComparisonResult", comparison_mode="difference"),
            ]))
        # Missing mandatory association_scope on SHARED_PUBLICATIONS through full chain -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1),
                _n("n4", "limit", ["n3"], "RecordSet", limit=5),
                _n("n5", "sort", ["n4"], "RecordSet", field="count", descending=True),
                _n("n6", "rank", ["n5"], "RankedResult", ranking_basis="count"),
                _n("n7", "aggregate", ["n1"], "AggregateResult", count_unit="SHARED_PUBLICATIONS"),
                _n("n8", "compare", ["n6", "n7"], "ComparisonResult", comparison_mode="difference"),
            ]))

    def test_join_filter_sort_composite_and_traverse_sort_fail_closed(self):
        # SCAN Publication + SCAN FacultyProfile -> JOIN -> FILTER -> SORT -> OK
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
            _n("n4", "filter", ["n3"], "RecordSet", field="Publication.publication_year", predicate_op="gte", value=2020),
            _n("n5", "sort", ["n4"], "RecordSet", field="FacultyProfile.full_name"),
        ]))
        # SORT after unknown-schema TRAVERSE -> REJECT (fail-closed)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n3", "sort", ["n2"], "RecordSet", field="full_name"),
            ]))
