"""Comprehensive compile_plan() tests for QA2-FINAL-10..13 (COMPUTE output-unit, division, ratio & constant contracts)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "compute_contracts",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestComputeUnitContracts(SimpleTestCase):
    def _two_count_nodes(self, left_unit="UNIQUE_PUBLICATIONS", right_unit="UNIQUE_PUBLICATIONS", left_scope=None, right_scope=None):
        l_args = {"count_unit": left_unit}
        r_args = {"count_unit": right_unit}
        if left_scope is not None:
            l_args["association_scope"] = left_scope
        if right_scope is not None:
            r_args["association_scope"] = right_scope
        return [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", **l_args),
            _n("n3", "aggregate", ["n1"], "AggregateResult", **r_args),
        ]

    def _ratio_node(self, nid="n4", scan_id="n1", scope=None):
        a = _n(f"{nid}_a", "aggregate", [scan_id], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", **({"association_scope": scope} if scope else {}))
        b = _n(f"{nid}_b", "aggregate", [scan_id], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", **({"association_scope": scope} if scope else {}))
        r = _n(nid, "compute", [f"{nid}_a", f"{nid}_b"], "ScalarResult", derived_op="ratio", left_ref=f"{nid}_a.count", right_ref=f"{nid}_b.count", metric_unit="RATIO")
        return [a, b, r]

    # --- A. QA2-FINAL-10: Missing metric_unit rejected for ALL 6 derived_op values ---
    def test_missing_metric_unit_rejected_for_all_six_derived_ops(self):
        base_same = self._two_count_nodes()
        # Ref-based: all 6 ops omit metric_unit -> REJECT
        for dop in ("addition", "subtraction", "division", "ratio", "percentage_change"):
            with self.assertRaises(QueryPlanValidationError, msg=f"ref/{dop} missing metric_unit"):
                compile_plan(_plan(base_same + [
                    _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op=dop, left_ref="n2.count", right_ref="n3.count"),
                ]))
        # multiplication ref-based (count * dimensionless scalar) omitting metric_unit -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="ref/multiplication missing metric_unit"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.average"),
            ]))
        # Explicit metric_unit=None also rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_same + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="addition", left_ref="n2.count", right_ref="n3.count", metric_unit=None),
            ]))
        # Invalid metric_unit rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_same + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="addition", left_ref="n2.count", right_ref="n3.count", metric_unit="NOT_A_UNIT"),
            ]))

    # --- B. QA2-FINAL-11: Complete division compatibility matrix ---
    def test_division_supported_combinations_and_output_units(self):
        # 1. Same CountUnit / same CountUnit -> RATIO or PERCENTAGE allowed; others rejected
        base_cc = self._two_count_nodes("UNIQUE_PUBLICATIONS", "UNIQUE_PUBLICATIONS")
        for ok_mu in ("RATIO", "PERCENTAGE"):
            compile_plan(_plan(base_cc + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit=ok_mu),
            ]))
        for bad_mu in ("UNIQUE_PUBLICATIONS", "SCALAR_VALUE", "DURATION_YEARS"):
            with self.assertRaises(QueryPlanValidationError, msg=f"cc_div/{bad_mu}"):
                compile_plan(_plan(base_cc + [
                    _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit=bad_mu),
                ]))

        # 2. Same MetricUnit / same MetricUnit -> RATIO or PERCENTAGE allowed; others rejected
        base_mm = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="maximum", field="publication_year"),
        ]
        for ok_mu in ("RATIO", "PERCENTAGE"):
            compile_plan(_plan(base_mm + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.average", right_ref="n3.maximum", metric_unit=ok_mu),
            ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_mm + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.average", right_ref="n3.maximum", metric_unit="SCALAR_VALUE"),
            ]))

        # 3. CountUnit / dimensionless MetricUnit -> CountUnit allowed; others rejected
        #    (and scope-required count operand succeeds with scope even when dimensionless scalar has no scope)
        base_cd = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
        ]
        compile_plan(_plan(base_cd + [
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
        ]))
        for bad_mu in ("RATIO", "PERCENTAGE", "SCALAR_VALUE", "UNIQUE_PUBLICATIONS"):
            with self.assertRaises(QueryPlanValidationError, msg=f"cd_div/{bad_mu}"):
                compile_plan(_plan(base_cd + [
                    _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.average", metric_unit=bad_mu),
                ]))

        # Also test CountUnit / RATIO (dimensionless ratio emitted by upstream compute)
        ratio_nodes = self._ratio_node(nid="n5", scan_id="n1")
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            *ratio_nodes,
            _n("n6", "compute", ["n2", "n5"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n5.value", metric_unit="UNIQUE_PUBLICATIONS"),
        ]))

    def test_division_unsupported_combinations_and_scope_errors(self):
        # 4. Dimensionless MetricUnit / CountUnit -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="dim/count"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.average", right_ref="n3.count", metric_unit="RATIO"),
            ]))

        # 5. Different CountUnits -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="diff_counts"):
            compile_plan(_plan(self._two_count_nodes("UNIQUE_PUBLICATIONS", "LISTED_AUTHOR_SLOTS") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))

        # 6. CountUnit / non-dimensionless MetricUnit (e.g. count-named MetricUnit from upstream compute) -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="count/non_dim_metric"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "compute", ["n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.count", constant=2, metric_unit="LISTED_AUTHOR_SLOTS"),
                _n("n5", "compute", ["n2", "n4"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n4.value", metric_unit="RATIO"),
            ]))

        # 7. Different MetricUnits (SCALAR_VALUE / RATIO) -> REJECT
        ratio_nodes = self._ratio_node(nid="n5", scan_id="n1")
        with self.assertRaises(QueryPlanValidationError, msg="diff_metrics"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                *ratio_nodes,
                _n("n6", "compute", ["n2", "n5"], "ScalarResult", derived_op="division", left_ref="n2.average", right_ref="n5.value", metric_unit="RATIO"),
            ]))

        # 8. Non-dimensionless MetricUnit / CountUnit -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="non_dim_metric/count"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2, metric_unit="LISTED_AUTHOR_SLOTS"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n5", "compute", ["n3", "n4"], "ScalarResult", derived_op="division", left_ref="n3.value", right_ref="n4.count", metric_unit="RATIO"),
            ]))

        # Scope checks: missing required scope on same-unit division -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="div_missing_required_scope"):
            compile_plan(_plan(self._two_count_nodes("FACULTY_ASSOCIATIONS", "FACULTY_ASSOCIATIONS") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))
        # Mismatched scopes on same-unit division -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="div_mismatched_scope"):
            compile_plan(_plan(self._two_count_nodes("UNIQUE_PUBLICATIONS", "UNIQUE_PUBLICATIONS", "APPROVED_FACULTY", "RAW_LISTED_ALL") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))
        # Count / dimensionless with missing required scope on count -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="div_cd_missing_required_scope"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
            ]))
        # Count / dimensionless with conflicting scope on scalar -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="div_cd_conflicting_scope"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year", association_scope="RAW_LISTED_ALL"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="division", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
            ]))

    # --- C. QA2-FINAL-12: Complete ratio compatibility matrix ---
    def test_ratio_supported_and_unsupported_combinations(self):
        # 1. Same CountUnit -> OK with RATIO; rejected with non-RATIO
        base_cc = self._two_count_nodes("UNIQUE_PUBLICATIONS", "UNIQUE_PUBLICATIONS")
        compile_plan(_plan(base_cc + [
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
        ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan(base_cc + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="PERCENTAGE"),
            ]))

        # 2. Same MetricUnit -> OK with RATIO
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="maximum", field="publication_year"),
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.average", right_ref="n3.maximum", metric_unit="RATIO"),
        ]))

        # 3. Different CountUnits -> REJECT even with metric_unit=RATIO
        with self.assertRaises(QueryPlanValidationError, msg="ratio_diff_counts"):
            compile_plan(_plan(self._two_count_nodes("UNIQUE_PUBLICATIONS", "LISTED_AUTHOR_SLOTS") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))

        # 4. Different MetricUnits -> REJECT even with metric_unit=RATIO
        ratio_nodes = self._ratio_node(nid="n5", scan_id="n1")
        with self.assertRaises(QueryPlanValidationError, msg="ratio_diff_metrics"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                *ratio_nodes,
                _n("n6", "compute", ["n2", "n5"], "ScalarResult", derived_op="ratio", left_ref="n2.average", right_ref="n5.value", metric_unit="RATIO"),
            ]))

        # 5. CountUnit vs MetricUnit -> REJECT even with metric_unit=RATIO
        with self.assertRaises(QueryPlanValidationError, msg="ratio_count_vs_metric"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.average", metric_unit="RATIO"),
            ]))

        # 6. Association scope mismatch / missing required scope -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="ratio_missing_required_scope"):
            compile_plan(_plan(self._two_count_nodes("FACULTY_ASSOCIATIONS", "FACULTY_ASSOCIATIONS") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))
        with self.assertRaises(QueryPlanValidationError, msg="ratio_mismatched_scope"):
            compile_plan(_plan(self._two_count_nodes("UNIQUE_PUBLICATIONS", "UNIQUE_PUBLICATIONS", "APPROVED_FACULTY", "RAW_LISTED_ALL") + [
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))

        # 7. Missing provenance (GROUP node has no unit metadata) -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="ratio_missing_provenance"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="ratio", left_ref="n2.count", right_ref="n3.count", metric_unit="RATIO"),
            ]))

        # 8. Constant-based ratio -> REJECT
        with self.assertRaises(QueryPlanValidationError, msg="ratio_constant"):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="ratio", left_ref="n2.count", constant=2, metric_unit="RATIO"),
            ]))

    # --- D. QA2-FINAL-13: Constant-based computations across all 6 derived ops ---
    def test_constant_based_compute_all_six_derived_ops(self):
        base = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ]
        # Supported 4 ops: addition, subtraction, multiplication, division
        for dop in ("addition", "subtraction", "multiplication", "division"):
            # 1. Valid supported combination (matching operand unit)
            compile_plan(_plan(base + [
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit="UNIQUE_PUBLICATIONS"),
            ]))
            # 2. Incompatible output unit -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/bad_unit"):
                compile_plan(_plan(base + [
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit="PERCENTAGE"),
                ]))
            # 3. Missing required metric_unit -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/missing_unit"):
                compile_plan(_plan(base + [
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2),
                ]))
            # 4. Unsupported operand provenance (missing unit from GROUP) -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/missing_provenance"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit="UNIQUE_PUBLICATIONS"),
                ]))
            # 4b. Missing mandatory association scope on count operand -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/missing_required_scope"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit="FACULTY_ASSOCIATIONS"),
                ]))
            # 5. Invalid constant values (bool, string) -> REJECT
            for bad_const in (True, False, "2"):
                with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/bad_const={bad_const!r}"):
                    compile_plan(_plan(base + [
                        _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=bad_const, metric_unit="UNIQUE_PUBLICATIONS"),
                    ]))

        # Explicitly unsupported 2 ops with constant: ratio, percentage_change
        for dop, expected_mu in (("ratio", "RATIO"), ("percentage_change", "PERCENTAGE")):
            # Even with expected metric_unit -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/unsupported"):
                compile_plan(_plan(base + [
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit=expected_mu),
                ]))
            # Incompatible output unit -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/bad_unit"):
                compile_plan(_plan(base + [
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2, metric_unit="SCALAR_VALUE"),
                ]))
            # Missing metric_unit -> REJECT
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/missing_unit"):
                compile_plan(_plan(base + [
                    _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=2),
                ]))
            # Bool / string constant -> REJECT
            for bad_const in (True, "2"):
                with self.assertRaises(QueryPlanValidationError, msg=f"const/{dop}/bad_const={bad_const!r}"):
                    compile_plan(_plan(base + [
                        _n("n3", "compute", ["n2"], "ScalarResult", derived_op=dop, left_ref="n2.count", constant=bad_const, metric_unit=expected_mu),
                    ]))

    # --- E. Provenance conflict rejection inside COMPUTE ---
    def test_compute_rejects_operand_provenance_conflict(self):
        # Pass-through HAVING introducing conflicting association_scope on left operand -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1, association_scope="RAW_LISTED_ALL"),
                _n("n4", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n5", "compute", ["n3", "n4"], "ScalarResult", derived_op="ratio", left_ref="n3.count", right_ref="n4.count", metric_unit="RATIO"),
            ]))
        # Constant-based compute with conflicting provenance on left operand -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", association_scope="APPROVED_FACULTY"),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=1, association_scope="RAW_LISTED_ALL"),
                _n("n4", "compute", ["n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.count", constant=2, metric_unit="UNIQUE_PUBLICATIONS"),
            ]))

    # --- F. Multiplication MetricUnit & symmetry compatibility (post-c376316) ---
    def test_multiplication_metric_unit_preservation_positive_cases(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        dur = _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS")
        scl = _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year")
        scl2 = _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="maximum", field="publication_year")
        cnt = _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="APPROVED_FACULTY")

        # DURATION_YEARS * SCALAR_VALUE -> DURATION_YEARS (both orders)
        compile_plan(_plan([
            scan, dur, scl,
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.duration_years", right_ref="n3.average", metric_unit="DURATION_YEARS"),
        ]))
        compile_plan(_plan([
            scan, dur, scl,
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.average", right_ref="n2.duration_years", metric_unit="DURATION_YEARS"),
        ]))

        # SCALAR_VALUE * SCALAR_VALUE -> SCALAR_VALUE
        compile_plan(_plan([
            scan, scl2,
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.average", right_ref="n3.maximum", metric_unit="SCALAR_VALUE"),
        ]))

        # CountUnit * SCALAR_VALUE -> CountUnit (both orders; dimensionless scalar requires no scope)
        compile_plan(_plan([
            scan, cnt, scl,
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", right_ref="n3.average", metric_unit="FACULTY_ASSOCIATIONS"),
        ]))
        compile_plan(_plan([
            scan, cnt, scl,
            _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.average", right_ref="n2.count", metric_unit="FACULTY_ASSOCIATIONS"),
        ]))

    def test_multiplication_metric_unit_preservation_negative_cases(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        dur = _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS")
        dur2 = _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS")
        scl = _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year")

        # DURATION_YEARS * SCALAR_VALUE -> SCALAR_VALUE -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, scl,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.duration_years", right_ref="n3.average", metric_unit="SCALAR_VALUE"),
            ]))
        # SCALAR_VALUE * DURATION_YEARS -> RATIO -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, scl,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.average", right_ref="n2.duration_years", metric_unit="RATIO"),
            ]))
        # SCALAR_VALUE * DURATION_YEARS -> SCALAR_VALUE -> REJECT (symmetric check)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, scl,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n3.average", right_ref="n2.duration_years", metric_unit="SCALAR_VALUE"),
            ]))
        # DURATION_YEARS * SCALAR_VALUE -> unsupported output MetricUnit (PERCENTAGE) -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, scl,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.duration_years", right_ref="n3.average", metric_unit="PERCENTAGE"),
            ]))
        # SCALAR_VALUE * SCALAR_VALUE -> unsupported non-dimensionless output (DURATION_YEARS) -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan,
                _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
                _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="maximum", field="publication_year"),
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.average", right_ref="n3.maximum", metric_unit="DURATION_YEARS"),
            ]))
        # Two non-dimensionless MetricUnits (DURATION_YEARS * DURATION_YEARS) -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, dur2,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.duration_years", right_ref="n3.duration_years", metric_unit="DURATION_YEARS"),
            ]))
        # Missing mandatory association scope on CountUnit (both operand orders) -> REJECT
        cnt_unscoped = _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS")
        for l_ref, r_ref in (("n2.count", "n3.average"), ("n3.average", "n2.count")):
            with self.assertRaises(QueryPlanValidationError, msg=f"unscoped/{l_ref}*{r_ref}"):
                compile_plan(_plan([
                    scan, cnt_unscoped, scl,
                    _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref=l_ref, right_ref=r_ref, metric_unit="FACULTY_ASSOCIATIONS"),
                ]))
        # Conflicting non-null association scopes on MetricUnit * MetricUnit (both orders) -> REJECT
        dur_app = _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS", association_scope="APPROVED_FACULTY")
        scl_raw = _n("n3", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year", association_scope="RAW_LISTED_ALL")
        for l_ref, r_ref in (("n2.duration_years", "n3.average"), ("n3.average", "n2.duration_years")):
            with self.assertRaises(QueryPlanValidationError, msg=f"conflict/{l_ref}*{r_ref}"):
                compile_plan(_plan([
                    scan, dur_app, scl_raw,
                    _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref=l_ref, right_ref=r_ref, metric_unit="DURATION_YEARS"),
                ]))
        # Missing output metric_unit on DURATION_YEARS * SCALAR_VALUE -> REJECT
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan, dur, scl,
                _n("n4", "compute", ["n2", "n3"], "ScalarResult", derived_op="multiplication", left_ref="n2.duration_years", right_ref="n3.average"),
            ]))
