"""Focused regression tests for QA-2 Final Correctness Corrections (VII) at baseline 5828882."""

import math

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import (
    FieldDataType,
    PredicateOperator,
    RelativeDateUnit,
    RelativeDateWindow,
    validate_predicate_operand,
)


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "vii",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2CorrectnessVII(SimpleTestCase):
    # --- 4.1 Relative-date unit compatibility with field granularity ---
    def test_relative_date_unit_granularity_compatibility(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        # publication_year (INTEGER, granularity="year"): only 'years' allowed
        compile_plan(_plan([
            scan,
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=3, relative_unit="years", relative_direction="past"),
        ]))
        for bad_unit in ("days", "months", "weeks"):
            with self.assertRaises(QueryPlanValidationError, msg=f"year/{bad_unit}") as ctx:
                compile_plan(_plan([
                    scan,
                    _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=3, relative_unit=bad_unit, relative_direction="past"),
                ]))
            if bad_unit in ("days", "months"):
                self.assertTrue(any("year-granularity" in e for e in ctx.exception.errors))

        # publication_date (DATE, granularity="day"): days, months, and years all valid
        for ok_unit in ("days", "months", "years"):
            compile_plan(_plan([
                scan,
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_date", predicate_op="gte", relative_amount=3, relative_unit=ok_unit, relative_direction="past"),
            ]))

    # --- 4.2 current_calendar_year requires amount == 1 ---
    def test_current_calendar_year_requires_amount_one(self):
        # Direct dataclass contract
        w = RelativeDateWindow(amount=1, unit=RelativeDateUnit.YEARS, direction="current_calendar_year")
        self.assertEqual(w.amount, 1)
        for bad_amt in (0, -1, 2, 5):
            with self.assertRaises(ValueError, msg=f"amount={bad_amt}"):
                RelativeDateWindow(amount=bad_amt, unit=RelativeDateUnit.YEARS, direction="current_calendar_year")

        # Via compile_plan()
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        compile_plan(_plan([
            scan,
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", relative_amount=1, relative_unit="years", relative_direction="current_calendar_year"),
        ]))
        for bad_amt in (0, -2, 2, 5):
            with self.assertRaises(QueryPlanValidationError, msg=f"plan_amt={bad_amt}"):
                compile_plan(_plan([
                    scan,
                    _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", relative_amount=bad_amt, relative_unit="years", relative_direction="current_calendar_year"),
                ]))

        # 'past' still permits multi-year rolling window
        compile_plan(_plan([
            scan,
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=5, relative_unit="years", relative_direction="past"),
        ]))

    # --- 4.3 Relative-date between rejected cleanly ---
    def test_relative_date_between_rejected_and_literal_between_preserved(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        for target_field in ("publication_year", "publication_date"):
            with self.assertRaises(QueryPlanValidationError, msg=f"between/{target_field}") as ctx:
                compile_plan(_plan([
                    scan,
                    _n("n2", "filter", ["n1"], "RecordSet", field=target_field, predicate_op="between", relative_amount=5, relative_unit="years", relative_direction="past"),
                ]))
            self.assertEqual(len(ctx.exception.errors), 1)
            self.assertIn("two explicit boundaries", ctx.exception.errors[0])

        # Literal between with two explicit bounds remains valid; invalid boundary types rejected
        compile_plan(_plan([
            scan,
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="between", value=[2020, 2024]),
        ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan,
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="between", value=["2020", 2024]),
            ]))

    # --- 4.4 No redundant ordinary operand errors for invalid relative-date expressions ---
    def test_invalid_relative_date_emits_no_redundant_operand_error(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        # Partial relative args -> ONLY relative date error, NOT "operand does not match field type integer"
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_plan(_plan([
                scan,
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=5),
            ]))
        self.assertEqual(len(ctx.exception.errors), 1)
        self.assertIn("requires all three", ctx.exception.errors[0])
        self.assertFalse(any("does not match field type" in e for e in ctx.exception.errors))

        # Granularity mismatch -> ONLY granularity error, NOT ordinary operand error
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_plan(_plan([
                scan,
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=6, relative_unit="months", relative_direction="past"),
            ]))
        self.assertEqual(len(ctx.exception.errors), 1)
        self.assertIn("year-granularity", ctx.exception.errors[0])

        # Independent error (disallowed field + invalid relative window) still reports BOTH
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"),
                _n("n2", "filter", ["n1"], "RecordSet", field="approval_status", predicate_op="eq", relative_amount=2),
            ]))
        self.assertTrue(any("visibility" in e for e in ctx.exception.errors))
        self.assertTrue(any("requires all three" in e for e in ctx.exception.errors))

    # --- 4.5 Huge integer finite-number validation (no OverflowError) ---
    def test_huge_integer_finite_number_validation(self):
        huge = 10 ** 10000
        # expressions.py FLOAT predicate validation
        self.assertEqual(validate_predicate_operand(PredicateOperator.EQ, huge, FieldDataType.FLOAT, nullable=False), [])
        self.assertEqual(validate_predicate_operand(PredicateOperator.EQ, 42, FieldDataType.FLOAT, nullable=False), [])
        self.assertEqual(validate_predicate_operand(PredicateOperator.EQ, 3.14, FieldDataType.FLOAT, nullable=False), [])
        for bad in (float("nan"), math.inf, -math.inf, True, False):
            self.assertTrue(validate_predicate_operand(PredicateOperator.EQ, bad, FieldDataType.FLOAT, nullable=False), msg=f"float/{bad!r}")

        # structural.py numeric constant validation via compile_plan()
        base = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ]
        compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=huge, metric_unit="UNIQUE_PUBLICATIONS")]))
        compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=5, metric_unit="UNIQUE_PUBLICATIONS")]))
        compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2.5, metric_unit="UNIQUE_PUBLICATIONS")]))
        for bad_c in (float("nan"), math.inf, -math.inf, True, False):
            with self.assertRaises(QueryPlanValidationError, msg=f"const/{bad_c!r}"):
                compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=bad_c, metric_unit="UNIQUE_PUBLICATIONS")]))

    # --- Section 5: JOIN and cumulative traversal depth ---
    def test_join_and_cumulative_traversal_depth(self):
        scan_pub = _n("n1", "scan", [], "EntitySet", entity="Publication")
        scan_dept = _n("n3", "scan", [], "EntitySet", entity="Department")

        # 1. Simple traversal (depth 1) -> accepted
        compile_plan(_plan([
            scan_pub,
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
        ]))

        # 2. Direct chain: depth 1 -> depth 1 = 2 (valid at max) -> accepted; 1 -> 2 = 3 -> rejected
        compile_plan(_plan([
            scan_pub,
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            _n("n3", "traverse", ["n2"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=1),
        ]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan_pub,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
                _n("n3", "traverse", ["n2"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=2),
            ]))

        # 3. Traversal(1) -> JOIN(faculty_department) -> Traversal(1): depth 1 + 1 + 1 = 3 -> rejected
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_plan(_plan([
                scan_pub,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
                scan_dept,
                _n("n4", "join", ["n2", "n3"], "RecordSet", relationship="faculty_department", direction="forward", join_mode="inner"),
                _n("n5", "traverse", ["n4"], "RelationshipSet", relationship="faculty_department", direction="reverse", depth=1),
            ]))
        self.assertTrue(any("cumulative traversal depth 3" in e for e in ctx.exception.errors))

        # 4. JOIN of two independent traversal(1) branches: max(1, 1) + 1 = 2 <= MAX_TRAVERSAL_DEPTH -> accepted
        compile_plan(_plan([
            scan_pub,
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            _n("n3", "traverse", ["n1"], "RelationshipSet", relationship="listed_authors", direction="forward", depth=1),
            _n("n4", "join", ["n2", "n3"], "RecordSet", relationship="coauthored_with_listed", direction="forward", join_mode="inner"),
        ]))

        # 5. Path exceeding max depth at JOIN itself: traverse(2) -> join = 3 -> rejected
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_plan(_plan([
                scan_pub,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=2),
                scan_dept,
                _n("n4", "join", ["n2", "n3"], "RecordSet", relationship="faculty_department", direction="forward", join_mode="inner"),
            ]))
        self.assertTrue(any("cumulative traversal depth 3" in e for e in ctx.exception.errors))

        # 6. Valid path exactly at max depth: traverse(1) -> join(faculty_department) = 2 -> accepted
        compile_plan(_plan([
            scan_pub,
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            scan_dept,
            _n("n4", "join", ["n2", "n3"], "RecordSet", relationship="faculty_department", direction="forward", join_mode="inner"),
        ]))
