"""Adversarial regression tests for QA-2 Final Contract Cleanup (baseline 3181526)."""

import math

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.expressions import (
    FieldDataType,
    PredicateOperator,
    blank_semantics_description,
    validate_predicate_operand,
)
from assistant.registries import get_field, get_relationship
from assistant.types import AssociationScope, AuthorRole, AuthorType, DomainState, ResultType


def _plan(nodes, output_node_id=None, domain_state="IN_DOMAIN_ANSWERABLE"):
    return {
        "plan_id": "cleanup",
        "domain_state": domain_state,
        "output_node_id": output_node_id if output_node_id is not None else (nodes[-1]["id"] if nodes else None),
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalContractCleanup(SimpleTestCase):
    # --- 1. GROUP schema propagation for SORT ---
    def test_group_schema_propagation_to_sort(self):
        # Group by publication_year -> sort by publication_year: accepted
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
            _n("n3", "sort", ["n2"], "RecordSet", field="publication_year", descending=True),
        ]))
        # Group by publication_year -> sort by non-grouped title: rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "sort", ["n2"], "RecordSet", field="title"),
            ]))

    # --- 2. RelativeDateWindow validation and FILTER integration ---
    def test_relative_date_window_positive_cases(self):
        for target_field in ("publication_year", "publication_date"):
            for pred_op in ("eq", "neq", "gt", "gte", "lt", "lte", "between"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n(
                        "n2",
                        "filter",
                        ["n1"],
                        "RecordSet",
                        field=target_field,
                        predicate_op=pred_op,
                        relative_amount=5,
                        relative_unit="years",
                        relative_direction="past",
                    ),
                ]))

    def test_relative_date_window_negative_cases(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        # Partial arguments
        for partial in (
            {"relative_amount": 5},
            {"relative_amount": 5, "relative_unit": "years"},
            {"relative_unit": "years", "relative_direction": "past"},
            {"relative_amount": 5, "relative_direction": "past"},
        ):
            with self.assertRaises(QueryPlanValidationError, msg=f"partial={partial}"):
                compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", **partial)]))
        # Invalid unit or direction
        for bad_unit in ("decades", "weeks", ""):
            with self.assertRaises(QueryPlanValidationError, msg=f"unit={bad_unit!r}"):
                compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=5, relative_unit=bad_unit, relative_direction="past")]))
        for bad_dir in ("future", "last", ""):
            with self.assertRaises(QueryPlanValidationError, msg=f"dir={bad_dir!r}"):
                compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=5, relative_unit="years", relative_direction=bad_dir)]))
        # Zero, negative, or boolean amount
        for bad_amt in (0, -3, True, False):
            with self.assertRaises(QueryPlanValidationError, msg=f"amt={bad_amt!r}"):
                compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", relative_amount=bad_amt, relative_unit="years", relative_direction="past")]))
        # Simultaneous literal value + relative window
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="gte", value=2020, relative_amount=5, relative_unit="years", relative_direction="past")]))
        # Unsupported target fields (STRING, non-year INTEGER)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="title", predicate_op="eq", relative_amount=5, relative_unit="years", relative_direction="past")]))
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"),
                _n("n2", "filter", ["n1"], "RecordSet", field="author_position", predicate_op="gte", relative_amount=2, relative_unit="years", relative_direction="past"),
            ]))
        # Incompatible predicate operators
        for bad_op in ("is_null", "is_not_null", "is_blank", "is_not_blank", "contains", "starts_with", "in", "not_in"):
            with self.assertRaises(QueryPlanValidationError, msg=f"op={bad_op}"):
                compile_plan(_plan([scan, _n("n2", "filter", ["n1"], "RecordSet", field="publication_date", predicate_op=bad_op, relative_amount=5, relative_unit="years", relative_direction="past")]))

    # --- 3. Empty plans for non-answerable DomainState values ---
    def test_non_answerable_domain_states_require_empty_plans(self):
        non_answerable = (
            DomainState.OUT_OF_DOMAIN.value,
            DomainState.IN_DOMAIN_UNAVAILABLE_DATA.value,
            DomainState.IN_DOMAIN_RESTRICTED_NON_PUBLIC.value,
            DomainState.IN_DOMAIN_RESTRICTED_SENSITIVE.value,
        )
        for state in non_answerable:
            # Empty nodes + null output_node_id -> accepted and immutable
            plan = compile_plan({"plan_id": f"empty_{state}", "domain_state": state, "output_node_id": None, "nodes": []})
            self.assertEqual(plan.nodes, ())
            self.assertEqual(plan.topological_order, ())
            self.assertIsNone(plan.output_node_id)
            self.assertEqual(plan.domain_state.value, state)
            self.assertIsNone(plan.to_dict()["output_node_id"])
            # Non-empty nodes -> rejected
            with self.assertRaises(QueryPlanValidationError, msg=f"{state}/non_empty"):
                compile_plan({"plan_id": "bad", "domain_state": state, "output_node_id": None, "nodes": [_n("n1", "scan", [], "EntitySet", entity="Publication")]})
            # Non-null output_node_id -> rejected
            with self.assertRaises(QueryPlanValidationError, msg=f"{state}/non_null_out"):
                compile_plan({"plan_id": "bad", "domain_state": state, "output_node_id": "n1", "nodes": []})

        # IN_DOMAIN_ANSWERABLE: empty nodes and missing output rejected; valid DAG accepted
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({"plan_id": "ans_empty", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": None, "nodes": []})
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({"plan_id": "ans_no_out", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": None, "nodes": [_n("n1", "scan", [], "EntitySet", entity="Publication")]})
        ok = compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="Publication")]))
        self.assertEqual(ok.output_node_id, "n1")

    # --- 4. Per-operation allowed argument keys ---
    def test_per_operation_allowed_argument_keys(self):
        # SCAN with non-null limit -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="Publication", limit=5)]))
        # AGGREGATE with non-null group_by -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", group_by=["publication_year"]),
            ]))
        # FILTER with non-null depth -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", value=2024, depth=1),
            ]))
        # COMPUTE with non-null count_unit -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
                _n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2, count_unit="UNIQUE_PUBLICATIONS", metric_unit="UNIQUE_PUBLICATIONS"),
            ]))
        # Explicit null unused arguments remain allowed (Ollama flat JSON compatibility)
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication", limit=None, group_by=None, depth=None, count_unit=None),
        ]))

    # --- 5. External co-author relationship modelling ---
    def test_collaboration_relationships_metadata(self):
        internal = get_relationship("coauthored_with")
        self.assertIsNotNone(internal)
        self.assertEqual(internal.source_entity, "FacultyProfile")
        self.assertEqual(internal.target_entity, "FacultyProfile")
        self.assertEqual(internal.association_scope, AssociationScope.BOTH_SEPARATED)
        self.assertEqual(internal.default_author_scope, "DDU_FACULTY")
        self.assertEqual(internal.default_rank_by, "RAW_WITH_APPROVED")
        self.assertEqual(internal.supported_author_types, frozenset({AuthorType.DDU_FACULTY}))

        listed = get_relationship("coauthored_with_listed")
        self.assertIsNotNone(listed)
        self.assertEqual(listed.source_entity, "FacultyProfile")
        self.assertEqual(listed.target_entity, "PublicationAuthor")
        self.assertEqual(listed.direction, "forward")
        self.assertEqual(listed.allowed_directions, frozenset({"forward"}))
        self.assertEqual(listed.cardinality, "many_to_many")
        self.assertEqual(listed.association_scope, AssociationScope.RAW_LISTED_ALL)
        self.assertEqual(listed.dedup_key, "source_faculty_id,publication_id,partner_key")
        self.assertEqual(listed.result_type, ResultType.RELATIONSHIP_SET)
        self.assertEqual(listed.supported_author_roles, frozenset({AuthorRole.FIRST, AuthorRole.LAST, AuthorRole.ANY}))
        self.assertEqual(listed.supported_author_types, frozenset({AuthorType.DDU_FACULTY, AuthorType.EXTERNAL_AUTHOR}))
        self.assertEqual(listed.default_author_scope, "ALL")
        self.assertEqual(listed.default_rank_by, "RAW_WITH_APPROVED")
        self.assertIn("NEVER promoted", " ".join(listed.visibility_constraints))

    # --- 6. Cumulative traversal depth enforcement ---
    def test_cumulative_traversal_depth(self):
        scan = _n("n1", "scan", [], "EntitySet", entity="Publication")
        # depth 1 -> depth 1 = 2 <= MAX_TRAVERSAL_DEPTH -> accepted
        compile_plan(_plan([
            scan,
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            _n("n3", "traverse", ["n2"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=1),
        ]))
        # depth 1 -> depth 2 = 3 -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
                _n("n3", "traverse", ["n2"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=2),
            ]))
        # depth 2 -> depth 2 = 4 -> rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=2),
                _n("n3", "traverse", ["n2"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=2),
            ]))
        # Intervening non-TRAVERSE filter must not reset cumulative depth (1 -> filter -> 2 = 3 -> rejected)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                scan,
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
                _n("n3", "filter", ["n2"], "RecordSet", field="FacultyProfile.full_name", predicate_op="contains", value="A"),
                _n("n4", "traverse", ["n3"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=2),
            ]))

    # --- 7. Finite floats, UUID validation, and blank semantics ---
    def test_finite_floats_uuid_validation_and_enum_blank_semantics(self):
        # FLOAT rejects bool, NaN, +Inf, -Inf; accepts finite float/int
        for bad in (True, False, float("nan"), math.inf, -math.inf):
            self.assertTrue(validate_predicate_operand(PredicateOperator.EQ, bad, FieldDataType.FLOAT, nullable=False), msg=f"bad_float={bad!r}")
        self.assertEqual(validate_predicate_operand(PredicateOperator.EQ, 3.14, FieldDataType.FLOAT, nullable=False), [])

        # Numeric constants reject bool, NaN, +Inf, -Inf; accept finite numeric constant
        base = [
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ]
        for bad_c in (True, False, float("nan"), math.inf, -math.inf):
            with self.assertRaises(QueryPlanValidationError, msg=f"bad_const={bad_c!r}"):
                compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=bad_c, metric_unit="UNIQUE_PUBLICATIONS")]))
        compile_plan(_plan(base + [_n("n3", "compute", ["n2"], "ScalarResult", derived_op="multiplication", left_ref="n2.count", constant=2.5, metric_unit="UNIQUE_PUBLICATIONS")]))

        # UUID accepts valid UUID strings and rejects malformed strings
        valid_uuid = "12345678-1234-5678-1234-567812345678"
        self.assertEqual(validate_predicate_operand(PredicateOperator.EQ, valid_uuid, FieldDataType.UUID, nullable=False), [])
        for bad_uuid in ("not-a-uuid", "", "12345", 123):
            self.assertTrue(validate_predicate_operand(PredicateOperator.EQ, bad_uuid, FieldDataType.UUID, nullable=False), msg=f"bad_uuid={bad_uuid!r}")

        # ENUM blank_semantics_description must match validator (must NOT claim is_blank support)
        enum_desc = blank_semantics_description(FieldDataType.ENUM, True)
        self.assertIn("is_blank applies only to strings/lists", enum_desc)
        self.assertTrue(validate_predicate_operand(PredicateOperator.IS_BLANK, None, FieldDataType.ENUM, nullable=True))

    # --- 8. Aggregation capability corrections ---
    def test_aggregation_capabilities_and_non_numeric_restrictions(self):
        # Enabled for scalar categorical STRING fields
        self.assertTrue(get_field("Publication", "publisher").aggregatable)
        self.assertTrue(get_field("FacultyProfile", "designation").aggregatable)
        # Kept False for JSON list and sparse comma-separated free-text fields
        self.assertFalse(get_field("Publication", "keywords").aggregatable)
        self.assertFalse(get_field("FacultyProfile", "research_interests").aggregatable)
        # sortable unchanged
        self.assertTrue(get_field("Publication", "publisher").sortable)
        self.assertFalse(get_field("Publication", "keywords").sortable)
        self.assertTrue(get_field("FacultyProfile", "designation").sortable)
        self.assertTrue(get_field("FacultyProfile", "research_interests").sortable)

        # GROUP and COUNT_DISTINCT accepted on publisher and designation
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["publisher"]),
        ]))
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_MEMBERS", aggregate_fn="count_distinct", field="designation"),
        ]))
        # SUM and AVERAGE rejected on non-numeric STRING fields
        for fn in ("sum", "average"):
            with self.assertRaises(QueryPlanValidationError, msg=f"publisher/{fn}"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="Publication"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn=fn, field="publisher"),
                ]))
            with self.assertRaises(QueryPlanValidationError, msg=f"designation/{fn}"):
                compile_plan(_plan([
                    _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
                    _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn=fn, field="designation"),
                ]))
