"""Regression tests for QA-2 Final Correctness Hardening (Corrections 1–6)."""

from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.ir import QueryNode, QueryPlan
from assistant.types import (
    CallerScope,
    CountUnit,
    DomainState,
    MetricSpec,
    MetricUnit,
    ObservationStatus,
    OperationType,
    ProvenanceEnvelope,
    ResultType,
)


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "fh",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA2FinalHardening(SimpleTestCase):
    # --- Correction 1: Strict exclusive metric semantics ---
    def test_both_count_and_metric_unit_rejected(self):
        with self.assertRaises(ValueError):
            MetricSpec("ambig", count_unit=CountUnit.UNIQUE_PUBLICATIONS, metric_unit=MetricUnit.PERCENTAGE)
        with self.assertRaises(ValueError):
            ProvenanceEnvelope(
                operation_id="n1",
                operation_type=OperationType.AGGREGATE,
                result_type=ResultType.AGGREGATE_RESULT,
                status=ObservationStatus.OK,
                count_unit=CountUnit.UNIQUE_PUBLICATIONS,
                metric_unit=MetricUnit.PERCENTAGE,
            )
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS", metric_unit="PERCENTAGE"),
            ]))

    # --- Correction 2: Typed aggregate aliases & having ---
    def test_having_resolves_actual_upstream_alias_and_float_type(self):
        # Valid fractional average
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn="average", field="publication_year"),
            _n("n3", "having", ["n2"], "GroupedResult", field="average", predicate_op="gt", value=2.5),
        ]))
        # Unproduced alias 'average' on a group node (only produces 'count') rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "having", ["n2"], "GroupedResult", field="average", predicate_op="gt", value=2.5),
            ]))
        # Integer count rejects float operand
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
                _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=2.5),
            ]))
        # Valid integer count
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
            _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=2),
        ]))

    # --- Correction 3: Relationship endpoint & input compatibility ---
    def test_traverse_and_join_enforce_relationship_endpoints(self):
        # Valid forward Publication -> approved_faculty
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
        ]))
        # Valid reverse FacultyProfile -> approved_faculty
        compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="reverse", depth=1),
        ]))
        # Invalid starting entity (Department cannot traverse approved_faculty forward)
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Department"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            ]))
        # Join with unrelated entity pair rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Department"),
                _n("n2", "scan", [], "EntitySet", entity="Publication"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
            ]))
        # Join with reversed inputs when direction is forward rejected
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n2", "scan", [], "EntitySet", entity="Publication"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", direction="forward", join_mode="inner"),
            ]))

    # --- Correction 4: Visibility enforcement & untrusted caller scope ---
    def test_visibility_requirement_and_untrusted_scope_rejected(self):
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="PublicationAuthor"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["approval_status"]),
            ]))
        bad = _plan([_n("n1", "scan", [], "EntitySet", entity="Publication")])
        bad["caller_scope"] = {"mode": "SUPER_ADMIN"}
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(bad)

    # --- Correction 5: Direct dataclass construction deep immutability ---
    def test_direct_dataclass_construction_normalizes_collections(self):
        src_inputs = []
        src_input_types = []
        src_args = {"entity": "Publication", "nested": {"tags": ["a"]}}
        node = QueryNode(
            node_id="n1",
            op_type=OperationType.SCAN,
            inputs=src_inputs,  # type: ignore[arg-type]
            input_types=src_input_types,  # type: ignore[arg-type]
            args=src_args,
            output_type=ResultType.ENTITY_SET,
        )
        src_inputs.append("evil")
        src_args["nested"]["tags"].append("evil")
        self.assertIsInstance(node.inputs, tuple)
        self.assertIsInstance(node.input_types, tuple)
        self.assertEqual(node.inputs, ())
        self.assertEqual(node.args["nested"]["tags"], ("a",))

        nodes_list = [node]
        topo_list = ["n1"]
        plan = QueryPlan(
            plan_id="direct",
            domain_state=DomainState.IN_DOMAIN_ANSWERABLE,
            caller_scope=CallerScope(mode="PUBLIC"),
            nodes=nodes_list,  # type: ignore[arg-type]
            topological_order=topo_list,  # type: ignore[arg-type]
            output_node_id="n1",
        )
        nodes_list.clear()
        topo_list.clear()
        self.assertEqual(len(plan.nodes), 1)
        self.assertEqual(plan.topological_order, ("n1",))
        d = plan.to_dict()
        d["nodes"][0]["args"]["nested"]["tags"].append("mutated_copy")
        self.assertEqual(plan.nodes[0].args["nested"]["tags"], ("a",))
