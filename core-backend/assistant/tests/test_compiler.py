from django.test import SimpleTestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.types import (
    AssociationScope,
    CallerScope,
    CountUnit,
    MatchQuality,
    MetricSpec,
    MetricUnit,
    ObservationStatus,
    OperationType,
    ProvenanceEnvelope,
    ResolutionOutcome,
    ResultType,
    TypedSourceIds,
)


def _node(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestCompiler(SimpleTestCase):
    def test_seven_and_eight_node_dags_compile(self):
        nodes_8 = [
            _node("n1", "scan", [], "EntitySet", entity="Publication"),
            _node("n2", "filter", ["n1"], "RecordSet", field="venue_type", predicate_op="eq", value="PATENT"),
            _node("n3", "traverse", ["n2"], "RelationshipSet", relationship="approved_faculty", direction="forward", depth=1),
            _node("n4", "traverse", ["n3"], "RelationshipSet", relationship="coauthored_with", direction="symmetric", depth=1),
            _node("n5", "group", ["n4"], "GroupedResult", group_by=["FacultyProfile.department_id"]),
            _node("n6", "aggregate", ["n5"], "AggregateResult", count_unit="COLLABORATION_PAIRS", aggregate_fn="count_distinct", field="FacultyProfile.id", include_zero_entities=True),
            _node("n7", "rank", ["n6"], "RankedResult", ranking_basis="count", requested_k=3, include_ties=True, secondary_sort="full_name"),
            _node("n8", "explain_result", ["n7"], "RecordSet"),
        ]
        plan8 = compile_plan({"plan_id": "dag8", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n8", "nodes": nodes_8})
        self.assertEqual(len(plan8.nodes), 8)
        self.assertEqual(plan8.topological_order, ("n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"))

        nodes_7 = nodes_8[:7]
        plan7 = compile_plan({"plan_id": "dag7", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n7", "nodes": nodes_7})
        self.assertEqual(len(plan7.nodes), 7)

    def test_nine_node_dag_rejected(self):
        nodes_9 = [_node(f"n{i}", "scan", [], "EntitySet", entity="Publication") for i in range(9)]
        with self.assertRaises(QueryPlanValidationError):
            compile_plan({"plan_id": "dag9", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n0", "nodes": nodes_9})

    def test_resolution_outcome_and_provenance_envelope(self):
        self.assertEqual(
            {r.value for r in ResolutionOutcome},
            {"EXACT", "NORMALIZED", "HIGH_CONFIDENCE", "AMBIGUOUS", "SUGGESTED", "NOT_FOUND"},
        )
        env = ProvenanceEnvelope(
            operation_id="n6",
            operation_type=OperationType.AGGREGATE,
            result_type=ResultType.AGGREGATE_RESULT,
            status=ObservationStatus.OK,
            caller_scope=CallerScope(mode="PUBLIC"),
            source_ids=TypedSourceIds(publications=("p1",), faculty_profiles=("f1",)),
            count_unit=CountUnit.UNIQUE_PUBLICATIONS,
            association_scope=AssociationScope.APPROVED_FACULTY,
            metrics=(
                MetricSpec("raw_count", count_unit=CountUnit.LISTED_AUTHOR_SLOTS, association_scope=AssociationScope.RAW_LISTED_ALL),
                MetricSpec("share", metric_unit=MetricUnit.PERCENTAGE, association_scope=AssociationScope.APPROVED_FACULTY),
            ),
            match_quality=MatchQuality.EXACT,
            requested_count=3,
            actual_count=4,
            truncated=False,
        )
        d = env.to_dict()
        self.assertEqual(d["status"], "OK")
        self.assertEqual(d["caller_scope"], {"mode": "PUBLIC"})
        self.assertEqual(d["count_unit"], CountUnit.UNIQUE_PUBLICATIONS.value)
        self.assertIsNone(d["metric_unit"])
        self.assertEqual(d["metrics"][0]["metric_name"], "raw_count")
        self.assertEqual(d["metrics"][1]["metric_unit"], MetricUnit.PERCENTAGE.value)
