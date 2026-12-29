"""Focused unit tests for the two-stage QuerySpec planner and honorific normalization."""

from __future__ import annotations

import time
from unittest.mock import patch
import uuid

from django.test import SimpleTestCase, TestCase, override_settings

from assistant.answer_generator import _SYSTEM_PROMPT_NO_CITATIONS, synthesize_and_verify_answer
from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.entity_resolver import normalize_faculty_query
from assistant.evidence_builder import build_evidence_bundle
from assistant.query_spec import (
    QUERY_SPEC_JSON_SCHEMA,
    _empty_spec,
    _query_spec_few_shot_examples,
    build_query_spec_prompt,
    compile_query_spec_to_plan,
    plan_with_query_spec,
)
from assistant.runtime_types import TrustedResolutionBinding
from assistant.session_context import ValidatedConversationContext
from assistant.types import CallerScope, DomainState, OperationType, ResolutionOutcome


class TestQuerySpecCompilerAndSchema(SimpleTestCase):
    def test_domain_state_is_first_schema_property(self):
        self.assertEqual(next(iter(QUERY_SPEC_JSON_SCHEMA["properties"].keys())), "domain_state")
        prompt = build_query_spec_prompt()
        self.assertIn("IN_DOMAIN_UNAVAILABLE_DATA", prompt)
        self.assertIn("OUT_OF_DOMAIN", prompt)

    def test_all_few_shot_examples_compile_through_qa2(self):
        dept_binding = TrustedResolutionBinding(
            entity_name="Department",
            resolved_id=str(uuid.uuid4()),
            outcome=ResolutionOutcome.EXACT,
            caller_scope=CallerScope(mode="PUBLIC"),
            canonical_label="IT — Information Technology",
        )
        fac_binding = TrustedResolutionBinding(
            entity_name="FacultyProfile",
            resolved_id=str(uuid.uuid4()),
            outcome=ResolutionOutcome.EXACT,
            caller_scope=CallerScope(mode="PUBLIC"),
            canonical_label="Example Faculty Name",
        )
        for ex in _query_spec_few_shot_examples():
            spec = ex["spec"]
            # Unbound first pass must compile cleanly (either empty plan, resolve_entity, or factual DAG)
            raw_unbound = compile_query_spec_to_plan(spec, caller_scope=CallerScope(mode="PUBLIC"))
            cp_unbound = compile_plan(raw_unbound, caller_scope=CallerScope(mode="PUBLIC"))
            self.assertEqual(cp_unbound.domain_state.value, spec["domain_state"], msg=ex["q"])

            # Bound pass for subject_entities must skip resolve_entity and compile full factual DAG
            if spec.get("subject_entities"):
                ent = spec["subject_entities"][0]["entity"]
                binding = dept_binding if ent == "Department" else fac_binding
                raw_bound = compile_query_spec_to_plan(
                    spec,
                    trusted_bindings=(binding,),
                    caller_scope=CallerScope(mode="PUBLIC"),
                )
                cp_bound = compile_plan(raw_bound, caller_scope=CallerScope(mode="PUBLIC"))
                self.assertNotIn(
                    OperationType.RESOLVE_ENTITY,
                    [n.op_type for n in cp_bound.nodes],
                    msg=f"Redundant resolve_entity emitted for {ex['q']}",
                )

    def test_all_intents_and_non_answerable_empty_plans(self):
        scope = CallerScope(mode="PUBLIC")
        fac_a = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Dr. Alice Mehta")
        fac_b = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Prof. Bob Shah")
        dept_ce = TrustedResolutionBinding("Department", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "CE — Computer Engineering")

        specs = [
            ("non_ans", _empty_spec(domain_state=DomainState.IN_DOMAIN_UNAVAILABLE_DATA.value), ()),
            ("list_bool_coerce", _empty_spec(intent="list", target_entity="Department", filters=[{"kind": "literal", "field": "is_active", "op": "eq", "value": "true"}]), ()),
            ("count_dept", _empty_spec(intent="count", target_entity="FacultyProfile", subject_entities=[{"entity": "Department", "query": "CE"}], count_unit="FACULTY_MEMBERS"), (dept_ce,)),
            ("group_count", _empty_spec(intent="group_count", target_entity="Publication", group_by=["venue_type"], include_zero_entities=True), ()),
            ("rank_years", _empty_spec(intent="rank", target_entity="Publication", filters=[{"kind": "literal", "field": "venue_type", "op": "eq", "value": "conference"}], group_by=["publication_year"], requested_k=2, descending=True, include_ties=True), ()),
            ("rank_faculty_2026", _empty_spec(intent="rank", target_entity="Publication", filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": "2026"}], relationship="approved_faculty", group_by=["id"], requested_k=1), ()),
            ("compare_years", _empty_spec(intent="compare", target_entity="Publication", compare={"mode": "side_by_side", "left": {"field": "publication_year", "value": "2026"}, "right": {"field": "publication_year", "value": 2023}}), ()),
            ("compare_faculty", _empty_spec(intent="compare", target_entity="Publication", subject_entities=[{"entity": "FacultyProfile", "query": "Alice Mehta"}, {"entity": "FacultyProfile", "query": "Bob Shah"}]), (fac_a, fac_b)),
            ("relationship_coauthor_safe_dir", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": "Alice Mehta"}], relationship="coauthored_with", relationship_direction="forward", min_count=2, depth=1), (fac_a,)),
            ("fac_with_pubs_semijoin", _empty_spec(intent="list", target_entity="FacultyProfile", relationship="approved_faculty", filters=[{"kind": "literal", "field": "designation", "op": "contains", "value": "Associate Professor"}]), ()),
            ("shared_pubs", _empty_spec(intent="list", target_entity="Publication", subject_entities=[{"entity": "FacultyProfile", "query": "Alice Mehta"}, {"entity": "FacultyProfile", "query": "Bob Shah"}]), (fac_a, fac_b)),
            ("lookup", _empty_spec(intent="lookup", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": "Alice Mehta"}]), (fac_a,)),
            ("explain", _empty_spec(intent="explain", target_entity="Publication", explain_target="visibility"), ()),
            ("rel_date_current_year", _empty_spec(intent="count", target_entity="Publication", filters=[{"kind": "relative_date", "field": "publication_year", "op": "eq", "amount": 1, "unit": "years", "direction": "current_calendar_year"}]), ()),
            ("rel_date_past_2y", _empty_spec(intent="list", target_entity="Publication", filters=[{"kind": "relative_date", "field": "publication_date", "op": "gte", "amount": 2, "unit": "years", "direction": "past"}]), ()),
        ]
        for label, spec, bindings in specs:
            raw_plan = compile_query_spec_to_plan(spec, trusted_bindings=bindings, caller_scope=scope)
            compiled = compile_plan(raw_plan, caller_scope=scope)
            if label == "relationship_coauthor_safe_dir":
                trav = next(n for n in compiled.nodes if n.op_type == OperationType.TRAVERSE)
                self.assertEqual(trav.args["direction"], "symmetric")
            if label == "non_ans":
                self.assertEqual(compiled.nodes, ())
                self.assertIsNone(compiled.output_node_id)

    def test_unbound_subject_emits_standalone_resolve_entity(self):
        spec = _empty_spec(
            intent="relationship",
            target_entity="FacultyProfile",
            subject_entities=[{"entity": "FacultyProfile", "query": "Brijesh Sir"}],
            relationship="coauthored_with",
            min_count=2,
        )
        raw = compile_query_spec_to_plan(spec, trusted_bindings=(), caller_scope=CallerScope(mode="PUBLIC"))
        compiled = compile_plan(raw, caller_scope=CallerScope(mode="PUBLIC"))
        self.assertEqual(len(compiled.nodes), 1)
        self.assertEqual(compiled.nodes[0].op_type, OperationType.RESOLVE_ENTITY)

    def test_negative_validation_guards(self):
        scope = CallerScope(mode="PUBLIC")
        bad_cases = [
            ("denied_field", _empty_spec(intent="list", target_entity="PublicationAuthor", filters=[{"kind": "literal", "field": "approval_status", "op": "eq", "value": "PENDING"}])),
            ("unknown_field", _empty_spec(intent="list", target_entity="Publication", filters=[{"kind": "literal", "field": "impact_factor", "op": "gt", "value": 5}])),
            ("unregistered_rel", _empty_spec(intent="relationship", target_entity="FacultyProfile", relationship="invented_rel")),
            ("rel_date_on_bool", _empty_spec(intent="list", target_entity="Department", filters=[{"kind": "relative_date", "field": "is_active", "op": "eq", "amount": 1, "unit": "years", "direction": "past"}])),
            ("rel_date_on_non_year_int", _empty_spec(intent="list", target_entity="PublicationAuthor", filters=[{"kind": "relative_date", "field": "author_position", "op": "gte", "amount": 1, "unit": "years", "direction": "past"}])),
            ("max_dag_nodes_exceeded", _empty_spec(intent="list", target_entity="Publication", filters=[{"kind": "literal", "field": "publication_year", "op": "gte", "value": 2020}] * 8)),
        ]
        for label, spec in bad_cases:
            with self.assertRaises(QueryPlanValidationError, msg=label):
                compile_query_spec_to_plan(spec, caller_scope=scope)

    def test_generic_honorific_and_possessive_normalization(self):
        self.assertEqual(normalize_faculty_query("Brijesh Sir"), "brijesh")
        self.assertEqual(normalize_faculty_query("Patel ma'am"), "patel")
        self.assertEqual(normalize_faculty_query("Dr. Mehta's"), "mehta")
        self.assertEqual(normalize_faculty_query("Prof. Dr. Shah\u2019s"), "shah")
        self.assertEqual(normalize_faculty_query("Shri Desai ji"), "desai")
        self.assertEqual(normalize_faculty_query("Brijesh Sir's"), "brijesh")

    def test_empty_valid_citations_injects_no_citation_instruction(self):
        self.assertNotIn("P1", _SYSTEM_PROMPT_NO_CITATIONS)
        ask_body = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 15, "rows": [{"count": 15}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS"},
        }
        bundle = build_evidence_bundle(ask_body)
        captured: dict = {}

        def _fake_chat(**kwargs):
            captured.update(kwargs)
            return {"segments": [{"text": "There are 15 publications.", "citations": []}], "limitations_note": None}, {}

        with patch("assistant.answer_generator.call_ollama_chat_json", side_effect=_fake_chat):
            verified, _ = synthesize_and_verify_answer(
                question="How many publications?",
                ask_body=ask_body,
                bundle=bundle,
                remaining_deadline_s=20.0,
            )
        self.assertEqual(verified.verification_status, "verified")
        self.assertIn("citation_instruction", captured["user_payload"])
        self.assertNotIn("P1", captured["system_prompt"])

    @override_settings(ASSISTANT_V2_PLANNER_MODE="query_spec")
    def test_plan_with_query_spec_bounded_repair(self):
        bad_spec = _empty_spec(intent="list", target_entity="Publication", filters=[{"kind": "literal", "field": "impact_factor", "op": "gt", "value": 2}])
        good_spec = _empty_spec(domain_state=DomainState.IN_DOMAIN_UNAVAILABLE_DATA.value)
        with patch("assistant.query_spec.call_ollama_query_spec", side_effect=[bad_spec, good_spec]) as mock_qs:
            out = plan_with_query_spec(
                question="Impact factor?",
                context=ValidatedConversationContext(),
                caller_scope=CallerScope(mode="PUBLIC"),
                trusted_uuids=frozenset(),
                deadline_monotonic=time.monotonic() + 30.0,
            )
        self.assertEqual(mock_qs.call_count, 2)
        self.assertEqual(out.repair_attempts, 1)
        self.assertEqual(out.status, "non_answerable")
        self.assertEqual(out.compiled_plan.domain_state, DomainState.IN_DOMAIN_UNAVAILABLE_DATA)
