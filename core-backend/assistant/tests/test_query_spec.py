"""Focused unit tests for the two-stage QuerySpec planner and honorific normalization."""

from __future__ import annotations

import time
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings

from assistant.agent import _resolution_clarification_body
from assistant.answer_generator import _SYSTEM_PROMPT_NO_CITATIONS, synthesize_and_verify_answer
from assistant.answer_verifier import build_deterministic_answer, verify_generated_answer
from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.entity_resolver import normalize_faculty_query, resolve_entity
from assistant.evidence_builder import build_evidence_bundle
from assistant.executor import execute_plan
from assistant.query_spec import (
    QUERY_SPEC_JSON_SCHEMA,
    _apply_clarification_selection,
    _empty_spec,
    _query_spec_few_shot_examples,
    build_query_spec_prompt,
    compile_query_spec_to_plan,
    plan_with_query_spec,
)
from assistant.runtime_types import (
    ExecutionObservation,
    ProvenanceEnvelope,
    ResolutionCandidate,
    ResolutionResultData,
    RuntimeResult,
    TrustedResolutionBinding,
)
from assistant.session_context import ValidatedConversationContext
from assistant.types import CallerScope, DomainState, ObservationStatus, OperationType, ResolutionOutcome, ResultType
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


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
                bindings = []
                for idx, subj in enumerate(spec["subject_entities"]):
                    ent = subj["entity"]
                    if ent == "Department":
                        bindings.append(dept_binding)
                    else:
                        bindings.append(
                            fac_binding
                            if idx == 0 and len(spec["subject_entities"]) == 1
                            else TrustedResolutionBinding(
                                entity_name=ent,
                                resolved_id=str(uuid.uuid4()),
                                outcome=ResolutionOutcome.EXACT,
                                caller_scope=CallerScope(mode="PUBLIC"),
                                canonical_label=subj["query"],
                            )
                        )
                raw_bound = compile_query_spec_to_plan(
                    spec,
                    trusted_bindings=tuple(bindings),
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

    def test_department_scoped_publication_count_rank_and_author_role(self):
        scope = CallerScope(mode="PUBLIC")
        dept_ce = TrustedResolutionBinding("Department", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "CE — Computer Engineering")
        fac_b = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Brijesh S. Bhatt")

        # Dept-scoped Publication count (semi-join + aggregate UNIQUE_PUBLICATIONS, <= 8 nodes)
        cnt_spec = _empty_spec(
            intent="count",
            target_entity="Publication",
            subject_entities=[{"entity": "Department", "query": "CE"}],
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026}],
            count_unit="UNIQUE_PUBLICATIONS",
        )
        cp_cnt = compile_plan(compile_query_spec_to_plan(cnt_spec, trusted_bindings=(dept_ce,), caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.JOIN, [n.op_type for n in cp_cnt.nodes])
        self.assertIn(OperationType.AGGREGATE, [n.op_type for n in cp_cnt.nodes])
        self.assertLessEqual(len(cp_cnt.nodes), 8)

        # Dept-scoped Publication rank by faculty (traverse -> filter dept_id -> group id -> rank, <= 8 nodes)
        rnk_spec = _empty_spec(
            intent="rank",
            target_entity="Publication",
            subject_entities=[{"entity": "Department", "query": "CE"}],
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026}],
            relationship="approved_faculty",
            group_by=["id"],
            requested_k=1,
            descending=True,
            include_ties=True,
        )
        cp_rnk = compile_plan(compile_query_spec_to_plan(rnk_spec, trusted_bindings=(dept_ce,), caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.TRAVERSE, [n.op_type for n in cp_rnk.nodes])
        self.assertIn(OperationType.RANK, [n.op_type for n in cp_rnk.nodes])
        self.assertLessEqual(len(cp_rnk.nodes), 8)

        # Bound faculty publication count with author_role='FIRST' passes author_role into approved_faculty reverse traverse
        first_spec = _empty_spec(
            intent="count",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": "Brijesh S. Bhatt"}],
            relationship="approved_faculty",
            author_role="FIRST",
            count_unit="UNIQUE_PUBLICATIONS",
        )
        cp_first = compile_plan(compile_query_spec_to_plan(first_spec, trusted_bindings=(fac_b,), caller_scope=scope), caller_scope=scope)
        trav = next(n for n in cp_first.nodes if n.op_type == OperationType.TRAVERSE)
        self.assertEqual(trav.args["relationship"], "approved_faculty")
        self.assertEqual(trav.args["direction"], "reverse")
        self.assertEqual(trav.args["author_role"], "FIRST")

    def test_relationship_evidence_counts_no_zero_omitted_and_llm_uuid_stripping(self):
        fid = str(uuid.uuid4())
        pid = str(uuid.uuid4())
        rel_ask = {
            "status": "ok",
            "result_type": "RelationshipSet",
            "data": {
                "entity_name": "FacultyProfile",
                "rows": [
                    {
                        "id": fid,
                        "FacultyProfile.id": fid,
                        "FacultyProfile.full_name": "Dr. Partner One",
                        "hop_distance": 1,
                        "raw_count": 10,
                        "approved_count": 10,
                        "shared_publication_ids": [pid],
                        "approved_publication_ids": [pid],
                    }
                ],
                "total_count": 1,
            },
            "provenance": {"truncated": True, "actual_count": 1, "requested_count": 1},
        }
        bundle = build_evidence_bundle(rel_ask)
        self.assertEqual(bundle.items[0]["raw_count"], 10)
        self.assertEqual(bundle.items[0]["approved_count"], 10)
        llm_json = str(bundle.to_llm_dict())
        self.assertNotIn(fid, llm_json)
        self.assertNotIn(pid, llm_json)
        # Verifier accepts agreed raw/approved count 10
        ver = verify_generated_answer(
            raw_output={"segments": [{"text": "Dr. Partner One co-authored 10 papers (raw_count=10, approved_count=10) [F1].", "citations": ["F1"]}]},
            bundle=bundle,
            ask_body=rel_ask,
        )
        self.assertEqual(ver.verification_status, "verified")
        # Zero omitted rows must never print "0 row(s) omitted"
        det = build_deterministic_answer(rel_ask, bundle)
        self.assertNotIn("0 row(s) omitted", det)


class TestQuerySpecPolishDB(TestCase):
    @classmethod
    def setUpTestData(cls):
        User = get_user_model()
        cls.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        u1 = User.objects.create_user(email="b@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u2 = User.objects.create_user(email="c@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        cls.fac1 = FacultyProfile.objects.create(user=u1, department=cls.dept, full_name="Brijesh S. Bhatt", designation="Professor", is_active=True)
        cls.fac2 = FacultyProfile.objects.create(user=u2, department=cls.dept, full_name="Dr. C. K. Bhensdadia", designation="Professor", is_active=True)

    def test_ranked_faculty_id_enriches_full_name_and_verifies_count(self):
        ask_body = {
            "status": "ok",
            "result_type": "RankedResult",
            "data": {
                "entity_name": "FacultyProfile",
                "group_by_fields": ["FacultyProfile.id"],
                "rows": [{"id": str(self.fac1.id), "FacultyProfile.id": str(self.fac1.id), "count": 6, "rank": 1, "value": 6}],
                "total_count": 1,
            },
            "provenance": {"truncated": True, "requested_count": 1, "actual_count": 1},
        }
        bundle = build_evidence_bundle(ask_body)
        self.assertEqual(bundle.items[0]["FacultyProfile.full_name"], "Brijesh S. Bhatt")
        self.assertNotIn(str(self.fac1.id), str(bundle.to_llm_dict()))
        det = build_deterministic_answer(ask_body, bundle)
        self.assertIn("Brijesh S. Bhatt", det)
        self.assertIn("6 publication(s)", det)
        self.assertNotIn("0 row(s) omitted", det)
        ver = verify_generated_answer(
            raw_output={"segments": [{"text": "Brijesh S. Bhatt leads at rank 1 with 6 publications [F1].", "citations": ["F1"]}]},
            bundle=bundle,
            ask_body=ask_body,
        )
        self.assertEqual(ver.verification_status, "verified")

    def test_clarification_prefix_replaces_typo_only_on_unique_exact_match(self):
        typo_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": "Brijesh Bhat"}],
        )
        fixed = _apply_clarification_selection(
            'Regarding "Brijesh S. Bhatt": papers by Brijesh Bhat',
            typo_spec,
            caller_scope=CallerScope(mode="PUBLIC"),
        )
        self.assertEqual(fixed["subject_entities"][0]["query"], "Brijesh S. Bhatt")
        # Non-exact / unknown label must NOT override silently
        untouched = _apply_clarification_selection(
            'Regarding "Unknown Person": papers by Brijesh Bhat',
            typo_spec,
            caller_scope=CallerScope(mode="PUBLIC"),
        )
        self.assertEqual(untouched["subject_entities"][0]["query"], "Brijesh Bhat")

    def test_dept_scoped_publication_count_executes_after_semijoin_and_rel_pub_title(self):
        pub = Publication.objects.create(title="CE SemiJoin Paper", publication_year=2026, venue_type="JOURNAL")
        PublicationAuthor.objects.create(
            publication=pub, faculty=self.fac1, author_name="Brijesh S. Bhatt",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )
        scope = CallerScope(mode="PUBLIC")
        dept_b = TrustedResolutionBinding("Department", str(self.dept.id), ResolutionOutcome.EXACT, scope, "CE — Computer Engineering")
        cnt_spec = _empty_spec(
            intent="count",
            target_entity="Publication",
            subject_entities=[{"entity": "Department", "query": "CE"}],
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026}],
            count_unit="UNIQUE_PUBLICATIONS",
        )
        compiled = compile_plan(compile_query_spec_to_plan(cnt_spec, trusted_bindings=(dept_b,), caller_scope=scope), caller_scope=scope)
        obs = execute_plan(compiled)
        self.assertEqual(obs.status, ObservationStatus.OK)
        self.assertEqual(obs.final_result.scalar_value, 1)

        rel_pub_ask = {
            "status": "ok",
            "result_type": "RelationshipSet",
            "data": {
                "entity_name": "Publication",
                "rows": [{"id": str(pub.id), "Publication.id": str(pub.id), "Publication.title": "CE SemiJoin Paper", "Publication.publication_year": 2026}],
                "total_count": 1,
            },
            "provenance": {"truncated": False, "actual_count": 1},
        }
        det = build_deterministic_answer(rel_pub_ask, build_evidence_bundle(rel_pub_ask))
        self.assertIn("CE SemiJoin Paper (2026)", det)
        self.assertNotIn("Record [P1]", det)

    def test_unique_single_token_resolution_ambiguity_and_did_you_mean_copy(self):
        User = get_user_model()
        u3 = User.objects.create_user(email="p1@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u4 = User.objects.create_user(email="p2@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        FacultyProfile.objects.create(user=u3, department=self.dept, full_name="Ami Patel", designation="Assistant Professor", is_active=True)
        FacultyProfile.objects.create(user=u4, department=self.dept, full_name="Vinita Patel", designation="Assistant Professor", is_active=True)

        # Unique first-name token ("Brijesh") resolves directly with unique_token_match note
        r_uniq = resolve_entity("FacultyProfile", "Brijesh Sir")
        self.assertEqual(r_uniq.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertEqual(r_uniq.resolved_id, str(self.fac1.id))
        self.assertTrue(any("unique_token_match" in m for m in r_uniq.match_evidence))

        # Shared surname ("Patel") stays strictly AMBIGUOUS
        r_amb = resolve_entity("FacultyProfile", "Patel")
        self.assertEqual(r_amb.outcome, ResolutionOutcome.AMBIGUOUS)
        self.assertIsNone(r_amb.resolved_id)

        # Single-candidate typo copy says "Did you mean <Name>?" (never "Multiple")
        rd_one = ResolutionResultData(
            entity_name="FacultyProfile",
            query="bhensadidiya",
            outcome=ResolutionOutcome.SUGGESTED,
            resolved_id=None,
            candidates=(ResolutionCandidate("FacultyProfile", str(self.fac2.id), "Dr. C. K. Bhensdadia", 0.80, "fuzzy"),),
            match_evidence=("fuzzy",),
        )
        prov = ProvenanceEnvelope("n1", OperationType.RESOLVE_ENTITY, ResultType.RESOLUTION_RESULT, ObservationStatus.EMPTY)
        obs_one = ExecutionObservation("p", DomainState.IN_DOMAIN_ANSWERABLE, ObservationStatus.EMPTY, RuntimeResult(ResultType.RESOLUTION_RESULT, ObservationStatus.EMPTY, prov, entity_name="FacultyProfile", resolution=rd_one), {}, 1.0)
        resp = _resolution_clarification_body(
            obs_one, execution_mode="PLANNED", interpreted_as="r", safe_trace=[], warnings=[],
            prior_context=ValidatedConversationContext(), question="bhensadidiya", started=time.monotonic(),
        )
        msg = resp["body"]["clarification"]["message"]
        self.assertIn("Did you mean Dr. C. K. Bhensdadia?", msg)
        self.assertNotIn("Multiple", msg)

    def test_humanized_deterministic_bullets_and_include_related_faculty_and_summary_total(self):
        # 1. AggregateResult hides raw enum tokens
        agg_ask = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 15, "rows": [{"count": 15}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "association_scope": "APPROVED_FACULTY"},
        }
        det_agg = build_deterministic_answer(agg_ask, build_evidence_bundle(agg_ask))
        self.assertEqual(det_agg, "There are 15 approved publications matching your query.")
        self.assertNotIn("UNIQUE_PUBLICATIONS", det_agg)
        self.assertNotIn("APPROVED_FACULTY", det_agg)

        # 2. Multi-item list uses newline bullets
        User = get_user_model()
        u_off = User.objects.create_user(email="off_p@ddu.ac.in", password="pw", role="FACULTY", is_active=False)
        fac_off = FacultyProfile.objects.create(user=u_off, department=self.dept, full_name="Inactive Faculty", designation="Professor", is_active=False)
        p1 = Publication.objects.create(title="Paper Alpha", publication_year=2026, venue_type="JOURNAL")
        p2 = Publication.objects.create(title="Paper Beta", publication_year=2026, venue_type="CONFERENCE")
        PublicationAuthor.objects.create(publication=p1, faculty=self.fac1, author_name="Brijesh S. Bhatt", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p1, faculty=self.fac2, author_name="Dr. C. K. Bhensdadia", author_position=2, approval_status=ApprovalStatus.PENDING)
        PublicationAuthor.objects.create(publication=p1, faculty=fac_off, author_name="Inactive Faculty", author_position=3, approval_status=ApprovalStatus.APPROVED)

        list_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "Publication",
                "rows": [
                    {"id": str(p1.id), "Publication.id": str(p1.id), "Publication.title": "Paper Alpha", "Publication.publication_year": 2026},
                    {"id": str(p2.id), "Publication.id": str(p2.id), "Publication.title": "Paper Beta", "Publication.publication_year": 2026},
                ],
                "total_count": 20,
            },
            "provenance": {"actual_count": 2, "truncated": False},
        }
        b_attr = build_evidence_bundle(list_ask, include_related_faculty=True)
        self.assertEqual(b_attr.items[0]["approved_faculty_names"], ["Brijesh S. Bhatt"])
        self.assertNotIn("Dr. C. K. Bhensdadia", b_attr.items[0]["approved_faculty_names"])
        self.assertNotIn("Inactive Faculty", b_attr.items[0]["approved_faculty_names"])
        det_list = build_deterministic_answer(list_ask, b_attr)
        self.assertIn("\n- Paper Alpha (2026) — Faculty: Brijesh S. Bhatt [P1]", det_list)
        self.assertIn("\n- Paper Beta (2026) [P2]", det_list)

        # 3. Verifier allows overall total_count in summary framing while rejecting fabricated numbers
        ver_ok = verify_generated_answer(
            raw_output={
                "segments": [{"text": "Out of 20 publications, Paper Alpha is from 2026 [P1].", "citations": ["P1"]}],
                "limitations_note": "The total count of publications is 20.",
            },
            bundle=b_attr,
            ask_body=list_ask,
        )
        self.assertEqual(ver_ok.verification_status, "verified")
        ver_bad = verify_generated_answer(
            raw_output={"segments": [{"text": "Out of 99 publications, Paper Alpha is from 2026 [P1].", "citations": ["P1"]}]},
            bundle=b_attr,
            ask_body=list_ask,
        )
        self.assertEqual(ver_bad.verification_status, "fallback_deterministic")

        # 4. Verifier preserves middle initials inside canonical faculty labels during sentence splitting
        rel_ask = {
            "status": "ok",
            "result_type": "RelationshipSet",
            "data": {
                "entity_name": "FacultyProfile",
                "rows": [
                    {
                        "FacultyProfile.id": str(self.fac1.id),
                        "FacultyProfile.full_name": "Jatayu H. Baxi",
                        "hop_distance": 1,
                        "raw_count": 10,
                        "approved_count": 6,
                    }
                ],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1, "truncated": False},
        }
        ver_rel = verify_generated_answer(
            raw_output={"segments": [{"citations": ["F1"], "text": "Jatayu H. Baxi collaborates most with Brijesh Bhatt, with 10 raw co-authorships, of which 6 are approved."}]},
            bundle=build_evidence_bundle(rel_ask),
            ask_body=rel_ask,
        )
        self.assertEqual(ver_rel.verification_status, "verified")

        # 4b. Honorific + middle initial inside canonical faculty label stays a single sentence
        from assistant.answer_verifier import _split_sentences
        self.assertEqual(
            _split_sentences(
                "Dr. Apurva A. Mehta, Associate Professor, authored 6 papers. Second sentence.",
                ("Dr. Apurva A. Mehta",),
            ),
            ["Dr. Apurva A. Mehta, Associate Professor, authored 6 papers", "Second sentence"],
        )

        # 5. Deterministic header count matches displayed bullets (<= 6), never "(showing 7)" with 6 bullets
        seven_rows = [
            {"id": str(uuid.uuid4()), "Publication.id": str(uuid.uuid4()), "Publication.title": f"Paper {i}", "Publication.publication_year": 2026}
            for i in range(7)
        ]
        seven_ask = {"status": "ok", "result_type": "RecordSet", "data": {"entity_name": "Publication", "rows": seven_rows, "total_count": 15}, "provenance": {"actual_count": 7, "truncated": False}}
        det_seven = build_deterministic_answer(seven_ask, build_evidence_bundle(seven_ask))
        self.assertIn("Found 15 matching record(s) (showing 6):", det_seven)
        self.assertEqual(det_seven.count("\n- "), 6)

    def test_compacted_few_shot_prompt_size_and_full_source_dicts(self):
        import json

        examples = _query_spec_few_shot_examples()
        self.assertTrue(any(ex["q"] == "Find faculty who published in both 2025 and 2024." for ex in examples))
        expected_keys = set(_empty_spec().keys())
        for ex in examples:
            self.assertEqual(set(ex["spec"].keys()), expected_keys)

        full_json = json.dumps(examples, ensure_ascii=False, separators=(",", ":"))
        prompt = build_query_spec_prompt()
        self.assertIn("Omitted optional fields default to null / [].", prompt)
        self.assertIn("Find faculty who published in both 2025 and 2024.", prompt)
        self.assertIn("EXAMPLES:", prompt)
        examples_part = prompt.split("EXAMPLES:", 1)[1]
        parsed = json.loads(examples_part)
        for item in parsed:
            self.assertIn("domain_state", item["spec"])
            for k, v in item["spec"].items():
                if k != "domain_state":
                    self.assertIsNotNone(v)
                    self.assertNotEqual(v, [])
        self.assertLess(len(examples_part), len(full_json) * 0.5)

    def test_two_year_faculty_intersection_compilation_and_db_execution(self):
        from assistant.agent import _extract_applied_filter_years
        from assistant.runtime_types import ExecutionContext

        scope = CallerScope(mode="PUBLIC")
        spec = _empty_spec(
            intent="list",
            target_entity="FacultyProfile",
            filters=[
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026},
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025},
            ],
        )
        raw_plan = compile_query_spec_to_plan(spec, caller_scope=scope)
        self.assertEqual(raw_plan["plan_id"], "qs_fac_multi_year")
        self.assertEqual(len(raw_plan["nodes"]), 7)
        compiled = compile_plan(raw_plan, caller_scope=scope)
        self.assertEqual([n["op"] for n in raw_plan["nodes"]], [
            OperationType.SCAN.value,
            OperationType.SCAN.value,
            OperationType.FILTER.value,
            OperationType.JOIN.value,
            OperationType.SCAN.value,
            OperationType.FILTER.value,
            OperationType.JOIN.value,
        ])
        self.assertEqual(len(compiled.nodes), 7)
        self.assertEqual(sum(1 for n in compiled.nodes if n.op_type == OperationType.JOIN), 2)

        # Also compiles cleanly with relationship="approved_faculty" and intent="count" (8 nodes)
        cnt_spec = _empty_spec(
            intent="count",
            target_entity="FacultyProfile",
            relationship="approved_faculty",
            filters=[
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026},
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025},
            ],
        )
        cnt_compiled = compile_plan(compile_query_spec_to_plan(cnt_spec, caller_scope=scope), caller_scope=scope)
        self.assertEqual(len(cnt_compiled.nodes), 8)

        # DB execution: fac1 has APPROVED 2026 & 2025; fac2 has APPROVED 2026 & PENDING 2025
        p26 = Publication.objects.create(title="Paper 2026", publication_year=2026, venue_type="JOURNAL")
        p25 = Publication.objects.create(title="Paper 2025", publication_year=2025, venue_type="JOURNAL")
        PublicationAuthor.objects.create(publication=p26, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p25, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p26, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p25, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.PENDING)

        obs = execute_plan(compiled, context=ExecutionContext(caller_scope=scope))
        self.assertEqual(obs.status, ObservationStatus.OK)
        returned_ids = {r.get("FacultyProfile.id") or r.get("id") for r in obs.final_result.rows}
        self.assertEqual(returned_ids, {str(self.fac1.id)})
        self.assertEqual(_extract_applied_filter_years(compiled, obs), [2025, 2026])

    def test_applied_filter_years_verification_and_timeout_constant(self):
        from assistant.config import OVERALL_REQUEST_TIMEOUT_S

        self.assertEqual(OVERALL_REQUEST_TIMEOUT_S, 90.0)

        # AggregateResult with applied_filter_years=[2026] accepts 2026 and rejects fabricated 2015
        agg_ask = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 15, "rows": [{"count": 15}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "applied_filter_years": [2026]},
        }
        b_agg = build_evidence_bundle(agg_ask)
        self.assertEqual(b_agg.applied_filter_years, (2026,))
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "The CE department published 15 unique papers in 2026.", "citations": []}]},
                bundle=b_agg,
                ask_body=agg_ask,
            ).verification_status,
            "verified",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "The CE department published 15 unique papers in 2015.", "citations": []}]},
                bundle=b_agg,
                ask_body=agg_ask,
            ).verification_status,
            "fallback_deterministic",
        )

        # RankedResult of FacultyProfile with applied_filter_years=[2026] accepts 2026 and rejects 2015
        rnk_ask = {
            "status": "ok",
            "result_type": "RankedResult",
            "data": {
                "entity_name": "FacultyProfile",
                "group_by_fields": ["id"],
                "rows": [{"FacultyProfile.id": str(self.fac1.id), "FacultyProfile.full_name": "Dr. Apurva A. Mehta", "count": 6, "rank": 1}],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1, "requested_count": 1, "applied_filter_years": [2026]},
        }
        b_rnk = build_evidence_bundle(rnk_ask)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "Dr. Apurva A. Mehta authored 6 papers in 2026.", "citations": ["F1"]}]},
                bundle=b_rnk,
                ask_body=rnk_ask,
            ).verification_status,
            "verified",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "Dr. Apurva A. Mehta authored 6 papers in 2015.", "citations": ["F1"]}]},
                bundle=b_rnk,
                ask_body=rnk_ask,
            ).verification_status,
            "fallback_deterministic",
        )

        # Publication RecordSet with item year=2024 and applied_filter_years=[2020] STILL rejects claiming P1 is from 2020
        pub_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "Publication",
                "rows": [{"Publication.id": str(uuid.uuid4()), "Publication.title": "Actual 2024 Paper", "Publication.publication_year": 2024}],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1, "applied_filter_years": [2020]},
        }
        b_pub = build_evidence_bundle(pub_ask)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "Actual 2024 Paper was published in 2020 [P1].", "citations": ["P1"]}]},
                bundle=b_pub,
                ask_body=pub_ask,
            ).verification_status,
            "fallback_deterministic",
        )

        # Chained years ("both 2026 and 2025") classify both as year cues: 2025 passes when filtered, 2015 fails
        fac_both_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "FacultyProfile",
                "rows": [{"FacultyProfile.id": str(self.fac1.id), "FacultyProfile.full_name": "Brijesh S. Bhatt"}],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1, "applied_filter_years": [2025, 2026]},
        }
        b_both = build_evidence_bundle(fac_both_ask)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "Brijesh S. Bhatt published in both 2026 and 2025 [F1].", "citations": ["F1"]}]},
                bundle=b_both,
                ask_body=fac_both_ask,
            ).verification_status,
            "verified",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "Brijesh S. Bhatt published in both 2026 and 2015 [F1].", "citations": ["F1"]}]},
                bundle=b_both,
                ask_body=fac_both_ask,
            ).verification_status,
            "fallback_deterministic",
        )
        # Plural "the years 2025 and 2026" in limitations_note passes; fabricated "2015" still fails
        self.assertEqual(
            verify_generated_answer(
                raw_output={
                    "segments": [{"text": "Brijesh S. Bhatt matched the faculty filter [F1].", "citations": ["F1"]}],
                    "limitations_note": "Filtered to the years 2025 and 2026.",
                },
                bundle=b_both,
                ask_body=fac_both_ask,
            ).verification_status,
            "verified",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={
                    "segments": [{"text": "Brijesh S. Bhatt matched the faculty filter [F1].", "citations": ["F1"]}],
                    "limitations_note": "Filtered to the years 2015 and 2026.",
                },
                bundle=b_both,
                ask_body=fac_both_ask,
            ).verification_status,
            "fallback_deterministic",
        )

    def test_p0a_topic_query_propagation_and_explicit_rejections(self):
        from assistant.runtime_types import ExecutionContext

        scope = CallerScope(mode="PUBLIC")
        User = get_user_model()
        other_dept = Department.objects.create(code="IT", name="Information Technology", is_active=True)
        u_it = User.objects.create_user(email="it_fac@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        fac_it = FacultyProfile.objects.create(user=u_it, department=other_dept, full_name="IT Faculty", designation="Professor", is_active=True)

        p_topic_24 = Publication.objects.create(title="Neural Sequence Tagging with Bidirectional LSTM", publication_year=2024, venue_type="JOURNAL")
        p_topic_26 = Publication.objects.create(title="LSTM Forecasting for Smart Grids", publication_year=2026, venue_type="CONFERENCE")
        p_other_24 = Publication.objects.create(title="Static Compiler Optimization Passes", publication_year=2024, venue_type="JOURNAL")
        p_pend_24 = Publication.objects.create(title="Unapproved LSTM Draft Paper", publication_year=2024, venue_type="JOURNAL")
        p_it_24 = Publication.objects.create(title="LSTM Anomaly Detection for Cloud Nodes", publication_year=2024, venue_type="JOURNAL")

        PublicationAuthor.objects.create(publication=p_topic_24, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p_topic_24, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p_topic_26, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p_other_24, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p_pend_24, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.PENDING)
        PublicationAuthor.objects.create(publication=p_it_24, faculty=fac_it, author_name=fac_it.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)

        b_fac1 = TrustedResolutionBinding("FacultyProfile", str(self.fac1.id), ResolutionOutcome.EXACT, scope, self.fac1.full_name)
        b_fac2 = TrustedResolutionBinding("FacultyProfile", str(self.fac2.id), ResolutionOutcome.EXACT, scope, self.fac2.full_name)
        b_ce = TrustedResolutionBinding("Department", str(self.dept.id), ResolutionOutcome.EXACT, scope, f"{self.dept.code} — {self.dept.name}")

        # A. Faculty + topic (+ year): returns only approved matching publications, never unrelated or PENDING
        fac_topic_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            topic_query="LSTM",
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2024}],
        )
        cp_ft = compile_plan(compile_query_spec_to_plan(fac_topic_spec, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.SEARCH, [n.op_type for n in cp_ft.nodes])
        self.assertLessEqual(len(cp_ft.nodes), 8)
        obs_ft = execute_plan(cp_ft, context=ExecutionContext(caller_scope=scope))
        self.assertEqual(obs_ft.status, ObservationStatus.OK)
        self.assertEqual({r.get("Publication.id") or r.get("id") for r in obs_ft.final_result.rows}, {str(p_topic_24.id)})

        # A2. Faculty + topic (no year): returns both approved LSTM papers, excludes compiler & PENDING
        fac_topic_all = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            topic_query="LSTM",
        )
        cp_fta = compile_plan(compile_query_spec_to_plan(fac_topic_all, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        obs_fta = execute_plan(cp_fta, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r.get("Publication.id") or r.get("id") for r in obs_fta.final_result.rows}, {str(p_topic_24.id), str(p_topic_26.id)})

        # B. Department + topic: includes CE LSTM pubs, excludes IT LSTM pub and CE compiler pub
        dept_topic_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "Department", "query": self.dept.code}],
            topic_query="LSTM",
        )
        cp_dt = compile_plan(compile_query_spec_to_plan(dept_topic_spec, trusted_bindings=(b_ce,), caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.SEARCH, [n.op_type for n in cp_dt.nodes])
        obs_dt = execute_plan(cp_dt, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r.get("Publication.id") or r.get("id") for r in obs_dt.final_result.rows}, {str(p_topic_24.id), str(p_topic_26.id)})

        # C. Two-faculty shared publication + topic: returns only shared LSTM publication
        shared_topic_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac1.full_name},
                {"entity": "FacultyProfile", "query": self.fac2.full_name},
            ],
            topic_query="LSTM",
        )
        cp_st = compile_plan(compile_query_spec_to_plan(shared_topic_spec, trusted_bindings=(b_fac1, b_fac2), caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.SEARCH, [n.op_type for n in cp_st.nodes])
        obs_st = execute_plan(cp_st, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r.get("Publication.id") or r.get("id") for r in obs_st.final_result.rows}, {str(p_topic_24.id)})

        # D. Multi-year faculty intersection + topic compiles cleanly within MAX_DAG_NODES=8
        multi_yr_topic = _empty_spec(
            intent="list",
            target_entity="FacultyProfile",
            topic_query="LSTM",
            filters=[
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2026},
                {"kind": "literal", "field": "publication_year", "op": "eq", "value": 2024},
            ],
        )
        cp_myt = compile_plan(compile_query_spec_to_plan(multi_yr_topic, caller_scope=scope), caller_scope=scope)
        self.assertEqual(sum(1 for n in cp_myt.nodes if n.op_type == OperationType.SEARCH), 2)
        self.assertLessEqual(len(cp_myt.nodes), 8)
        obs_myt = execute_plan(cp_myt, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r.get("FacultyProfile.id") or r.get("id") for r in obs_myt.final_result.rows}, {str(self.fac1.id)})

        # E. Unsupported topic_query combinations fail closed (never silently discarded)
        bad_topic_cases = [
            ("lookup", _empty_spec(intent="lookup", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], topic_query="LSTM"), (b_fac1,)),
            ("coauthored_with", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="coauthored_with", topic_query="LSTM"), (b_fac1,)),
            ("first_author_topic", _empty_spec(intent="count", target_entity="Publication", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], author_role="FIRST", topic_query="LSTM"), (b_fac1,)),
            ("non_searchable_dept", _empty_spec(intent="list", target_entity="Department", topic_query="LSTM"), ()),
        ]
        for label, bad_spec, bindings in bad_topic_cases:
            with self.assertRaises(QueryPlanValidationError, msg=label):
                compile_query_spec_to_plan(bad_spec, trusted_bindings=bindings, caller_scope=scope)

    def test_p0b_exact_scalar_presence_and_recordset_membership_polarity(self):
        # 1. Exact AggregateResult (15): "15 papers" passes, "at least one paper" fails with missing_scalar_value
        agg_ask = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 15, "rows": [{"count": 15}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "applied_filter_years": [2026]},
        }
        b_agg = build_evidence_bundle(agg_ask)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "The CE department published 15 papers in 2026.", "citations": []}]},
                bundle=b_agg,
                ask_body=agg_ask,
            ).verification_status,
            "verified",
        )
        v_vague = verify_generated_answer(
            raw_output={"segments": [{"text": "The CE department published at least one paper in 2026.", "citations": []}]},
            bundle=b_agg,
            ask_body=agg_ask,
        )
        self.assertEqual(v_vague.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_scalar_value" for i in v_vague.issues))

        # Lower-bound AggregateResult: vague "at least one paper" fails, pure uncertainty disclosure still passes
        lb_ask = {
            "status": "partial_data",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 500, "rows": [{"count": 500}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "notes": ["total_count_is_lower_bound"]},
        }
        b_lb = build_evidence_bundle(lb_ask)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "At least one paper matched the query.", "citations": []}]},
                bundle=b_lb,
                ask_body=lb_ask,
            ).verification_status,
            "fallback_deterministic",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "The result is not an exact count and may be incomplete.", "citations": []}]},
                bundle=b_lb,
                ask_body=lb_ask,
            ).verification_status,
            "verified",
        )

        # 2. Positive RecordSet membership: contradictory negation fails, legitimate disclosures pass
        rs_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "FacultyProfile",
                "rows": [{"FacultyProfile.id": str(self.fac1.id), "FacultyProfile.full_name": "Prof. Ami M. Shah"}],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1, "applied_filter_years": [2025, 2026]},
        }
        b_rs = build_evidence_bundle(rs_ask)
        v_neg = verify_generated_answer(
            raw_output={"segments": [{"text": "Prof. Ami M. Shah is the only faculty member in this dataset who did not publish in both 2025 and 2026.", "citations": ["F1"]}]},
            bundle=b_rs,
            ask_body=rs_ask,
        )
        self.assertEqual(v_neg.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "membership_polarity_contradiction" for i in v_neg.issues))

        for good_disclosure in (
            "The evidence does not confirm completeness for Prof. Ami M. Shah [F1].",
            "Research interests are not available for Prof. Ami M. Shah [F1].",
            "The association is not approved for Prof. Ami M. Shah [F1].",
        ):
            res_ok = verify_generated_answer(
                raw_output={"segments": [{"text": good_disclosure, "citations": ["F1"]}]},
                bundle=b_rs,
                ask_body=rs_ask,
            )
            self.assertEqual(res_ok.verification_status, "verified", msg=f"{good_disclosure}: {res_ok.issues}")

    def test_p0c_fallback_arithmetic_and_aggregate_case_b_provenance(self):
        from assistant.executor import _execute_node
        from assistant.runtime_types import ExecutionContext

        # 1. 15 total, 7 retained in EvidenceBundle (omitted_row_count=8), 6 displayed -> "showing 6" & "9 row(s) omitted"
        rows_7 = [
            {"id": str(uuid.uuid4()), "Publication.id": str(uuid.uuid4()), "Publication.title": f"Paper {i}", "Publication.publication_year": 2026}
            for i in range(7)
        ]
        ask_15 = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {"entity_name": "Publication", "rows": rows_7, "total_count": 15},
            "provenance": {"actual_count": 7, "truncated": True},
        }
        b_15 = build_evidence_bundle(ask_15)
        b_15.omitted_row_count = 8
        b_15.evidence_truncated = True
        det_15 = build_deterministic_answer(ask_15, b_15)
        self.assertIn("Found 15 matching record(s) (showing 6):", det_15)
        self.assertEqual(det_15.count("\n- "), 6)
        self.assertIn("9 row(s) omitted", det_15)
        self.assertNotIn("8 row(s) omitted", det_15)

        # 2. Truncated TRAVERSE -> AGGREGATE (Case B, source_queryset=None) preserves truncated/lower-bound metadata
        agg_plan = compile_plan(
            {
                "plan_id": "p_agg_cb",
                "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                "output_node_id": "n2",
                "nodes": [
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                    {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
                ],
            },
            caller_scope=CallerScope(mode="PUBLIC"),
        )
        agg_node = next(n for n in agg_plan.nodes if n.op_type == OperationType.AGGREGATE)
        ctx = ExecutionContext(caller_scope=CallerScope(mode="PUBLIC"))

        trunc_in = RuntimeResult(
            result_type=ResultType.RELATIONSHIP_SET,
            status=ObservationStatus.PARTIAL_DATA,
            provenance=ProvenanceEnvelope(
                "n1",
                OperationType.TRAVERSE,
                ResultType.RELATIONSHIP_SET,
                ObservationStatus.PARTIAL_DATA,
                truncated=True,
                notes=("scan_incomplete", "total_count_is_lower_bound"),
            ),
            entity_name="Publication",
            entity_names=("Publication",),
            rows=[{"id": str(uuid.uuid4())}, {"id": str(uuid.uuid4())}],
            source_queryset=None,
            total_count=2,
        )
        trunc_out = _execute_node(agg_node, {"n1": trunc_in}, ctx=ctx, bindings={}, all_provenance={})
        self.assertTrue(trunc_out.provenance.truncated)
        self.assertEqual(trunc_out.status, ObservationStatus.PARTIAL_DATA)
        self.assertIn("scan_incomplete", trunc_out.provenance.notes)
        self.assertIn("total_count_is_lower_bound", trunc_out.provenance.notes)
        self.assertEqual(trunc_out.scalar_value, 2)

        # 3. Complete non-queryset TRAVERSE -> AGGREGATE remains exact OK, truncated=False, notes=()
        ok_in = RuntimeResult(
            result_type=ResultType.RELATIONSHIP_SET,
            status=ObservationStatus.OK,
            provenance=ProvenanceEnvelope("n1", OperationType.TRAVERSE, ResultType.RELATIONSHIP_SET, ObservationStatus.OK, truncated=False),
            entity_name="Publication",
            entity_names=("Publication",),
            rows=[{"id": str(uuid.uuid4())}, {"id": str(uuid.uuid4())}],
            source_queryset=None,
            total_count=2,
        )
        ok_out = _execute_node(agg_node, {"n1": ok_in}, ctx=ctx, bindings={}, all_provenance={})
        self.assertFalse(ok_out.provenance.truncated)
        self.assertEqual(ok_out.status, ObservationStatus.OK)
        self.assertEqual(ok_out.provenance.notes, ())
        self.assertEqual(ok_out.scalar_value, 2)

    def test_p1a_coauthor_min_max_count_semantics_and_validation(self):
        from assistant.runtime_types import ExecutionContext

        scope = CallerScope(mode="PUBLIC")
        User = get_user_model()
        u3 = User.objects.create_user(email="p1a_c@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u4 = User.objects.create_user(email="p1a_d@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        fac_c = FacultyProfile.objects.create(user=u3, department=self.dept, full_name="Prof. Carol Patel", designation="Professor", is_active=True)
        fac_d = FacultyProfile.objects.create(user=u4, department=self.dept, full_name="Prof. Dave Shah", designation="Assistant Professor", is_active=True)

        # Partners of self.fac1:
        # - self.fac2: raw_count=3 (2 APPROVED + 1 PENDING), approved_count=2
        # - fac_c: raw_count=3 (1 APPROVED + 2 PENDING), approved_count=1
        # - fac_d: raw_count=2 (2 APPROVED), approved_count=2
        # - "External Author": raw_count=2 (faculty=NULL), approved_count=0
        # - "Solo External": raw_count=1 (faculty=NULL), approved_count=0
        p1 = Publication.objects.create(title="P1", publication_year=2025, venue_type="JOURNAL")
        p2 = Publication.objects.create(title="P2", publication_year=2025, venue_type="JOURNAL")
        p3 = Publication.objects.create(title="P3", publication_year=2026, venue_type="CONFERENCE")
        p4 = Publication.objects.create(title="P4", publication_year=2026, venue_type="CONFERENCE")
        p5 = Publication.objects.create(title="P5", publication_year=2026, venue_type="JOURNAL")

        for pub in (p1, p2, p3, p4, p5):
            PublicationAuthor.objects.create(publication=pub, faculty=self.fac1, author_name=self.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)

        # fac2: p1 APPROVED, p2 APPROVED, p3 PENDING -> raw=3, approved=2
        PublicationAuthor.objects.create(publication=p1, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p2, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p3, faculty=self.fac2, author_name=self.fac2.full_name, author_position=2, approval_status=ApprovalStatus.PENDING)

        # fac_c: p1 APPROVED, p2 PENDING, p4 PENDING -> raw=3, approved=1
        PublicationAuthor.objects.create(publication=p1, faculty=fac_c, author_name=fac_c.full_name, author_position=3, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p2, faculty=fac_c, author_name=fac_c.full_name, author_position=3, approval_status=ApprovalStatus.PENDING)
        PublicationAuthor.objects.create(publication=p4, faculty=fac_c, author_name=fac_c.full_name, author_position=2, approval_status=ApprovalStatus.PENDING)

        # fac_d: p3 APPROVED, p4 APPROVED -> raw=2, approved=2
        PublicationAuthor.objects.create(publication=p3, faculty=fac_d, author_name=fac_d.full_name, author_position=3, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p4, faculty=fac_d, author_name=fac_d.full_name, author_position=3, approval_status=ApprovalStatus.APPROVED)

        # External authors (NULL faculty / approval_status)
        PublicationAuthor.objects.create(publication=p1, faculty=None, author_name="External Author", author_position=4, approval_status=None)
        PublicationAuthor.objects.create(publication=p5, faculty=None, author_name="External Author", author_position=2, approval_status=None)
        PublicationAuthor.objects.create(publication=p5, faculty=None, author_name="Solo External", author_position=3, approval_status=None)

        b_fac1 = TrustedResolutionBinding("FacultyProfile", str(self.fac1.id), ResolutionOutcome.EXACT, scope, self.fac1.full_name)

        # 1. coauthored_with + min_count=2 filters strictly on approved_count >= 2
        spec_min2 = _empty_spec(
            intent="relationship",
            target_entity="FacultyProfile",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            relationship="coauthored_with",
            min_count=2,
        )
        cp_min2 = compile_plan(compile_query_spec_to_plan(spec_min2, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        obs_min2 = execute_plan(cp_min2, context=ExecutionContext(caller_scope=scope))
        self.assertEqual(obs_min2.status, ObservationStatus.OK)
        self.assertEqual([r["id"] for r in obs_min2.final_result.rows], [str(self.fac2.id), str(fac_d.id)])
        self.assertEqual(obs_min2.final_result.total_count, 2)
        self.assertFalse(obs_min2.final_result.provenance.truncated)
        self.assertIn("count_basis=approved_count", obs_min2.final_result.provenance.notes)
        self.assertIn("min_count=2", obs_min2.final_result.provenance.notes)

        # 2. coauthored_with + max_count=1 filters strictly on approved_count <= 1 (keeps only fac_c)
        spec_max1 = _empty_spec(
            intent="relationship",
            target_entity="FacultyProfile",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            relationship="coauthored_with",
            max_count=1,
        )
        cp_max1 = compile_plan(compile_query_spec_to_plan(spec_max1, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        obs_max1 = execute_plan(cp_max1, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r["id"] for r in obs_max1.final_result.rows}, {str(fac_c.id)})
        self.assertIn("max_count=1", obs_max1.final_result.provenance.notes)

        # 3. Truncation & lower-bound provenance preservation under bounded accumulator (max_intermediate_records=1)
        obs_cap1 = execute_plan(cp_min2, context=ExecutionContext(caller_scope=scope, max_intermediate_records=1))
        self.assertEqual(obs_cap1.status, ObservationStatus.PARTIAL_DATA)
        self.assertEqual(len(obs_cap1.final_result.rows), 1)
        self.assertEqual(obs_cap1.final_result.total_count, 1)
        self.assertTrue(obs_cap1.final_result.provenance.truncated)
        self.assertIn("intermediate_partner_budget_exceeded", obs_cap1.final_result.provenance.notes)
        self.assertIn("scan_incomplete", obs_cap1.final_result.provenance.notes)
        self.assertIn("total_count_is_lower_bound", obs_cap1.final_result.provenance.notes)
        self.assertIn("count_basis=approved_count", obs_cap1.final_result.provenance.notes)
        self.assertIn("min_count=2", obs_cap1.final_result.provenance.notes)

        # 4. coauthored_with_listed + min_count=2 filters strictly on raw_count >= 2 (includes fac_c raw=3 & External Author raw=2, excludes Solo External raw=1)
        spec_listed_min2 = _empty_spec(
            intent="relationship",
            target_entity="PublicationAuthor",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            relationship="coauthored_with_listed",
            min_count=2,
        )
        cp_listed = compile_plan(compile_query_spec_to_plan(spec_listed_min2, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        obs_listed = execute_plan(cp_listed, context=ExecutionContext(caller_scope=scope))
        names_listed = {r["PublicationAuthor.author_name"] for r in obs_listed.final_result.rows}
        self.assertEqual(names_listed, {self.fac2.full_name, fac_c.full_name, fac_d.full_name, "External Author"})
        self.assertNotIn("Solo External", names_listed)
        self.assertIn("count_basis=raw_count", obs_listed.final_result.provenance.notes)

        # 5. coauthored_with_listed + max_count=1 keeps only Solo External (raw=1)
        spec_listed_max1 = _empty_spec(
            intent="relationship",
            target_entity="PublicationAuthor",
            subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}],
            relationship="coauthored_with_listed",
            max_count=1,
        )
        cp_listed_max = compile_plan(compile_query_spec_to_plan(spec_listed_max1, trusted_bindings=(b_fac1,), caller_scope=scope), caller_scope=scope)
        obs_listed_max = execute_plan(cp_listed_max, context=ExecutionContext(caller_scope=scope))
        self.assertEqual({r["PublicationAuthor.author_name"] for r in obs_listed_max.final_result.rows}, {"Solo External"})

        # 6. Validation guards fail closed in both QuerySpec and direct QA-2 compile_plan()
        for label, bad_spec in (
            ("neg_min", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="coauthored_with", min_count=-1)),
            ("neg_max", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="coauthored_with", max_count=-1)),
            ("min_gt_max", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="coauthored_with", min_count=3, max_count=1)),
            ("bool_min", _empty_spec(intent="relationship", target_entity="FacultyProfile", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="coauthored_with", min_count=True)),
            ("non_collab_rel", _empty_spec(intent="list", target_entity="Publication", subject_entities=[{"entity": "FacultyProfile", "query": self.fac1.full_name}], relationship="approved_faculty", min_count=2)),
            ("no_rel", _empty_spec(intent="list", target_entity="Publication", min_count=2)),
        ):
            with self.assertRaises(QueryPlanValidationError, msg=label):
                compile_query_spec_to_plan(bad_spec, trusted_bindings=(b_fac1,), caller_scope=scope)

        for label, bad_args in (
            ("qa2_non_collab", {"relationship": "approved_faculty", "direction": "reverse", "depth": 1, "min_count": 2}),
            ("qa2_min_gt_max", {"relationship": "coauthored_with", "direction": "symmetric", "depth": 1, "min_count": 3, "max_count": 2}),
            ("qa2_neg_min", {"relationship": "coauthored_with", "direction": "symmetric", "depth": 1, "min_count": -1}),
            ("qa2_bool_max", {"relationship": "coauthored_with", "direction": "symmetric", "depth": 1, "max_count": True}),
        ):
            with self.assertRaises(QueryPlanValidationError, msg=label):
                compile_plan(
                    {
                        "plan_id": "bad_trav",
                        "domain_state": DomainState.IN_DOMAIN_ANSWERABLE.value,
                        "output_node_id": "n2",
                        "nodes": [
                            {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "FacultyProfile"}},
                            {"id": "n2", "op": "traverse", "inputs": ["n1"], "output_type": "RelationshipSet", "args": bad_args},
                        ],
                    },
                    caller_scope=scope,
                )
