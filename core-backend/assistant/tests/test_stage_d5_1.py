"""Generalization and semantic-integrity tests for Stage D-5.1.

Strictly mocked LLM responses — zero dependency on a live Ollama server.
Covers arbitrary multi-entity AND / OR / EXCLUDE reasoning, 3-entity batch
resolution in 1 LLM call, partial-failure safety, result-type preservation,
semantic mismatch detection, and verifier semantic-fulfilment checks.
"""

from __future__ import annotations

from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from assistant.agent import run_agent_ask
from assistant.answer_verifier import verify_generated_answer
from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.evidence_builder import build_evidence_bundle
from assistant.executor import execute_plan
from assistant.intent_summary import PlanExecutionSummary, check_plan_semantic_integrity
from assistant.query_spec import (
    _empty_spec,
    _query_spec_few_shot_examples,
    compile_query_spec_to_plan,
)
from assistant.runtime_types import ExecutionContext, TrustedResolutionBinding
from assistant.session_context import ValidatedConversationContext
from assistant.types import CallerScope, ObservationStatus, OperationType, ResolutionOutcome
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


class TestStageD51SemanticIntegrity(SimpleTestCase):
    def test_all_few_shot_examples_including_multi_entity_compile(self):
        scope = CallerScope(mode="PUBLIC")
        examples = _query_spec_few_shot_examples()
        multi = [ex for ex in examples if ex["spec"].get("entity_logic") == "all"]
        self.assertGreaterEqual(len(multi), 1)

        fb_a = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Author One")
        fb_b = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Author Two")
        raw = compile_query_spec_to_plan(multi[0]["spec"], trusted_bindings=(fb_a, fb_b), caller_scope=scope)
        cp = compile_plan(raw, caller_scope=scope)
        self.assertEqual(check_plan_semantic_integrity(raw_spec=multi[0]["spec"], compiled_plan=cp, trusted_bindings=(fb_a, fb_b)), [])
        self.assertEqual(sum(1 for n in cp.nodes if n.op_type == OperationType.JOIN), 2)

    def test_invalid_entity_logic_and_roles_fail_closed(self):
        scope = CallerScope(mode="PUBLIC")
        fb_a = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Alpha")
        fb_b = TrustedResolutionBinding("FacultyProfile", str(uuid.uuid4()), ResolutionOutcome.EXACT, scope, "Beta")

        with self.assertRaises(QueryPlanValidationError):
            compile_query_spec_to_plan(_empty_spec(intent="list", target_entity="Publication", entity_logic="xor"), caller_scope=scope)

        with self.assertRaises(QueryPlanValidationError):
            compile_query_spec_to_plan(
                _empty_spec(
                    intent="list",
                    target_entity="Publication",
                    subject_entities=[{"entity": "FacultyProfile", "query": "Alpha", "role": "maybe"}],
                ),
                caller_scope=scope,
            )

        # exclude without any role='excluded' must fail closed (never guess who is excluded!)
        with self.assertRaises(QueryPlanValidationError):
            compile_query_spec_to_plan(
                _empty_spec(
                    intent="list",
                    target_entity="Publication",
                    subject_entities=[
                        {"entity": "FacultyProfile", "query": "Alpha"},
                        {"entity": "FacultyProfile", "query": "Beta"},
                    ],
                    entity_logic="exclude",
                ),
                trusted_bindings=(fb_a, fb_b),
                caller_scope=scope,
            )

    def test_semantic_integrity_guard_catches_all_mismatch_classes(self):
        scope = CallerScope(mode="PUBLIC")
        # 1. count intent compiled to a list plan (no AGGREGATE)
        list_plan = compile_plan({
            "plan_id": "m1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}}],
        }, caller_scope=scope)
        errs_cnt = check_plan_semantic_integrity(raw_spec={"intent": "count", "target_entity": "Publication"}, compiled_plan=list_plan)
        self.assertTrue(any("aggregate" in e.lower() for e in errs_cnt))

        # 2. rank / group_count missing RANK / GROUP
        errs_rnk = check_plan_semantic_integrity(raw_spec={"intent": "rank", "target_entity": "Publication"}, compiled_plan=list_plan)
        self.assertTrue(any("rank" in e.lower() for e in errs_rnk))
        errs_grp = check_plan_semantic_integrity(raw_spec={"intent": "group_count", "target_entity": "Publication"}, compiled_plan=list_plan)
        self.assertTrue(any("group" in e.lower() for e in errs_grp))

        # 3. target_entity='Publication' returning FacultyProfile scan
        fac_plan = compile_plan({
            "plan_id": "m2",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "FacultyProfile"}}],
        }, caller_scope=scope)
        errs_ent = check_plan_semantic_integrity(raw_spec={"intent": "list", "target_entity": "Publication"}, compiled_plan=fac_plan)
        self.assertTrue(any("target_entity='Publication'" in e for e in errs_ent))

        # 4. Omitted coauthored_with relationship
        errs_rel = check_plan_semantic_integrity(
            raw_spec={"intent": "relationship", "target_entity": "FacultyProfile", "relationship": "coauthored_with"},
            compiled_plan=fac_plan,
        )
        self.assertTrue(any("coauthored_with" in e for e in errs_rel))

        # 5. Identical compare operands
        errs_cmp = check_plan_semantic_integrity(
            raw_spec={
                "intent": "compare",
                "target_entity": "Publication",
                "compare": {"mode": "side_by_side", "left": {"field": "publication_year", "value": 2025}, "right": {"field": "publication_year", "value": 2025}},
            },
            compiled_plan=list_plan,
        )
        self.assertTrue(any("same value" in e.lower() for e in errs_cmp))

        # 6. AND/OR/EXCLUDE mismatch (entity_logic='any' given a list plan without union IN semi-join)
        errs_any = check_plan_semantic_integrity(
            raw_spec={
                "intent": "list",
                "target_entity": "Publication",
                "entity_logic": "any",
                "subject_entities": [
                    {"entity": "FacultyProfile", "query": "Alpha"},
                    {"entity": "FacultyProfile", "query": "Beta"},
                ],
            },
            compiled_plan=list_plan,
        )
        self.assertTrue(any("entity_logic='any'" in e for e in errs_any))

    def test_verifier_rejects_wrong_entity_type_and_missing_required_entity(self):
        # 1. Wrong entity type (PublicationAuthor returned when Publication requested)
        pa_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "PublicationAuthor",
                "rows": [{"PublicationAuthor.id": str(uuid.uuid4()), "PublicationAuthor.author_name": "Author A", "PublicationAuthor.author_position": 1}],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1},
        }
        b_pa = build_evidence_bundle(pa_ask)
        s_pub = PlanExecutionSummary(intent="list", target_entity="Publication")
        bad_ent = verify_generated_answer(
            raw_output={"segments": [{"text": "Author A is listed at position 1 [A1].", "citations": ["A1"]}]},
            bundle=b_pa,
            ask_body=pa_ask,
            plan_summary=s_pub,
        )
        self.assertEqual(bad_ent.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "wrong_result_entity_type" for i in bad_ent.issues))

        # 2. Multi-entity 'all' omits one required faculty member present in approved_faculty_names
        shared_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "Publication",
                "rows": [{
                    "Publication.id": str(uuid.uuid4()),
                    "Publication.title": "Shared Research Paper",
                    "Publication.publication_year": 2025,
                    "approved_faculty_names": ["Dr. Alpha Rao", "Prof. Beta Joshi"],
                }],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1},
        }
        b_sh = build_evidence_bundle(shared_ask)
        s_sh = PlanExecutionSummary(
            intent="list",
            target_entity="Publication",
            entity_logic="all",
            required_entities=("Dr. Alpha Rao", "Prof. Beta Joshi"),
            include_related_faculty=True,
        )
        bad_sh = verify_generated_answer(
            raw_output={"segments": [{"text": "Shared Research Paper (2025) by Dr. Alpha Rao [P1].", "citations": ["P1"]}]},
            bundle=b_sh,
            ask_body=shared_ask,
            plan_summary=s_sh,
        )
        self.assertEqual(bad_sh.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_required_entity" for i in bad_sh.issues))

        ok_sh = verify_generated_answer(
            raw_output={"segments": [{"text": "Shared Research Paper (2025) co-authored by Dr. Alpha Rao and Prof. Beta Joshi [P1].", "citations": ["P1"]}]},
            bundle=b_sh,
            ask_body=shared_ask,
            plan_summary=s_sh,
        )
        self.assertEqual(ok_sh.verification_status, "verified", msg=ok_sh.issues)


class TestStageD51MultiEntityDBAndBatchResolution(TestCase):
    @classmethod
    def setUpTestData(cls):
        User = get_user_model()
        cls.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)

        def _make_fac(email: str, name: str):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=True)
            return FacultyProfile.objects.create(user=u, department=cls.dept, full_name=name, designation="Professor", is_active=True)

        cls.fac_a = _make_fac("alpha@ddu.ac.in", "Dr. Alpha Rao")
        cls.fac_b = _make_fac("beta@ddu.ac.in", "Prof. Beta Joshi")
        cls.fac_c = _make_fac("gamma@ddu.ac.in", "Dr. Gamma Mehta")
        cls.fac_p1 = _make_fac("patel1@ddu.ac.in", "Ami Patel")
        cls.fac_p2 = _make_fac("patel2@ddu.ac.in", "Vinita Patel")

        cls.p_ab = Publication.objects.create(title="Joint Paper Alpha Beta", publication_year=2025, venue_type="JOURNAL")
        cls.p_abc = Publication.objects.create(title="Triple Paper Alpha Beta Gamma", publication_year=2025, venue_type="CONFERENCE")
        cls.p_a_only = Publication.objects.create(title="Solo Paper Alpha", publication_year=2024, venue_type="JOURNAL")
        cls.p_c_only = Publication.objects.create(title="Solo Paper Gamma", publication_year=2024, venue_type="JOURNAL")

        PublicationAuthor.objects.create(publication=cls.p_ab, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_ab, faculty=cls.fac_b, author_name=cls.fac_b.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)

        PublicationAuthor.objects.create(publication=cls.p_abc, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_abc, faculty=cls.fac_b, author_name=cls.fac_b.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_abc, faculty=cls.fac_c, author_name=cls.fac_c.full_name, author_position=3, approval_status=ApprovalStatus.APPROVED)

        PublicationAuthor.objects.create(publication=cls.p_a_only, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_c_only, faculty=cls.fac_c, author_name=cls.fac_c.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)

    def _b(self, fac: FacultyProfile) -> TrustedResolutionBinding:
        return TrustedResolutionBinding("FacultyProfile", str(fac.id), ResolutionOutcome.EXACT, CallerScope(mode="PUBLIC"), fac.full_name)

    def test_and_or_exclude_and_three_entity_execution(self):
        scope = CallerScope(mode="PUBLIC")
        ctx = ExecutionContext(caller_scope=scope)

        # 1. A AND B -> returns p_ab & p_abc as Publication records (never solo papers or author rows)
        spec_ab = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac_a.full_name},
                {"entity": "FacultyProfile", "query": self.fac_b.full_name},
            ],
            entity_logic="all",
        )
        cp_ab = compile_plan(compile_query_spec_to_plan(spec_ab, trusted_bindings=(self._b(self.fac_a), self._b(self.fac_b)), caller_scope=scope), caller_scope=scope)
        obs_ab = execute_plan(cp_ab, context=ctx)
        self.assertEqual(obs_ab.final_result.entity_name, "Publication")
        self.assertEqual({r["id"] for r in obs_ab.final_result.rows}, {str(self.p_ab.id), str(self.p_abc.id)})

        # 2. A AND C (with only p_abc shared, p_a_only & p_c_only excluded!)
        spec_ac = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac_a.full_name},
                {"entity": "FacultyProfile", "query": self.fac_c.full_name},
            ],
            entity_logic="all",
        )
        cp_ac = compile_plan(compile_query_spec_to_plan(spec_ac, trusted_bindings=(self._b(self.fac_a), self._b(self.fac_c)), caller_scope=scope), caller_scope=scope)
        obs_ac = execute_plan(cp_ac, context=ctx)
        self.assertEqual({r["id"] for r in obs_ac.final_result.rows}, {str(self.p_abc.id)})

        # 3. A OR C -> union (p_ab, p_abc, p_a_only, p_c_only) in 4 nodes!
        spec_or = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac_a.full_name},
                {"entity": "FacultyProfile", "query": self.fac_c.full_name},
            ],
            entity_logic="any",
        )
        cp_or = compile_plan(compile_query_spec_to_plan(spec_or, trusted_bindings=(self._b(self.fac_a), self._b(self.fac_c)), caller_scope=scope), caller_scope=scope)
        self.assertEqual(len(cp_or.nodes), 4)
        obs_or = execute_plan(cp_or, context=ctx)
        self.assertEqual({r["id"] for r in obs_or.final_result.rows}, {str(self.p_ab.id), str(self.p_abc.id), str(self.p_a_only.id), str(self.p_c_only.id)})

        # 4. A BUT NOT B -> returns strictly p_a_only (excludes p_ab and p_abc!)
        spec_exc = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac_a.full_name, "role": "required"},
                {"entity": "FacultyProfile", "query": self.fac_b.full_name, "role": "excluded"},
            ],
            entity_logic="exclude",
        )
        cp_exc = compile_plan(compile_query_spec_to_plan(spec_exc, trusted_bindings=(self._b(self.fac_a), self._b(self.fac_b)), caller_scope=scope), caller_scope=scope)
        obs_exc = execute_plan(cp_exc, context=ctx)
        self.assertEqual({r["id"] for r in obs_exc.final_result.rows}, {str(self.p_a_only.id)})

        # 5. Three faculty A AND B AND C -> 8 nodes, returns strictly p_abc
        spec_3 = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": self.fac_a.full_name},
                {"entity": "FacultyProfile", "query": self.fac_b.full_name},
                {"entity": "FacultyProfile", "query": self.fac_c.full_name},
            ],
            entity_logic="all",
        )
        cp_3 = compile_plan(
            compile_query_spec_to_plan(spec_3, trusted_bindings=(self._b(self.fac_a), self._b(self.fac_b), self._b(self.fac_c)), caller_scope=scope),
            caller_scope=scope,
        )
        self.assertEqual(len(cp_3.nodes), 8)
        obs_3 = execute_plan(cp_3, context=ctx)
        self.assertEqual({r["id"] for r in obs_3.final_result.rows}, {str(self.p_abc.id)})

    @override_settings(ASSISTANT_V2_PLANNER_MODE="query_spec")
    def test_batch_resolution_single_llm_call_and_partial_failure_safety(self):
        # 1. All 3 named faculty resolved + executed in strictly ONE LLM-1 call!
        spec_3 = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": "Alpha"},
                {"entity": "FacultyProfile", "query": "Beta"},
                {"entity": "FacultyProfile", "query": "Gamma"},
            ],
            entity_logic="all",
        )
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec_3) as m_llm:
            res = run_agent_ask(question="Papers with Alpha, Beta, and Gamma", validated_context=ValidatedConversationContext())
        self.assertEqual(m_llm.call_count, 1)
        self.assertEqual(res["http_status"], 200)
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["data"]["entity_name"], "Publication")
        self.assertEqual({r["id"] for r in res["body"]["data"]["rows"]}, {str(self.p_abc.id)})
        self.assertTrue(res.get("_include_related_faculty"))

        # 2. One resolved + one unresolved -> NEVER silently runs with just Alpha!
        spec_missing = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": "Alpha"},
                {"entity": "FacultyProfile", "query": "Zzz Nonexistent Person"},
            ],
            entity_logic="all",
        )
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec_missing) as m_llm2:
            res2 = run_agent_ask(question="Papers with Alpha and Zzz Nonexistent", validated_context=ValidatedConversationContext())
        self.assertEqual(m_llm2.call_count, 1)
        self.assertEqual(res2["body"]["status"], "empty")
        self.assertEqual(res2["body"]["error_code"], "not_found")
        self.assertTrue(any("Zzz Nonexistent Person" in w for w in res2["body"]["warnings"]))

        # 3. One resolved + one ambiguous -> halts with clarification_required naming ambiguous entity!
        spec_amb = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[
                {"entity": "FacultyProfile", "query": "Alpha"},
                {"entity": "FacultyProfile", "query": "Patel"},
            ],
            entity_logic="all",
        )
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec_amb) as m_llm3:
            res3 = run_agent_ask(question="Papers with Alpha and Patel", validated_context=ValidatedConversationContext())
        self.assertEqual(m_llm3.call_count, 1)
        self.assertEqual(res3["body"]["status"], "clarification_required")
        self.assertEqual(res3["body"]["error_code"], "ambiguous_entity")
        self.assertIn("Patel", res3["body"]["clarification"]["message"])

        # 4. API response never exposes raw_spec or internal keys
        client = APIClient()
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec_3), \
             patch("assistant.answer_generator.call_ollama_chat_json", return_value=({"segments": [{"text": "Triple Paper Alpha Beta Gamma (2025) by Dr. Alpha Rao, Prof. Beta Joshi, and Dr. Gamma Mehta [P1].", "citations": ["P1"]}], "limitations_note": None}, {})):
            api_resp = client.post("/api/v1/assistant/v2/ask/", {"question": "Papers with Alpha, Beta, and Gamma"}, format="json")
        self.assertEqual(api_resp.status_code, 200)
        self.assertNotIn("raw_spec", api_resp.data)
        self.assertNotIn("_plan_execution_summary", api_resp.data)
        self.assertEqual(api_resp.data["verification_status"], "verified")
