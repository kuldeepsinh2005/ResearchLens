"""PostgreSQL-backed QA-4 tests for Agent Orchestration, Entity Resolution Handoff, and Context."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import TestCase

from assistant.agent import run_agent_ask
from assistant.compiler import compile_plan
from assistant.domain_gate import NON_PUBLIC_DISCLAIMER
from assistant.ollama_client import OllamaPlannerError
from assistant.runtime_types import TrustedResolutionBinding
from assistant.session_context import (
    ContextValidationError,
    ValidatedConversationContext,
    build_untrusted_context_payload,
    plan_fingerprint,
    reverify_context_uuids,
    validate_conversation_context,
    validate_plan_uuids,
)
from assistant.trace_utils import SAFE_TRACE_KEYS
from assistant.types import CallerScope, ResolutionOutcome
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import (
    ApprovalStatus,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)

User = get_user_model()


def _unit_vec(idx: int) -> list[float]:
    v = [0.0] * 384
    v[idx] = 1.0
    return v


class TestQA4AgentAndContext(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_off = Department.objects.create(code="OLD", name="Archived Dept", is_active=False)

        def _make_fac(email, name, dept, *, active=True):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=active)
            return FacultyProfile.objects.create(
                user=u, department=dept, full_name=name, designation="Professor", is_active=active,
            )

        cls.fac_alice = _make_fac("alice@ddu.ac.in", "Dr. Alice K. Patel", cls.dept_ce)
        cls.fac_bob = _make_fac("bob@ddu.ac.in", "Dr. Bob Patel", cls.dept_ce)
        cls.fac_inact = _make_fac("off@ddu.ac.in", "Dr. Inactive Person", cls.dept_ce, active=False)

        cls.p1 = Publication.objects.create(
            title="Weather Forecasting Models", publication_year=2026,
            publication_date=date(2026, 2, 1), venue_type="JOURNAL", keywords=["weather", "ml"],
        )
        PublicationAuthor.objects.create(
            publication=cls.p1, faculty=cls.fac_alice, author_name="Alice K. Patel",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )

        cls.p2 = Publication.objects.create(
            title="Distributed Systems Survey", publication_year=2025,
            publication_date=None, venue_type="CONFERENCE", keywords=["systems"],
        )
        PublicationAuthor.objects.create(
            publication=cls.p2, faculty=cls.fac_alice, author_name="Alice K. Patel",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )

        cls.p_nonpub = Publication.objects.create(
            title="Private Pending Paper", publication_year=2026, venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=cls.p_nonpub, faculty=cls.fac_inact, author_name="Inactive Person",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )

        PublicationEmbedding.objects.create(
            publication=cls.p1, model_name="BAAI/bge-small-en-v1.5", content_hash="h_qa4_1", embedding=_unit_vec(0),
        )

    def _assert_safe_trace(self, trace: list[dict]):
        for entry in trace:
            self.assertTrue(set(entry.keys()).issubset(SAFE_TRACE_KEYS), msg=entry)
            self.assertNotIn("alice@ddu.ac.in", str(entry))

    def test_direct_uuid_mode_and_non_public_lookup(self):
        # 1. Valid public Publication UUID -> DIRECT, 0 LLM calls
        with patch("assistant.planner.call_ollama_planner") as mock_llm:
            res = run_agent_ask(question=str(self.p1.id), validated_context=ValidatedConversationContext())
        mock_llm.assert_not_called()
        self.assertEqual(res["http_status"], 200)
        self.assertEqual(res["body"]["execution_mode"], "DIRECT")
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["data"]["rows"][0]["Publication.title"], "Weather Forecasting Models")
        self.assertEqual(res["body"]["next_conversation_context"]["referenced_publication_ids"], [str(self.p1.id)])
        self._assert_safe_trace(res["body"]["safe_trace"])

        # 2. Non-public UUID returns identical NOT_FOUND empty response as nonexistent UUID
        with patch("assistant.planner.call_ollama_planner") as mock_llm:
            r_hidden = run_agent_ask(question=str(self.p_nonpub.id), validated_context=ValidatedConversationContext())
            r_missing = run_agent_ask(question=str(uuid.uuid4()), validated_context=ValidatedConversationContext())
        mock_llm.assert_not_called()
        self.assertEqual(r_hidden["body"]["status"], "empty")
        self.assertEqual(r_hidden["body"]["error_code"], "not_found")
        self.assertEqual(r_missing["body"]["status"], "empty")
        self.assertEqual(r_missing["body"]["error_code"], "not_found")

    def test_stage1_hard_block_zero_db_zero_llm(self):
        with patch("assistant.planner.call_ollama_planner") as mock_llm:
            with self.assertNumQueries(0):
                res = run_agent_ask(
                    question="Show pending associations in moderation queue",
                    validated_context=ValidatedConversationContext(),
                )
        mock_llm.assert_not_called()
        self.assertEqual(res["http_status"], 200)
        self.assertEqual(res["body"]["status"], "restricted")
        self.assertEqual(res["body"]["domain_state"], "IN_DOMAIN_RESTRICTED_NON_PUBLIC")
        self.assertIn(NON_PUBLIC_DISCLAIMER, res["body"]["warnings"])

    def test_adaptive_entity_resolution_trusted_binding_handoff(self):
        # Step 1: resolve_entity -> EXACT/NORMALIZED binding for Alice
        # Step 2: planner receives trusted_bindings UUID and builds traverse(approved_faculty, reverse)
        step1_plan = {
            "plan_id": "step1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
            ],
        }
        calls: list[dict] = []

        def _fake_llm(*, system_prompt, user_payload, remaining_deadline_s, model_override=None):
            calls.append(user_payload)
            if len(calls) == 1:
                return step1_plan
            bindings = user_payload["trusted_bindings"]
            self.assertEqual(len(bindings), 1)
            fid = bindings[0]["resolved_id"]
            self.assertEqual(fid, str(self.fac_alice.id))
            return {
                "plan_id": "step2",
                "domain_state": "IN_DOMAIN_ANSWERABLE",
                "output_node_id": "n3",
                "nodes": [
                    {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "FacultyProfile"}},
                    {"id": "n2", "op": "filter", "inputs": ["n1"], "output_type": "RecordSet", "args": {"field": "id", "predicate_op": "eq", "value": fid}},
                    {"id": "n3", "op": "traverse", "inputs": ["n2"], "output_type": "RelationshipSet", "args": {"relationship": "approved_faculty", "direction": "reverse", "depth": 1}},
                ],
            }

        with patch("assistant.planner.call_ollama_planner", side_effect=_fake_llm):
            res = run_agent_ask(
                question="List approved publications by Alice K. Patel",
                validated_context=ValidatedConversationContext(),
            )
        self.assertEqual(len(calls), 2)
        self.assertEqual(res["body"]["execution_mode"], "ADAPTIVE")
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["data"]["total_count"], 2)
        self.assertIn(str(self.fac_alice.id), res["body"]["next_conversation_context"]["referenced_faculty_ids"])
        self._assert_safe_trace(res["body"]["safe_trace"])

    def test_ambiguous_resolution_requests_clarification_never_picks_first(self):
        plan_amb = {
            "plan_id": "p_amb",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Patel"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_amb) as mock_llm:
            res = run_agent_ask(question="Tell me about Patel", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)  # halted immediately!
        self.assertEqual(res["body"]["status"], "clarification_required")
        self.assertEqual(len(res["body"]["clarification"]["candidates"]), 2)
        self.assertIsNone(res["body"]["data"])
        # Ambiguous candidates must NOT enter next_conversation_context
        self.assertEqual(res["body"]["next_conversation_context"]["referenced_faculty_ids"], [])

    def test_resolve_entity_get_details_single_step_no_wasted_call(self):
        plan_rg = {
            "plan_id": "p_rg",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
                {"id": "n2", "op": "get_details", "inputs": ["n1"], "output_type": "RecordSet", "args": {"limit": 1}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_rg) as mock_llm:
            res = run_agent_ask(question="Show details of Alice K. Patel", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["data"]["rows"][0]["FacultyProfile.full_name"], "Dr. Alice K. Patel")

    def test_partial_data_halts_immediately_never_retries_or_empty(self):
        # p2 has publication_date=None -> filtering by publication_date returns PARTIAL_DATA!
        plan_pd = {
            "plan_id": "p_pd",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "filter", "inputs": ["n1"], "output_type": "RecordSet", "args": {"field": "publication_date", "predicate_op": "gte", "relative_amount": 2, "relative_unit": "years", "relative_direction": "past"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_pd) as mock_llm:
            res = run_agent_ask(question="Papers in past 2 years by exact date", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)  # NEVER retried!
        self.assertEqual(res["body"]["status"], "partial_data")
        self.assertIn("publication_date", res["body"]["data"]["completeness"])

    def test_empty_factual_allows_one_semantic_followup_and_isolates_suggestions(self):
        step1 = {
            "plan_id": "s1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "search", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication", "query": "UnmatchedZzzTerm", "search_mode": "FACTUAL"}},
            ],
        }
        step2 = {
            "plan_id": "s2",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "search", "inputs": [], "output_type": "SuggestionSet", "args": {"entity": "Publication", "query": "meteorology", "search_mode": "SEMANTIC_SUGGESTION"}},
            ],
        }
        seq = [step1, step2]
        with patch("assistant.planner.call_ollama_planner", side_effect=lambda **kw: seq.pop(0)), \
             patch("assistant.retrieval_adapter.generate_embeddings", return_value={"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}):
            res = run_agent_ask(question="Find papers on UnmatchedZzzTerm", validated_context=ValidatedConversationContext())
        self.assertEqual(res["body"]["execution_mode"], "ADAPTIVE")
        self.assertEqual(res["body"]["status"], "empty")  # factual stayed EMPTY!
        self.assertEqual(res["body"]["data"]["rows"], [])
        self.assertEqual(len(res["body"]["suggestions"]), 1)
        self.assertEqual(res["body"]["suggestions"][0]["match_quality"], "SEMANTIC_SUGGESTION")
        # Suggestion UUID must NEVER enter next_conversation_context!
        self.assertEqual(res["body"]["next_conversation_context"]["referenced_publication_ids"], [])

        # Refuses adaptive follow-up that attempts a widened non-SuggestionSet factual rewrite
        widened = {
            "plan_id": "s2_bad",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
            ],
        }
        seq2 = [step1, widened]
        with patch("assistant.planner.call_ollama_planner", side_effect=lambda **kw: seq2.pop(0)):
            res2 = run_agent_ask(question="Find papers on UnmatchedZzzTerm", validated_context=ValidatedConversationContext())
        self.assertEqual(res2["body"]["status"], "empty")
        self.assertEqual(res2["body"]["data"]["rows"], [])
        self.assertTrue(any("non-suggestion" in w.lower() for w in res2["body"]["warnings"]))

    def test_rank_shortfall_and_later_llm_failure_preserves_binding(self):
        # 1. RANK requested_k=5 with only 2 public publications -> honest shortfall warning
        plan_rank = {
            "plan_id": "p_rank",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "rank", "inputs": ["n1"], "output_type": "RankedResult", "args": {"ranking_basis": "publication_year", "requested_k": 5, "include_ties": True}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_rank) as mock_llm:
            res_rank = run_agent_ask(question="Top 5 publications by year", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(res_rank["body"]["status"], "ok")
        self.assertEqual(len(res_rank["body"]["data"]["rows"]), 2)
        self.assertTrue(any("Only 2" in w for w in res_rank["body"]["warnings"]))

        # 2. Step 1 resolves Alice; Step 2 Ollama times out -> preserves verified binding as partial_data
        step1_res = {
            "plan_id": "p_s1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
            ],
        }
        calls = {"n": 0}

        def _fail_step2(**kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return step1_res
            raise OllamaPlannerError("Query planner request timed out.", code="timeout")

        with patch("assistant.planner.call_ollama_planner", side_effect=_fail_step2):
            res_p = run_agent_ask(question="Alice's papers", validated_context=ValidatedConversationContext())
        self.assertEqual(res_p["http_status"], 200)
        self.assertEqual(res_p["body"]["status"], "partial_data")
        self.assertEqual(res_p["body"]["error_code"], "timeout")
        self.assertEqual(res_p["body"]["next_conversation_context"]["referenced_faculty_ids"], [str(self.fac_alice.id)])

    def test_duplicate_plan_fingerprint_and_ollama_outside_timeout_block(self):
        # Fingerprint ignores plan_id and incorporates active bindings
        p_a = compile_plan({
            "plan_id": "id_one", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1",
            "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}}],
        })
        p_b = compile_plan({
            "plan_id": "id_two", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1",
            "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}}],
        })
        binding = TrustedResolutionBinding(
            entity_name="FacultyProfile",
            resolved_id=str(self.fac_alice.id),
            outcome=ResolutionOutcome.EXACT,
            caller_scope=CallerScope(mode="PUBLIC"),
            canonical_label=self.fac_alice.full_name,
        )
        self.assertEqual(plan_fingerprint(p_a), plan_fingerprint(p_b))
        self.assertNotEqual(plan_fingerprint(p_a), plan_fingerprint(p_a, [binding]))

        # Verify Ollama planner is strictly called OUTSIDE read_only_timeout_block()
        in_tx = {"flag": False}
        from assistant import db_safety
        orig_block = db_safety.read_only_timeout_block

        @contextmanager
        def _tracking_block(timeout_ms=3000):
            in_tx["flag"] = True
            try:
                with orig_block(timeout_ms):
                    yield
            finally:
                in_tx["flag"] = False

        def _assert_outside(**kw):
            self.assertFalse(in_tx["flag"], "Ollama call must execute OUTSIDE read_only_timeout_block!")
            return {
                "plan_id": "ok", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1",
                "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Department"}}],
            }

        with patch("assistant.executor.read_only_timeout_block", side_effect=_tracking_block), \
             patch("assistant.planner.call_ollama_planner", side_effect=_assert_outside):
            res = run_agent_ask(question="List departments", validated_context=ValidatedConversationContext())
        self.assertEqual(res["body"]["status"], "ok")

    def test_conversation_context_validation_reverification_and_pronoun_hints(self):
        # Unknown key rejected
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({"extra_key": 1})
        # Malformed UUID rejected
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({"referenced_publication_ids": ["not-a-uuid"]})
        # Oversized message / summary / >10 IDs rejected
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({"recent_messages": [{"role": "user", "content": "x" * 501}]})
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({"last_interpreted_summary": "y" * 301})
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({"referenced_publication_ids": [str(uuid.uuid4()) for _ in range(11)]})

        # Valid syntax containing active + inactive + nonexistent UUIDs -> silently drops non-public/missing
        raw = {
            "recent_messages": [{"role": "user", "content": "Compare them"}],
            "referenced_publication_ids": [str(self.p1.id), str(self.p_nonpub.id), str(uuid.uuid4())],
            "referenced_faculty_ids": [str(self.fac_alice.id), str(self.fac_bob.id), str(self.fac_inact.id)],
            "referenced_department_ids": [str(self.dept_ce.id), str(self.dept_off.id)],
            "last_interpreted_summary": "Previous summary",
        }
        vctx = validate_conversation_context(raw)
        rev = reverify_context_uuids(vctx)
        self.assertEqual(rev.referenced_publication_ids, (str(self.p1.id),))
        self.assertEqual(rev.referenced_faculty_ids, (str(self.fac_alice.id), str(self.fac_bob.id)))
        self.assertEqual(rev.referenced_department_ids, (str(self.dept_ce.id),))

        # Singular pronoun ambiguity hint emitted when >1 faculty IDs remain in context
        payload = build_untrusted_context_payload(rev)
        self.assertTrue(any("Multiple faculty IDs" in h for h in payload["reference_notes"]))

        # Non-public dropped UUID cannot be used in validate_plan_uuids()
        plan_probe = compile_plan({
            "plan_id": "probe", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "filter", "inputs": ["n1"], "output_type": "RecordSet", "args": {"field": "id", "predicate_op": "eq", "value": str(self.p_nonpub.id)}},
            ],
        })
        errs = validate_plan_uuids(plan_probe, rev.all_uuids())
        self.assertTrue(errs)
