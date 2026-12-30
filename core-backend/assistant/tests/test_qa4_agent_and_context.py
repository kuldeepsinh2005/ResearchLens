"""PostgreSQL-backed QA-4 tests for Agent Orchestration, Entity Resolution Handoff, and Context."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from assistant.agent import _context_from_bindings, run_agent_ask
from assistant.compiler import compile_plan
from assistant.domain_gate import NON_PUBLIC_DISCLAIMER
from assistant.ollama_client import OllamaPlannerError
from assistant.runtime_types import (
    ExecutionObservation,
    ProvenanceEnvelope,
    ResolutionCandidate,
    ResolutionResultData,
    RuntimeResult,
    TrustedResolutionBinding,
)
from assistant.session_context import (
    ContextValidationError,
    MAX_MESSAGE_CHARS,
    MAX_RECENT_MESSAGES,
    MAX_REFERENCED_IDS,
    MAX_SUMMARY_CHARS,
    ValidatedConversationContext,
    build_untrusted_context_payload,
    plan_fingerprint,
    reverify_context_uuids,
    validate_conversation_context,
    validate_plan_uuids,
)
from assistant.trace_utils import SAFE_TRACE_KEYS
from assistant.types import (
    CallerScope,
    DomainState,
    ObservationStatus,
    OperationType,
    ResolutionOutcome,
    ResultType,
    TypedSourceIds,
)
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


@override_settings(ASSISTANT_V2_PLANNER_MODE="direct_dag")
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
        from assistant.retrieval_adapter import RetrievalResponse

        step1_empty_resp = RetrievalResponse("Publication", [], ObservationStatus.EMPTY, None, 0, suggestions=[])
        seq = [step1, step2]
        with patch("assistant.planner.call_ollama_planner", side_effect=lambda **kw: seq.pop(0)), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_empty_resp), \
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
        with patch("assistant.planner.call_ollama_planner", side_effect=lambda **kw: seq2.pop(0)), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_empty_resp):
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

    def test_real_resolution_budget_overflow_not_found_and_ambiguous_partial_data(self):
        # Real PostgreSQL QA-3 500-row budget overflow on PublicationAuthor
        nf_rows = [
            PublicationAuthor(
                publication=self.p1,
                faculty=None,
                author_name=f"Alpha Overflow Padding Unrelated Long Name {i:04d}",
                author_position=i + 10,
                approval_status=None,
            )
            for i in range(510)
        ]
        PublicationAuthor.objects.bulk_create(nf_rows)

        plan_nf = {
            "plan_id": "p_res_nf",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "PublicationAuthor", "query": "Alpha"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_nf) as mock_llm:
            res_nf = run_agent_ask(question="Find author Alpha", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(res_nf["body"]["status"], "partial_data")
        self.assertEqual(res_nf["body"]["result_type"], "ResolutionResult")
        self.assertEqual(res_nf["body"]["error_code"], "not_found")
        self.assertTrue(res_nf["body"]["provenance"]["truncated"])
        self.assertTrue(any("budget" in w.lower() for w in res_nf["body"]["warnings"]))
        self.assertIsNone(res_nf["body"]["data"])

        amb_rows = [
            PublicationAuthor(
                publication=self.p2,
                faculty=None,
                author_name=f"Zeta Matchable {i:03d}",
                author_position=i + 10,
                approval_status=None,
            )
            for i in range(510)
        ]
        PublicationAuthor.objects.bulk_create(amb_rows)
        plan_amb = {
            "plan_id": "p_res_amb",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "PublicationAuthor", "query": "Zeta Matchable"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=plan_amb) as mock_llm:
            res_amb = run_agent_ask(question="Find author Zeta Matchable", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_llm.call_count, 1)
        self.assertEqual(res_amb["body"]["status"], "partial_data")
        self.assertEqual(res_amb["body"]["result_type"], "ResolutionResult")
        self.assertIsNone(res_amb["body"]["data"])
        self.assertIsNotNone(res_amb["body"]["clarification"])
        self.assertEqual(res_amb["body"]["clarification"]["outcome"], "AMBIGUOUS")
        self.assertTrue(res_amb["body"]["clarification"]["candidates"])
        self.assertTrue(any("budget" in m.lower() for m in res_amb["body"]["clarification"]["match_evidence"]))
        self.assertTrue(res_amb["body"]["provenance"]["truncated"])
        self.assertEqual(res_amb["body"]["next_conversation_context"]["referenced_publication_ids"], [])

    def test_multi_binding_iteration_budget_exit_preserves_all_verified_bindings(self):
        step1 = {
            "plan_id": "b1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
            ],
        }
        step2 = {
            "plan_id": "b2",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Bob Patel"}},
            ],
        }
        # Step 3 hits MAX_AGENT_ITERATIONS=3 while resolving a third entity (or re-resolving with empty budget after 3 calls)
        step3 = {
            "plan_id": "b3",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "Department", "query": "CE"}},
            ],
        }
        seq = [step1, step2, step3]
        with patch("assistant.planner.call_ollama_planner", side_effect=lambda **kw: seq.pop(0)):
            res = run_agent_ask(
                question="Compare Alice K. Patel and Bob Patel in CE",
                validated_context=ValidatedConversationContext(),
            )
        self.assertEqual(res["body"]["status"], "partial_data")
        self.assertEqual(res["body"]["error_code"], "iteration_budget_exceeded")
        self.assertEqual(
            res["body"]["next_conversation_context"]["referenced_faculty_ids"],
            [str(self.fac_alice.id), str(self.fac_bob.id)],
        )
        self.assertEqual(
            res["body"]["next_conversation_context"]["referenced_department_ids"],
            [str(self.dept_ce.id)],
        )

    def test_suggestion_partial_data_consistency_and_step2_failure_preservation(self):
        # (a) Primary SEMANTIC_SUGGESTION returning PARTIAL_DATA keeps result_type=SuggestionSet
        primary_sug_plan = {
            "plan_id": "p_sug",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "search", "inputs": [], "output_type": "SuggestionSet", "args": {"entity": "Publication", "query": "weather", "search_mode": "SEMANTIC_SUGGESTION"}},
            ],
        }
        partial_sug_obs = ExecutionObservation(
            plan_id="p_sug",
            domain_state=DomainState.IN_DOMAIN_ANSWERABLE,
            status=ObservationStatus.PARTIAL_DATA,
            final_result=RuntimeResult(
                result_type=ResultType.SUGGESTION_SET,
                status=ObservationStatus.PARTIAL_DATA,
                entity_name="Publication",
                suggestions=[{"id": str(self.p1.id), "title": self.p1.title, "match_quality": "SEMANTIC_SUGGESTION"}],
                provenance=ProvenanceEnvelope(
                    operation_id="n1",
                    operation_type=OperationType.SEARCH,
                    result_type=ResultType.SUGGESTION_SET,
                    status=ObservationStatus.PARTIAL_DATA,
                    caller_scope=CallerScope(mode="PUBLIC"),
                    source_ids=TypedSourceIds(),
                    truncated=True,
                ),
            ),
            node_provenance={},
            total_duration_ms=1.0,
            warnings=("embedding_backend_partial",),
        )
        with patch("assistant.planner.call_ollama_planner", return_value=primary_sug_plan), \
             patch("assistant.agent.execute_plan", return_value=partial_sug_obs):
            r_primary = run_agent_ask(question="Suggest weather papers", validated_context=ValidatedConversationContext())
        self.assertEqual(r_primary["body"]["status"], "partial_data")
        self.assertEqual(r_primary["body"]["result_type"], "SuggestionSet")
        self.assertIsNone(r_primary["body"]["data"])
        self.assertEqual(len(r_primary["body"]["suggestions"]), 1)
        self.assertEqual(r_primary["body"]["next_conversation_context"]["referenced_publication_ids"], [])

        # (b) Optional Step-2 failures after factual EMPTY ALL preserve status="empty" and factual result_type/data/provenance
        step1_empty = {
            "plan_id": "s1_e",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "search", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication", "query": "NoMatchZzz", "search_mode": "FACTUAL"}},
            ],
        }
        step2_sug = primary_sug_plan
        step2_ood = {"plan_id": "s2_o", "domain_state": "OUT_OF_DOMAIN", "output_node_id": None, "nodes": []}
        step2_bad = {"plan_id": "s2_b", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1", "nodes": []}
        step2_scan = {
            "plan_id": "s2_w",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [{"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}}],
        }
        failed_sug_obs = ExecutionObservation(
            plan_id="p_sug",
            domain_state=DomainState.IN_DOMAIN_ANSWERABLE,
            status=ObservationStatus.FAILED,
            final_result=None,
            node_provenance={},
            total_duration_ms=1.0,
            error_code="embedding_unavailable",
        )

        from assistant.retrieval_adapter import RetrievalResponse

        step1_no_sug = RetrievalResponse("Publication", [], ObservationStatus.EMPTY, None, 0, suggestions=[])

        # 1. OllamaPlannerError on Step 2
        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, OllamaPlannerError("down", code="timeout")]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug):
            r_err = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_err["http_status"], 200)
        self.assertEqual(r_err["body"]["status"], "empty")
        self.assertEqual(r_err["body"]["result_type"], "EntitySet")
        self.assertEqual(r_err["body"]["data"]["rows"], [])
        self.assertIsNone(r_err["body"]["error_code"])

        # 2. planning_failed on Step 2
        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, step2_bad, step2_bad]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug):
            r_pf = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_pf["body"]["status"], "empty")
        self.assertEqual(r_pf["body"]["result_type"], "EntitySet")
        self.assertIsNone(r_pf["body"]["error_code"])

        # 3. non-answerable on Step 2
        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, step2_ood]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug):
            r_na = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_na["body"]["status"], "empty")
        self.assertEqual(r_na["body"]["result_type"], "EntitySet")

        # 4. non-suggestion rewrite on Step 2
        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, step2_scan]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug):
            r_rw = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_rw["body"]["status"], "empty")
        self.assertEqual(r_rw["body"]["result_type"], "EntitySet")
        self.assertTrue(any("non-suggestion" in w.lower() for w in r_rw["body"]["warnings"]))

        # 5. execution FAILED on Step 2
        from assistant.executor import execute_plan as real_exec
        exec_calls = {"n": 0}

        def _exec_seq(*args, **kwargs):
            exec_calls["n"] += 1
            return real_exec(*args, **kwargs) if exec_calls["n"] == 1 else failed_sug_obs

        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, step2_sug]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug), \
             patch("assistant.agent.execute_plan", side_effect=_exec_seq):
            r_exf = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_exf["body"]["status"], "empty")
        self.assertEqual(r_exf["body"]["result_type"], "EntitySet")
        self.assertIsNone(r_exf["body"]["error_code"])

        # 6. SuggestionSet PARTIAL_DATA on Step 2
        exec_calls["n"] = 0

        def _exec_partial(*args, **kwargs):
            exec_calls["n"] += 1
            return real_exec(*args, **kwargs) if exec_calls["n"] == 1 else partial_sug_obs

        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_empty, step2_sug]), \
             patch("assistant.executor.search_publications_hybrid_qa3", return_value=step1_no_sug), \
             patch("assistant.agent.execute_plan", side_effect=_exec_partial):
            r_ex_p = run_agent_ask(question="Find NoMatchZzz", validated_context=ValidatedConversationContext())
        self.assertEqual(r_ex_p["body"]["status"], "empty")
        self.assertEqual(r_ex_p["body"]["result_type"], "EntitySet")
        self.assertEqual(r_ex_p["body"]["data"]["rows"], [])
        self.assertEqual(len(r_ex_p["body"]["suggestions"]), 1)
        self.assertTrue(any("partially available" in w.lower() for w in r_ex_p["body"]["warnings"]))

    def test_context_from_bindings_reuses_limits_and_deduplicates_before_cap(self):
        pub_ids = [str(uuid.uuid4()) for _ in range(MAX_REFERENCED_IDS + 3)]
        fac_a, fac_b = str(self.fac_alice.id), str(self.fac_bob.id)
        dept_id = str(self.dept_ce.id)

        def _b(ent, rid, label="lbl"):
            return TrustedResolutionBinding(
                entity_name=ent,
                resolved_id=rid,
                outcome=ResolutionOutcome.EXACT,
                caller_scope=CallerScope(mode="PUBLIC"),
                canonical_label=label,
            )

        # Duplicates placed BEFORE distinct tail IDs so dedup MUST happen before [:MAX_REFERENCED_IDS]
        bindings = [
            _b("Publication", pub_ids[0]),
            _b("Publication", pub_ids[1]),
            _b("Publication", pub_ids[0]),
            *[_b("Publication", pid) for pid in pub_ids[2:]],
            _b("FacultyProfile", fac_a),
            _b("FacultyProfile", fac_b),
            _b("FacultyProfile", fac_a),
            _b("Department", dept_id),
            _b("Department", dept_id),
        ]
        prior = ValidatedConversationContext(
            recent_messages=tuple({"role": "user", "content": f"m{i}"} for i in range(MAX_RECENT_MESSAGES))
        )
        ctx = _context_from_bindings(prior, bindings, "S" * (MAX_MESSAGE_CHARS + 50), "Q" * (MAX_MESSAGE_CHARS + 50))
        self.assertEqual(ctx["referenced_publication_ids"], pub_ids[:MAX_REFERENCED_IDS])
        self.assertEqual(ctx["referenced_faculty_ids"], [fac_a, fac_b])
        self.assertEqual(ctx["referenced_department_ids"], [dept_id])
        self.assertEqual(len(ctx["recent_messages"]), MAX_RECENT_MESSAGES)
        self.assertEqual(len(ctx["recent_messages"][-2]["content"]), MAX_MESSAGE_CHARS)
        self.assertEqual(len(ctx["recent_messages"][-1]["content"]), MAX_MESSAGE_CHARS)
        self.assertEqual(len(ctx["last_interpreted_summary"]), MAX_SUMMARY_CHARS)

    def test_mocked_defensive_partial_exact_and_normalized_resolution_not_auto_bound(self):
        # Defensive test only: QA-3 entity_resolver.py already downgrades truncated
        # EXACT/NORMALIZED results on PublicationAuthor to AMBIGUOUS natively.
        plan_res = {
            "plan_id": "p_res_def",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
            ],
        }
        cand = ResolutionCandidate("FacultyProfile", str(self.fac_alice.id), self.fac_alice.full_name, 1.0, "exact_name")
        for outcome in (ResolutionOutcome.EXACT, ResolutionOutcome.NORMALIZED):
            obs = ExecutionObservation(
                plan_id="p_res_def",
                domain_state=DomainState.IN_DOMAIN_ANSWERABLE,
                status=ObservationStatus.PARTIAL_DATA,
                final_result=RuntimeResult(
                    result_type=ResultType.RESOLUTION_RESULT,
                    status=ObservationStatus.PARTIAL_DATA,
                    entity_name="FacultyProfile",
                    resolution=ResolutionResultData(
                        entity_name="FacultyProfile",
                        query="Alice K. Patel",
                        outcome=outcome,
                        resolved_id=str(self.fac_alice.id),
                        candidates=(cand,),
                        match_evidence=("Bounded resolution budget (500) exceeded.",),
                    ),
                    provenance=ProvenanceEnvelope(
                        operation_id="n1",
                        operation_type=OperationType.RESOLVE_ENTITY,
                        result_type=ResultType.RESOLUTION_RESULT,
                        status=ObservationStatus.PARTIAL_DATA,
                        caller_scope=CallerScope(mode="PUBLIC"),
                        source_ids=TypedSourceIds(),
                        truncated=True,
                    ),
                ),
                node_provenance={},
                total_duration_ms=1.0,
            )
            with patch("assistant.planner.call_ollama_planner", return_value=plan_res), \
                 patch("assistant.agent.execute_plan", return_value=obs):
                res = run_agent_ask(question="Find Alice K. Patel", validated_context=ValidatedConversationContext())
            body = res["body"]
            self.assertEqual(body["status"], "partial_data", msg=outcome.value)
            self.assertEqual(body["result_type"], "ResolutionResult", msg=outcome.value)
            self.assertIsNone(body["data"], msg=outcome.value)
            self.assertEqual(body["error_code"], "incomplete_resolution", msg=outcome.value)
            self.assertEqual(body["clarification"]["outcome"], outcome.value)
            self.assertEqual(
                body["clarification"]["message"],
                "Resolution scan was incomplete; the match was not automatically bound.",
            )
            self.assertNotIn("Multiple or uncertain", body["clarification"]["message"])
            self.assertTrue(body["provenance"]["truncated"])
            self.assertEqual(body["next_conversation_context"]["referenced_faculty_ids"], [])

    def test_planning_failed_domain_state_none_without_evidence_and_preserved_after_binding(self):
        bad_plan = {"plan_id": "bad", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1", "nodes": []}
        with patch("assistant.planner.call_ollama_planner", return_value=bad_plan):
            r_no_ev = run_agent_ask(question="What are citation counts?", validated_context=ValidatedConversationContext())
        self.assertEqual(r_no_ev["http_status"], 200)
        self.assertEqual(r_no_ev["body"]["status"], "failed")
        self.assertEqual(r_no_ev["body"]["error_code"], "planning_failed")
        self.assertIsNone(r_no_ev["body"]["domain_state"])

        step1_res = {
            "plan_id": "s1",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "resolve_entity", "inputs": [], "output_type": "ResolutionResult", "args": {"entity": "FacultyProfile", "query": "Alice K. Patel"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", side_effect=[step1_res, bad_plan, bad_plan]):
            r_with_b = run_agent_ask(question="Alice's papers", validated_context=ValidatedConversationContext())
        self.assertEqual(r_with_b["http_status"], 200)
        self.assertEqual(r_with_b["body"]["status"], "partial_data")
        self.assertEqual(r_with_b["body"]["error_code"], "planning_failed")
        self.assertEqual(r_with_b["body"]["domain_state"], "IN_DOMAIN_ANSWERABLE")
        self.assertEqual(r_with_b["body"]["next_conversation_context"]["referenced_faculty_ids"], [str(self.fac_alice.id)])
