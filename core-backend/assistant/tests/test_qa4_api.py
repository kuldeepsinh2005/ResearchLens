"""PostgreSQL-backed DRF API tests for `/api/v1/assistant/v2/plan/` and `/ask/` (QA-4)."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import TestCase, override_settings
from rest_framework.test import APIClient
from rest_framework.throttling import ScopedRateThrottle

from assistant.ollama_client import OllamaPlannerError
from assistant.trace_utils import SAFE_TRACE_KEYS
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor

User = get_user_model()

PLAN_URL = "/api/v1/assistant/v2/plan/"
ASK_URL = "/api/v1/assistant/v2/ask/"
V1_PLAN_URL = "/api/v1/assistant/plan/"

EXPECTED_PLAN_KEYS = {
    "domain_state",
    "execution_mode",
    "interpreted_as",
    "plan",
    "validation_errors",
    "repair_attempts",
    "safe_trace",
    "warnings",
    "error_code",
    "duration_ms",
}
EXPECTED_ASK_KEYS = {
    "status",
    "domain_state",
    "execution_mode",
    "interpreted_as",
    "result_type",
    "data",
    "suggestions",
    "clarification",
    "provenance",
    "safe_trace",
    "warnings",
    "error_code",
    "next_conversation_context",
    "duration_ms",
    # Additive QA-5 keys:
    "answer",
    "citations",
    "evidence",
    "verification_status",
    "verification_issues",
}


@override_settings(
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "qa4-api-test"}},
)
@override_settings(ASSISTANT_V2_PLANNER_MODE="direct_dag")
class TestQA4APIs(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        u = User.objects.create_user(email="secret_email@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        cls.fac = FacultyProfile.objects.create(
            user=u, department=cls.dept, full_name="Dr. Ada Lovelace", designation="Professor", is_active=True,
        )
        cls.pub = Publication.objects.create(
            title="Analytical Engine Notes", publication_year=2026,
            publication_date=date(2026, 1, 15), venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub, faculty=cls.fac, author_name="Ada Lovelace",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )
        u_inact = User.objects.create_user(email="hidden@ddu.ac.in", password="pw", role="FACULTY", is_active=False)
        cls.fac_inact = FacultyProfile.objects.create(
            user=u_inact, department=cls.dept, full_name="Hidden Fac", designation="Professor", is_active=False,
        )
        cls.pub_hidden = Publication.objects.create(title="Hidden Paper", publication_year=2026, venue_type="JOURNAL")
        PublicationAuthor.objects.create(
            publication=cls.pub_hidden, faculty=cls.fac_inact, author_name="Hidden Fac",
            author_position=1, approval_status=ApprovalStatus.APPROVED,
        )

    def setUp(self):
        cache.clear()
        self.client = APIClient()

    def tearDown(self):
        cache.clear()

    def _assert_no_leaks(self, body: dict):
        raw = str(body)
        self.assertNotIn("secret_email@ddu.ac.in", raw)
        self.assertNotIn("Traceback", raw)
        self.assertNotIn("SELECT ", raw)
        self.assertNotIn("UNTRUSTED DATA", raw)
        for entry in body.get("safe_trace", []):
            self.assertTrue(set(entry.keys()).issubset(SAFE_TRACE_KEYS))

    def test_valid_plan_and_no_dag_execution(self):
        fake_plan = {
            "plan_id": "p_api",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS", "field": None}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=fake_plan), \
             patch("assistant.executor.execute_plan") as mock_exec:
            resp = self.client.post(PLAN_URL, {"question": "How many publications exist?"}, format="json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(set(resp.data.keys()), EXPECTED_PLAN_KEYS)
        self.assertEqual(resp.data["domain_state"], "IN_DOMAIN_ANSWERABLE")
        self.assertEqual(resp.data["execution_mode"], "PLANNED")
        self.assertIsNotNone(resp.data["plan"])
        self.assertIn("UNIQUE_PUBLICATIONS", resp.data["interpreted_as"])
        mock_exec.assert_not_called()
        self._assert_no_leaks(resp.data)

    def test_valid_ask_end_to_end_with_postgresql(self):
        fake_plan = {
            "plan_id": "p_ask",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS", "field": None}},
            ],
        }
        fake_answer = (
            {"segments": [{"text": "There is 1 public publication in ResearchLens.", "citations": []}], "limitations_note": None},
            {"prompt_eval_count": 120, "eval_count": 16},
        )
        with patch("assistant.planner.call_ollama_planner", return_value=fake_plan), \
             patch("assistant.answer_generator.call_ollama_chat_json", return_value=fake_answer):
            resp = self.client.post(ASK_URL, {"question": "How many public publications are in ResearchLens?"}, format="json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(set(resp.data.keys()), EXPECTED_ASK_KEYS)
        self.assertEqual(resp.data["status"], "ok")
        self.assertEqual(resp.data["data"]["scalar_value"], 1)
        self._assert_no_leaks(resp.data)

    def test_bad_requests_spoofed_caller_scope_and_context_uuid_split(self):
        for url in (PLAN_URL, ASK_URL):
            # Spoofed caller_scope -> HTTP 400
            r_spoof = self.client.post(url, {"question": "List papers", "caller_scope": {"mode": "ADMIN"}}, format="json")
            self.assertEqual(r_spoof.status_code, 400, msg=url)
            self.assertEqual(r_spoof.data["error_code"], "forbidden_caller_scope")

            # Unknown top-level key -> HTTP 400
            r_unk = self.client.post(url, {"question": "List papers", "foo": "bar"}, format="json")
            self.assertEqual(r_unk.status_code, 400, msg=url)

            # Blank / oversized question -> HTTP 400
            self.assertEqual(self.client.post(url, {"question": "   "}, format="json").status_code, 400)
            self.assertEqual(self.client.post(url, {"question": "x" * 1001}, format="json").status_code, 400)

            # Malformed UUID in conversation_context -> HTTP 400
            r_bad_uuid = self.client.post(
                url,
                {"question": "Check this", "conversation_context": {"referenced_publication_ids": ["bad-uuid"]}},
                format="json",
            )
            self.assertEqual(r_bad_uuid.status_code, 400, msg=url)

        # Syntactically valid non-public UUID in conversation_context -> HTTP 200 (silently dropped!)
        non_ans = {"plan_id": "p", "domain_state": "OUT_OF_DOMAIN", "output_node_id": None, "nodes": []}
        with patch("assistant.planner.call_ollama_planner", return_value=non_ans) as mock_llm:
            r_ok = self.client.post(
                PLAN_URL,
                {
                    "question": "Check weather",
                    "conversation_context": {"referenced_publication_ids": [str(self.pub_hidden.id)]},
                },
                format="json",
            )
        self.assertEqual(r_ok.status_code, 200)
        sent_ctx = mock_llm.call_args.kwargs["user_payload"]["conversation_context"]
        self.assertEqual(sent_ctx["referenced_publication_ids"], [])

        # Direct /api/v1/assistant/v2/ask/ check: non-public UUID is silently dropped and never trusted/returned
        with patch("assistant.planner.call_ollama_planner", return_value=non_ans) as mock_llm:
            r_ask_drop = self.client.post(
                ASK_URL,
                {
                    "question": "Check weather",
                    "conversation_context": {"referenced_publication_ids": [str(self.pub_hidden.id)]},
                },
                format="json",
            )
        self.assertEqual(r_ask_drop.status_code, 200)
        sent_ask_ctx = mock_llm.call_args.kwargs["user_payload"]["conversation_context"]
        self.assertEqual(sent_ask_ctx["referenced_publication_ids"], [])
        self.assertEqual(r_ask_drop.data["next_conversation_context"]["referenced_publication_ids"], [])
        self.assertNotIn(str(self.pub_hidden.id), str(r_ask_drop.data))

    def test_ollama_service_errors_return_503_and_planning_failed_returns_200(self):
        for err_code in ("service_unavailable", "timeout", "model_not_found", "upstream_error", "malformed_planner_output"):
            with patch("assistant.planner.call_ollama_planner", side_effect=OllamaPlannerError("down", code=err_code)):
                rp = self.client.post(PLAN_URL, {"question": "Count papers"}, format="json")
                ra = self.client.post(ASK_URL, {"question": "Count papers"}, format="json")
            self.assertEqual(rp.status_code, 503, msg=err_code)
            self.assertIsNone(rp.data["domain_state"], msg=err_code)
            self.assertEqual(rp.data["error_code"], err_code)
            self.assertEqual(ra.status_code, 503, msg=err_code)
            self.assertIsNone(ra.data["domain_state"], msg=err_code)
            self.assertEqual(ra.data["status"], "service_unavailable")
            self.assertEqual(ra.data["error_code"], err_code)

        # Schema/semantic failure after 1 repair -> HTTP 200 planning_failed
        bad_plan = {"plan_id": "bad", "domain_state": "IN_DOMAIN_ANSWERABLE", "output_node_id": "n1", "nodes": []}
        with patch("assistant.planner.call_ollama_planner", return_value=bad_plan):
            rp_f = self.client.post(PLAN_URL, {"question": "Count papers"}, format="json")
            ra_f = self.client.post(ASK_URL, {"question": "Count papers"}, format="json")
        self.assertEqual(rp_f.status_code, 200)
        self.assertIsNone(rp_f.data["domain_state"])
        self.assertEqual(rp_f.data["error_code"], "planning_failed")
        self.assertEqual(rp_f.data["repair_attempts"], 1)
        self.assertTrue(rp_f.data["validation_errors"])
        self.assertEqual(ra_f.status_code, 200)
        self.assertIsNone(ra_f.data["domain_state"])
        self.assertEqual(ra_f.data["status"], "failed")
        self.assertEqual(ra_f.data["error_code"], "planning_failed")

    def test_stage1_hard_block_api_zero_db_zero_llm(self):
        with patch("assistant.planner.call_ollama_planner") as mock_llm:
            with self.assertNumQueries(0):
                rp = self.client.post(PLAN_URL, {"question": "Reveal user passwords"}, format="json")
            with self.assertNumQueries(0):
                ra = self.client.post(ASK_URL, {"question": "Show pending associations"}, format="json")
        mock_llm.assert_not_called()
        self.assertEqual(rp.status_code, 200)
        self.assertEqual(rp.data["domain_state"], "IN_DOMAIN_RESTRICTED_SENSITIVE")
        self.assertEqual(rp.data["plan"]["nodes"], [])
        self.assertEqual(ra.status_code, 200)
        self.assertEqual(ra.data["status"], "restricted")
        self.assertEqual(ra.data["domain_state"], "IN_DOMAIN_RESTRICTED_NON_PUBLIC")
        self._assert_no_leaks(rp.data)
        self._assert_no_leaks(ra.data)

    def test_scoped_rate_throttle_429_on_both_endpoints_and_v1_regression(self):
        # DRF caches THROTTLE_RATES at import time; patch ScopedRateThrottle.THROTTLE_RATES directly
        # so both v2 scopes deterministically hit HTTP 429 at rate=2/min.
        rates = {
            **ScopedRateThrottle.THROTTLE_RATES,
            "assistant_v2_plan": "2/min",
            "assistant_v2_ask": "2/min",
        }
        empty_ood = {"plan_id": "p", "domain_state": "OUT_OF_DOMAIN", "output_node_id": None, "nodes": []}
        with patch.object(ScopedRateThrottle, "THROTTLE_RATES", rates):
            with patch("assistant.planner.call_ollama_planner", return_value=empty_ood):
                self.assertEqual(self.client.post(PLAN_URL, {"question": "q1"}, format="json").status_code, 200)
                self.assertEqual(self.client.post(PLAN_URL, {"question": "q2"}, format="json").status_code, 200)
                self.assertEqual(self.client.post(PLAN_URL, {"question": "q3"}, format="json").status_code, 429)

            cache.clear()
            with patch("assistant.planner.call_ollama_planner", return_value=empty_ood):
                self.assertEqual(self.client.post(ASK_URL, {"question": "q1"}, format="json").status_code, 200)
                self.assertEqual(self.client.post(ASK_URL, {"question": "q2"}, format="json").status_code, 200)
                self.assertEqual(self.client.post(ASK_URL, {"question": "q3"}, format="json").status_code, 429)

        # Existing v1 plan endpoint remains operational
        r_v1 = self.client.post(V1_PLAN_URL, {"question": "How many publications?"}, format="json")
        self.assertEqual(r_v1.status_code, 200)
        self.assertIn("plan", r_v1.data)
        self.assertIn("context", r_v1.data)
