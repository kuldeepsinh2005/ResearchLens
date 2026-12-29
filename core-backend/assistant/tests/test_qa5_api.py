"""PostgreSQL-backed DRF API integration tests for QA-5 additive `/v2/ask/` contract."""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from assistant.ollama_client import OllamaPlannerError
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor

User = get_user_model()

PLAN_URL = "/api/v1/assistant/v2/plan/"
ASK_URL = "/api/v1/assistant/v2/ask/"
V1_ASK_URL = "/api/v1/assistant/ask/"

QA4_ASK_KEYS = {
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
}
QA5_ADDITIVE_KEYS = {
    "answer",
    "citations",
    "evidence",
    "verification_status",
    "verification_issues",
}


@override_settings(
    CACHES={"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache", "LOCATION": "qa5-api-test"}},
)
@override_settings(ASSISTANT_V2_PLANNER_MODE="direct_dag")
class TestQA5API(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        u = User.objects.create_user(email="private_qa5@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        cls.fac = FacultyProfile.objects.create(
            user=u, department=cls.dept, full_name="Dr. Grace Hopper", designation="Professor", is_active=True,
        )
        cls.pub = Publication.objects.create(
            title="Compilers and Verified Code",
            publication_year=2025,
            publication_date=date(2025, 5, 10),
            venue_type="JOURNAL",
            paper_url="https://example.org/compiler-paper",
            source_url="javascript:alert(1)",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub,
            faculty=cls.fac,
            author_name="Grace Hopper",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )

    def setUp(self):
        cache.clear()
        self.client = APIClient()

    def test_ask_returns_additive_qa5_fields_and_plan_does_not_synthesize(self):
        pub_plan = {
            "plan_id": "p_pub",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n1",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=pub_plan), \
             patch("assistant.answer_generator.call_ollama_chat_json") as mock_syn:
            rp = self.client.post(PLAN_URL, {"question": "List publications"}, format="json")
        self.assertEqual(rp.status_code, 200)
        self.assertNotIn("answer", rp.data)
        self.assertNotIn("verification_status", rp.data)
        mock_syn.assert_not_called()

        fake_answer = (
            {"segments": [{"text": "Found 1 publication from 2025 [P1].", "citations": ["P1"]}], "limitations_note": None},
            {"prompt_eval_count": 320, "eval_count": 20},
        )
        with patch("assistant.planner.call_ollama_planner", return_value=pub_plan), \
             patch("assistant.answer_generator.call_ollama_chat_json", return_value=fake_answer) as mock_syn:
            ra = self.client.post(ASK_URL, {"question": "List publications"}, format="json")
        self.assertEqual(ra.status_code, 200)
        self.assertTrue(QA4_ASK_KEYS.issubset(set(ra.data.keys())))
        self.assertTrue(QA5_ADDITIVE_KEYS.issubset(set(ra.data.keys())))
        self.assertEqual(ra.data["verification_status"], "verified")
        self.assertEqual(ra.data["verification_issues"], [])
        self.assertIn("[P1]", ra.data["answer"])
        self.assertEqual(ra.data["citations"][0]["internal_path"], f"/publications/{self.pub.id}")
        self.assertEqual(ra.data["citations"][0]["external_urls"], ["https://example.org/compiler-paper"])
        self.assertNotIn("private_qa5@ddu.ac.in", str(ra.data))
        # QA-5 citations, evidence, and answer strictly strip unsafe URL schemes (raw QA-4 `data` stays unmodified).
        self.assertNotIn("javascript:", str(ra.data["citations"]))
        self.assertNotIn("javascript:", str(ra.data["evidence"]))
        self.assertNotIn("javascript:", ra.data["answer"])
        self.assertIsNone(ra.data["evidence"]["items"][0]["Publication.source_url"])
        self.assertNotIn("_deadline_monotonic", ra.data)
        mock_syn.assert_called_once()

    def test_synthesis_failure_returns_http_200_fallback_with_preserved_data(self):
        agg_plan = {
            "plan_id": "p_agg",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "aggregate", "inputs": ["n1"], "output_type": "AggregateResult", "args": {"count_unit": "UNIQUE_PUBLICATIONS", "field": None}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=agg_plan), \
             patch("assistant.answer_generator.call_ollama_chat_json", side_effect=OllamaPlannerError("down", code="timeout")):
            ra = self.client.post(ASK_URL, {"question": "How many publications?"}, format="json")
        self.assertEqual(ra.status_code, 200)
        self.assertEqual(ra.data["status"], "ok")
        self.assertEqual(ra.data["data"]["scalar_value"], 1)
        self.assertEqual(ra.data["verification_status"], "fallback_deterministic")
        self.assertIn("1", ra.data["answer"])
        self.assertTrue(any("timeout" in w.lower() for w in ra.data["warnings"]))

    def test_non_prose_outcomes_skip_synthesis_and_explain_result_works(self):
        with patch("assistant.planner.call_ollama_planner") as mock_plan, \
             patch("assistant.answer_generator.call_ollama_chat_json") as mock_syn:
            with self.assertNumQueries(0):
                rr = self.client.post(ASK_URL, {"question": "Show pending associations"}, format="json")
        self.assertEqual(rr.status_code, 200)
        self.assertEqual(rr.data["status"], "restricted")
        self.assertEqual(rr.data["verification_status"], "not_applicable")
        mock_plan.assert_not_called()
        mock_syn.assert_not_called()

        explain_plan = {
            "plan_id": "p_ex",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "n2",
            "nodes": [
                {"id": "n1", "op": "scan", "inputs": [], "output_type": "EntitySet", "args": {"entity": "Publication"}},
                {"id": "n2", "op": "explain_result", "inputs": ["n1"], "output_type": "RecordSet", "args": {"explain_target": "visibility"}},
            ],
        }
        with patch("assistant.planner.call_ollama_planner", return_value=explain_plan), \
             patch("assistant.answer_generator.call_ollama_chat_json", side_effect=OllamaPlannerError("down", code="service_unavailable")):
            re = self.client.post(ASK_URL, {"question": "Explain visibility rules"}, format="json")
        self.assertEqual(re.status_code, 200)
        self.assertTrue(re.data["evidence"]["is_explain_result"])
        self.assertEqual(re.data["citations"], [])
        self.assertIn("PUBLIC scope", re.data["answer"])

    def test_v1_ask_endpoint_remains_operational(self):
        rv1 = self.client.post(V1_ASK_URL, {"question": "How many publications?"}, format="json")
        self.assertEqual(rv1.status_code, 200)
        self.assertIn("answer", rv1.data)
        self.assertIn("evidence", rv1.data)
