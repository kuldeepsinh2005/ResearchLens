"""Deterministic Stage A tests: Q&A admission, env validation, and failure isolation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import MagicMock, patch

from django.db import connections
from django.test import SimpleTestCase, TestCase, override_settings
import httpx
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from assistant.admission import (
    OVERLOADED_MESSAGE,
    QAOverloadedError,
    build_ollama_httpx_timeout,
    build_qa_overloaded_v1_response,
    build_qa_overloaded_v2_ask_response,
    build_qa_overloaded_v2_plan_response,
    get_qa_admission_snapshot,
    qa_admission_slot,
    reset_qa_admission_state,
)
from assistant.views import AssistantV2AskView
from config.env_validation import (
    parse_float_env,
    parse_int_env,
    validate_float_value,
    validate_int_value,
)
from departments.models import Department
from faculty.models import FacultyProfile
from publications.embedding_client import EmbeddingClientError
from publications.embedding_sync import sync_publication_embedding
from publications.models import MetadataSource, Publication


class StageAEnvValidationTests(SimpleTestCase):
    def test_valid_values_and_defaults_when_unset(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(parse_int_env("QA_MAX_CONCURRENT", 2, min_value=1, max_value=8), 2)
            self.assertEqual(parse_int_env("QA_MAX_WAITING", 2, min_value=0, max_value=8), 2)
            self.assertEqual(
                parse_float_env("QA_QUEUE_WAIT_SECONDS", 2.0, min_value=0.5, max_value=30.0),
                2.0,
            )

        with patch.dict("os.environ", {"QA_MAX_CONCURRENT": "4", "QA_MAX_WAITING": "0"}, clear=True):
            self.assertEqual(parse_int_env("QA_MAX_CONCURRENT", 2, min_value=1, max_value=8), 4)
            self.assertEqual(parse_int_env("QA_MAX_WAITING", 2, min_value=0, max_value=8), 0)

    def test_rejects_invalid_integer_values(self):
        for bad in ("", "abc", "2.5", "true", "false", True, False, 0, -1, 9, "0", "9", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_int_value("QA_MAX_CONCURRENT", bad, min_value=1, max_value=8)

    def test_rejects_invalid_float_values(self):
        for bad in ("", "abc", "nan", "NaN", "inf", "-inf", float("nan"), float("inf"), 0, -1.0, 0.2, 31.0, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_float_value("QA_QUEUE_WAIT_SECONDS", bad, min_value=0.5, max_value=30.0)


@override_settings(QA_MAX_CONCURRENT=2, QA_MAX_WAITING=1, QA_QUEUE_WAIT_SECONDS=5.0)
class StageAQAAdmissionTests(SimpleTestCase):
    def setUp(self):
        super().setUp()
        reset_qa_admission_state()
        self.addCleanup(reset_qa_admission_state)

    def test_active_limit_enforced_and_waiting_bounded(self):
        entered_active = threading.Event()
        both_active = threading.Barrier(2, timeout=5.0)
        release_active = threading.Event()
        waiter_started = threading.Event()
        waiter_done = threading.Event()
        errors: list[BaseException] = []

        def _hold_active():
            try:
                with qa_admission_slot():
                    entered_active.set()
                    both_active.wait()
                    release_active.wait(timeout=5.0)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        def _wait_in_queue():
            try:
                waiter_started.set()
                with qa_admission_slot():
                    pass
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                waiter_done.set()

        t1 = threading.Thread(target=_hold_active)
        t2 = threading.Thread(target=_hold_active)
        t1.start()
        t2.start()
        self.assertTrue(entered_active.wait(timeout=5.0))

        # Wait deterministically until both active slots are occupied.
        deadline_active = threading.Event()
        for _ in range(200):
            snap = get_qa_admission_snapshot()
            if snap["active"] == 2:
                deadline_active.set()
                break
            deadline_active.wait(timeout=0.01)
        self.assertTrue(deadline_active.is_set(), f"Expected 2 active slots, got {get_qa_admission_snapshot()}")

        # One thread enters the single waiting slot.
        tw = threading.Thread(target=_wait_in_queue)
        tw.start()
        self.assertTrue(waiter_started.wait(timeout=5.0))
        deadline_wait = threading.Event()
        for _ in range(200):
            snap = get_qa_admission_snapshot()
            if snap["waiting"] == 1:
                deadline_wait.set()
                break
            deadline_wait.wait(timeout=0.01)
        self.assertTrue(deadline_wait.is_set(), f"Expected 1 waiting slot, got {get_qa_admission_snapshot()}")

        # A 4th concurrent caller must be rejected immediately (active=2, waiting=1 full).
        with self.assertRaises(QAOverloadedError) as ctx:
            with qa_admission_slot():
                pass
        self.assertEqual(ctx.exception.code, "qa_overloaded")
        self.assertGreaterEqual(ctx.exception.retry_after, 1)

        # Release active slots and confirm waiter proceeds and all slots return to 0.
        release_active.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        tw.join(timeout=5.0)
        self.assertTrue(waiter_done.is_set())
        self.assertEqual(errors, [])

        snap = get_qa_admission_snapshot()
        self.assertEqual(snap["active"], 0)
        self.assertEqual(snap["waiting"], 0)

    def test_exception_releases_active_slot(self):
        with self.assertRaises(RuntimeError):
            with qa_admission_slot():
                self.assertEqual(get_qa_admission_snapshot()["active"], 1)
                raise RuntimeError("boom")
        snap = get_qa_admission_snapshot()
        self.assertEqual(snap["active"], 0)
        self.assertEqual(snap["waiting"], 0)

    @override_settings(QA_MAX_CONCURRENT=1, QA_MAX_WAITING=1, QA_QUEUE_WAIT_SECONDS=0.5)
    def test_queue_wait_timeout_releases_waiting_slot_and_active_slot(self):
        active_entered = threading.Event()
        release_active = threading.Event()

        def _hold():
            with qa_admission_slot():
                active_entered.set()
                release_active.wait(timeout=5.0)

        t = threading.Thread(target=_hold)
        t.start()
        self.assertTrue(active_entered.wait(timeout=5.0))

        with self.assertRaises(QAOverloadedError):
            with qa_admission_slot():
                pass

        # Waiting slot must already be released even while active slot is still held.
        snap_mid = get_qa_admission_snapshot()
        self.assertEqual(snap_mid["active"], 1)
        self.assertEqual(snap_mid["waiting"], 0)

        release_active.set()
        t.join(timeout=5.0)
        snap_after = get_qa_admission_snapshot()
        self.assertEqual(snap_after["active"], 0)
        self.assertEqual(snap_after["waiting"], 0)

    def test_reentrant_acquisition_does_not_deadlock(self):
        with qa_admission_slot():
            with qa_admission_slot():
                self.assertEqual(get_qa_admission_snapshot()["active"], 1)
        self.assertEqual(get_qa_admission_snapshot()["active"], 0)

    def test_overload_responses_include_retry_after_and_frontend_contract(self):
        exc = QAOverloadedError(retry_after=2)

        r_v2_ask = build_qa_overloaded_v2_ask_response(exc, duration_ms=1.5)
        self.assertEqual(r_v2_ask.status_code, 503)
        self.assertEqual(r_v2_ask["Retry-After"], "2")
        self.assertEqual(r_v2_ask.data["status"], "service_unavailable")
        self.assertEqual(r_v2_ask.data["error_code"], "qa_overloaded")
        self.assertEqual(r_v2_ask.data["answer"], OVERLOADED_MESSAGE)
        self.assertEqual(r_v2_ask.data["detail"], OVERLOADED_MESSAGE)
        self.assertEqual(r_v2_ask.data["warnings"], [OVERLOADED_MESSAGE])
        self.assertEqual(r_v2_ask.data["citations"], [])

        r_v2_plan = build_qa_overloaded_v2_plan_response(exc, duration_ms=1.2)
        self.assertEqual(r_v2_plan.status_code, 503)
        self.assertEqual(r_v2_plan["Retry-After"], "2")
        self.assertEqual(r_v2_plan.data["error_code"], "qa_overloaded")
        self.assertEqual(r_v2_plan.data["detail"], OVERLOADED_MESSAGE)

        r_v1 = build_qa_overloaded_v1_response(exc)
        self.assertEqual(r_v1.status_code, 503)
        self.assertEqual(r_v1["Retry-After"], "2")
        self.assertEqual(r_v1.data["status"], "error")
        self.assertEqual(r_v1.data["error_code"], "qa_overloaded")
        self.assertEqual(r_v1.data["answer"], OVERLOADED_MESSAGE)
        self.assertEqual(r_v1.data["detail"], OVERLOADED_MESSAGE)

    @override_settings(OLLAMA_CONNECT_TIMEOUT_SECONDS=4.0)
    def test_ollama_httpx_timeout_uses_short_connect_timeout(self):
        timeout = build_ollama_httpx_timeout(25.0)
        self.assertIsInstance(timeout, httpx.Timeout)
        self.assertEqual(timeout.connect, 4.0)
        self.assertEqual(timeout.read, 25.0)

        short_timeout = build_ollama_httpx_timeout(2.0)
        self.assertEqual(short_timeout.connect, 2.0)
        self.assertEqual(short_timeout.read, 2.0)


@override_settings(
    QA_MAX_CONCURRENT=1,
    QA_MAX_WAITING=0,
    QA_QUEUE_WAIT_SECONDS=0.5,
    ASSISTANT_V2_PLANNER_MODE="query_spec",
)
class StageAFailureIsolationTests(TestCase):
    def setUp(self):
        super().setUp()
        reset_qa_admission_state()
        self.addCleanup(reset_qa_admission_state)
        self.dept = Department.objects.create(name="Computer Engineering", code="CE", is_active=True)
        self.user = User.objects.create_user(
            email="stagea.fac@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Stage A Faculty",
            designation="Professor",
        )
        self.pub = Publication.objects.create(
            title="Isolation Test Paper",
            publication_year=2025,
            venue_name="Test Venue",
            metadata_source=MetadataSource.MANUAL,
        )

    def test_invalid_auth_and_malformed_requests_do_not_consume_qa_slot(self):
        client = APIClient()

        # Invalid Bearer JWT is rejected in DRF initial() before post() or slot acquisition.
        resp_bad_jwt = client.post(
            "/api/v1/assistant/v2/ask/",
            {"question": "List papers"},
            format="json",
            HTTP_AUTHORIZATION="Bearer invalid.jwt.token",
        )
        self.assertEqual(resp_bad_jwt.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertEqual(get_qa_admission_snapshot()["active"], 0)

        # Unauthenticated request rejected if endpoint requires auth.
        with patch.object(AssistantV2AskView, "permission_classes", [IsAuthenticated]):
            resp_unauth = client.post(
                "/api/v1/assistant/v2/ask/",
                {"question": "List papers"},
                format="json",
            )
        self.assertEqual(resp_unauth.status_code, status.HTTP_401_UNAUTHORIZED)
        self.assertEqual(get_qa_admission_snapshot()["active"], 0)

        # Hold the single active Q&A slot in a DIFFERENT thread (simulating another client).
        slot_held = threading.Event()
        release_slot = threading.Event()

        def _occupy_slot():
            with qa_admission_slot():
                slot_held.set()
                release_slot.wait(timeout=5.0)

        holder = threading.Thread(target=_occupy_slot)
        holder.start()
        self.assertTrue(slot_held.wait(timeout=5.0))
        try:
            # Malformed payload returns 400 before acquiring a slot even when Q&A is saturated.
            resp_bad_body = client.post(
                "/api/v1/assistant/v2/ask/",
                {"question": "   "},
                format="json",
            )
            self.assertEqual(resp_bad_body.status_code, status.HTTP_400_BAD_REQUEST)

            resp_bad_v1 = client.post(
                "/api/v1/assistant/ask/",
                {"question": "   "},
                format="json",
            )
            self.assertEqual(resp_bad_v1.status_code, status.HTTP_400_BAD_REQUEST)

            # Valid v2 ask hits immediate 503 + Retry-After while slot is held.
            resp_busy = client.post(
                "/api/v1/assistant/v2/ask/",
                {"question": "How many papers exist?"},
                format="json",
            )
            self.assertEqual(resp_busy.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
            self.assertIn("Retry-After", resp_busy)
            self.assertEqual(resp_busy.data["error_code"], "qa_overloaded")
            self.assertEqual(resp_busy.data["status"], "service_unavailable")

            # Ordinary portal endpoints remain completely unaffected.
            self.assertEqual(client.get("/api/v1/health/").status_code, status.HTTP_200_OK)
            self.assertEqual(client.get("/api/v1/departments/").status_code, status.HTTP_200_OK)
            self.assertEqual(client.get("/api/v1/faculty/").status_code, status.HTTP_200_OK)
        finally:
            release_slot.set()
            holder.join(timeout=5.0)

        self.assertEqual(get_qa_admission_snapshot()["active"], 0)

    def test_ollama_timeout_releases_slot_and_ordinary_apis_stay_ok(self):
        client = APIClient()
        with patch(
            "assistant.ollama_client.httpx.Client",
            side_effect=httpx.ReadTimeout("slow"),
        ):
            resp = client.post(
                "/api/v1/assistant/v2/ask/",
                {"question": "How many publications exist?"},
                format="json",
            )
        self.assertEqual(resp.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
        self.assertEqual(get_qa_admission_snapshot()["active"], 0)
        self.assertEqual(get_qa_admission_snapshot()["waiting"], 0)
        self.assertEqual(client.get("/api/v1/health/").status_code, status.HTTP_200_OK)

    def test_v2_ask_success_contract_preserved_and_slot_released(self):
        client = APIClient()
        spec = {
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "intent": "count",
            "target_entity": "Publication",
            "count_unit": "UNIQUE_PUBLICATIONS",
            "subject_entities": [],
            "filters": [],
            "group_by": [],
            "rank_by": None,
            "limit": None,
            "comparison_years": [],
            "relationship": None,
            "include_related_faculty": False,
        }
        with (
            patch("assistant.query_spec.call_ollama_query_spec", return_value=spec),
            patch(
                "assistant.answer_generator.call_ollama_chat_json",
                return_value=(
                    {"segments": [{"text": "There is 1 publication.", "citations": []}], "limitations_note": None},
                    {},
                ),
            ),
        ):
            resp = client.post(
                "/api/v1/assistant/v2/ask/",
                {"question": "How many papers exist?"},
                format="json",
            )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        for key in (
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
            "answer",
            "citations",
            "evidence",
            "verification_status",
            "verification_issues",
        ):
            self.assertIn(key, resp.data)
        self.assertEqual(get_qa_admission_snapshot()["active"], 0)

    def test_v1_plan_only_acquires_slot_on_llm_fallback_and_handles_overload(self):
        client = APIClient()
        slot_held = threading.Event()
        release_slot = threading.Event()

        def _occupy_slot():
            with qa_admission_slot():
                slot_held.set()
                release_slot.wait(timeout=5.0)

        with override_settings(QUERY_PLANNER_LLM_FALLBACK_ENABLED=True):
            holder = threading.Thread(target=_occupy_slot)
            holder.start()
            self.assertTrue(slot_held.wait(timeout=5.0))
            try:
                # Rule-matched query never needs Ollama and succeeds even when Q&A is busy.
                r_rule = client.post(
                    "/api/v1/assistant/plan/",
                    {"question": "Find papers about neural networks"},
                    format="json",
                )
                self.assertEqual(r_rule.status_code, status.HTTP_200_OK)

                # Fallback query tries to acquire a Q&A slot and fails fast with JSON 503 + Retry-After.
                r_fb = client.post(
                    "/api/v1/assistant/plan/",
                    {"question": "vague ambiguous phrase"},
                    format="json",
                )
                self.assertEqual(r_fb.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)
                self.assertIn("Retry-After", r_fb)
                self.assertEqual(r_fb.data["error_code"], "qa_overloaded")
            finally:
                release_slot.set()
                holder.join(timeout=5.0)

    def test_nlp_unavailable_does_not_break_crud_or_hybrid_or_extract_topics(self):
        client = APIClient()
        client.force_authenticate(user=self.user)

        with (
            patch(
                "publications.embedding_sync.generate_embeddings",
                side_effect=EmbeddingClientError("NLP down", code="connection_error"),
            ) as mock_sync_embed,
            patch(
                "publications.retrieval.generate_embeddings",
                side_effect=EmbeddingClientError("NLP down", code="connection_error"),
            ),
            patch(
                "publications.nlp_client.httpx.Client",
                side_effect=httpx.ConnectError("NLP down"),
            ),
        ):
            # Sync remains nonfatal and passes bounded 5s read timeout.
            sync_status = sync_publication_embedding(self.pub.id)
            self.assertEqual(sync_status, "failed")
            self.assertEqual(mock_sync_embed.call_args.kwargs["read_timeout"], 5.0)
            self.assertEqual(mock_sync_embed.call_args.kwargs["connect_timeout"], 3.0)

            # Ordinary CRUD, extract-topics, and hybrid search still return 200 gracefully.
            self.assertEqual(client.get("/api/v1/publications/").status_code, status.HTTP_200_OK)
            r_topics = client.post(
                "/api/v1/publications/extract-topics/",
                {"title": "Graph Neural Networks"},
                format="json",
            )
            self.assertEqual(r_topics.status_code, status.HTTP_200_OK)
            self.assertFalse(r_topics.data["available"])

            r_hyb = client.get("/api/v1/publications/search/hybrid/?q=Isolation")
            self.assertEqual(r_hyb.status_code, status.HTTP_200_OK)
            self.assertTrue(r_hyb.data["degraded"])

            # Existing permissions remain enforced.
            anon = APIClient()
            self.assertEqual(
                anon.post("/api/v1/publications/extract-topics/", {"title": "Test"}, format="json").status_code,
                status.HTTP_401_UNAUTHORIZED,
            )

    def test_release_idle_db_connections_preserves_atomic_blocks(self):
        # Inside TestCase atomic block, release_idle_db_connections must not break active tx.
        from assistant.admission import release_idle_db_connections

        self.assertTrue(connections["default"].in_atomic_block)
        release_idle_db_connections()
        self.assertEqual(Publication.objects.count(), 1)
