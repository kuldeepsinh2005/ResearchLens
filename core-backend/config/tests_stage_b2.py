"""Stage B2 focused security, validation, throttling, and Area F regression tests."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from unittest.mock import patch

from django.core.cache import cache
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from assistant.runtime_types import ExecutionContext
from assistant.tool_agent import _CitationBook, _tool_find_similar_faculty
from config.env_validation import (
    validate_allowed_hosts,
    validate_db_password,
    validate_http_url,
    validate_origin_list,
)
from departments.models import Department
from faculty.models import FacultyProfile
from publications.deduplication import classify_publication_candidate
from publications.models import (
    ApprovalStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)
from publications.serializers import (
    MAX_DISCOVERY_BIBTEX_CHARS,
    MAX_DISCOVERY_RECORDS,
    DiscoveryPreviewSerializer,
)


def _base_prod_env(**overrides: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.getcwd(),
        "DJANGO_SETTINGS_MODULE": "config.settings_prod",
        "DJANGO_SECRET_KEY": "stageb2-test-secret-key-at-least-50-characters-long-12345",
        "DJANGO_DEBUG": "False",
        "DJANGO_ALLOWED_HOSTS": "localhost,127.0.0.1,backend-web,backend-qa",
        "POSTGRES_DB": "researchlens_test",
        "POSTGRES_USER": "rl_test",
        "POSTGRES_PASSWORD": "test-only-password",
    }
    env.update(overrides)
    return env


def _run_prod_import(env: dict[str, str], code: str = "import config.wsgi") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class StageB2EnvValidationUnitTests(SimpleTestCase):
    def test_validate_db_password(self):
        # Existing Stage A test fixture passwords must remain valid.
        validate_db_password("test-only-password")
        validate_db_password("sat-only-not-real-password-12345")
        validate_db_password("StrongUniquePass!2026")

        for bad in (
            "",
            "   ",
            "short",
            "postgres",
            "password",
            "admin",
            "changeme",
            "changeme_local_admin",
            "replace-with-strong-unique-db-password",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as ctx:
                    validate_db_password(bad)
                if bad.strip():
                    self.assertNotIn(bad.strip(), str(ctx.exception))

    def test_validate_allowed_hosts(self):
        self.assertEqual(
            validate_allowed_hosts(["localhost", "127.0.0.1", "researchlens.ddu.lan"]),
            ["localhost", "127.0.0.1", "researchlens.ddu.lan"],
        )
        for bad in ([], ["   "], ["*"], ["example.com", "*"], ["https://example.com"], ["bad host"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_allowed_hosts(bad)

    def test_validate_http_url_and_origins(self):
        self.assertEqual(validate_http_url("OLLAMA_BASE_URL", "http://host.docker.internal:11434/"), "http://host.docker.internal:11434")
        self.assertEqual(validate_http_url("OLLAMA_BASE_URL", "https://ollama.ddu.lan", require_https=True), "https://ollama.ddu.lan")
        for bad_url in ("", "ftp://host:21", "not-a-url", "http://host:badport", "http://host with space"):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    validate_http_url("OLLAMA_BASE_URL", bad_url)

        self.assertEqual(
            validate_origin_list("DJANGO_CSRF_TRUSTED_ORIGINS", ["https://researchlens.ddu.lan:8443/"], require_https=True),
            ["https://researchlens.ddu.lan:8443"],
        )
        with self.assertRaises(ValueError):
            validate_origin_list("DJANGO_CSRF_TRUSTED_ORIGINS", ["http://researchlens.ddu.lan"], require_https=True)
        with self.assertRaises(ValueError):
            validate_origin_list("DJANGO_CSRF_TRUSTED_ORIGINS", ["https://researchlens.ddu.lan/path"])


class StageB2ProdStartupTests(SimpleTestCase):
    def test_prod_rejects_invalid_settings_without_leaking_secrets(self):
        secret_pw = "short-secret!"
        bad_cases = [
            ("weak_pw", {"POSTGRES_PASSWORD": "changeme_local_admin"}),
            ("short_pw", {"POSTGRES_PASSWORD": secret_pw}),
            ("wildcard_host", {"DJANGO_ALLOWED_HOSTS": "*"}),
            ("bad_email_port", {"EMAIL_PORT": "abc"}),
            ("bad_hsts", {"DJANGO_SECURE_HSTS_SECONDS": "-5"}),
            ("bad_num_proxies", {"DJANGO_NUM_PROXIES": "9"}),
            ("bad_embed_dim", {"EMBEDDING_DIMENSIONS": "0"}),
            ("nan_sim", {"PUBLICATION_VECTOR_MIN_SIMILARITY": "NaN"}),
            ("inf_timeout", {"OLLAMA_ANSWER_TIMEOUT_SECONDS": "inf"}),
            ("bad_ollama_url", {"OLLAMA_BASE_URL": "ftp://invalid"}),
            ("bad_nlp_url", {"NLP_SERVICE_URL": "not-a-url"}),
            ("http_csrf_when_ssl_redirect", {"DJANGO_SECURE_SSL_REDIRECT": "True", "DJANGO_CSRF_TRUSTED_ORIGINS": "http://rl.lan"}),
            ("empty_answer_model", {"OLLAMA_ANSWER_MODEL": "   "}),
            ("empty_planner_model", {"QUERY_PLANNER_OLLAMA_MODEL": ""}),
        ]
        for label, overrides in bad_cases:
            with self.subTest(label=label):
                proc = _run_prod_import(_base_prod_env(**overrides))
                self.assertNotEqual(proc.returncode, 0, msg=f"Expected failure for {label}")
                self.assertIn("ImproperlyConfigured", proc.stderr)
                if label == "short_pw":
                    self.assertNotIn(secret_pw, proc.stderr)

    def test_prod_proxy_health_exempt_and_no_ollama_call_on_import(self):
        code = (
            "import urllib.request\n"
            "def boom(*a, **k):\n"
            "    raise AssertionError('Unexpected network call on import!')\n"
            "urllib.request.urlopen = boom\n"
            "from django.conf import settings\n"
            "from rest_framework.settings import api_settings\n"
            "from rest_framework.test import APIRequestFactory\n"
            "from rest_framework.throttling import SimpleRateThrottle\n"
            "import config.wsgi\n"
            "assert settings.REST_FRAMEWORK['NUM_PROXIES'] == 1\n"
            "assert api_settings.NUM_PROXIES == 1\n"
            "assert settings.SECURE_PROXY_SSL_HEADER == ('HTTP_X_FORWARDED_PROTO', 'https')\n"
            "assert settings.USE_X_FORWARDED_HOST is False\n"
            "assert settings.X_FRAME_OPTIONS == 'DENY'\n"
            "assert r'^api/v1/health/?$' in settings.SECURE_REDIRECT_EXEMPT\n"
            "rf = APIRequestFactory()\n"
            "req1 = rf.get('/api/v1/auth/login/', HTTP_X_FORWARDED_FOR='10.0.0.1, 192.168.1.50')\n"
            "req2 = rf.get('/api/v1/auth/login/', HTTP_X_FORWARDED_FOR='10.0.0.99, 192.168.1.50')\n"
            "t = SimpleRateThrottle.__new__(SimpleRateThrottle)\n"
            "assert t.get_ident(req1) == '192.168.1.50', t.get_ident(req1)\n"
            "assert t.get_ident(req2) == '192.168.1.50', t.get_ident(req2)\n"
            "print('PROD_IMPORT_OK')\n"
        )
        proc = _run_prod_import(_base_prod_env(DJANGO_SECURE_SSL_REDIRECT="True", DJANGO_CSRF_TRUSTED_ORIGINS="https://rl.ddu.lan"), code=code)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("PROD_IMPORT_OK", proc.stdout)

    def test_prod_num_proxies_zero_disables_proxy_ssl_header(self):
        code = (
            "from django.conf import settings; "
            "assert settings.REST_FRAMEWORK['NUM_PROXIES'] == 0; "
            "assert settings.SECURE_PROXY_SSL_HEADER is None; "
            "print('ZERO_PROXY_OK')"
        )
        proc = _run_prod_import(_base_prod_env(DJANGO_NUM_PROXIES="0"), code=code)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("ZERO_PROXY_OK", proc.stdout)


class StageB2ThrottlingAndSecurityAPITests(TestCase):
    def setUp(self):
        super().setUp()
        cache.clear()
        self.client = APIClient()
        self.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.admin_user = User.objects.create_user(
            email="b2admin@ddu.ac.in",
            password="AdminStrongPassword123!",
            role=UserRole.SUPER_ADMIN,
        )

    def tearDown(self):
        cache.clear()
        super().tearDown()

    def test_auth_retrieval_and_legacy_plan_throttles_and_xff_spoof_resistance(self):
        from rest_framework.throttling import ScopedRateThrottle

        test_rates = {
            "auth_login": "2/min",
            "auth_refresh": "2/min",
            "retrieval_search": "2/min",
            "assistant_plan": "2/min",
            "assistant_ask": "15/min",
            "assistant_v2_plan": "15/min",
            "assistant_v2_ask": "15/min",
            "password_reset_request": "5/hour",
            "password_reset_confirm": "10/hour",
        }
        with patch.object(ScopedRateThrottle, "THROTTLE_RATES", test_rates), \
             patch("rest_framework.throttling.api_settings.NUM_PROXIES", 1):
            # Spoofing left-most X-Forwarded-For must NOT bypass throttling when NUM_PROXIES=1.
            for i in range(2):
                r = self.client.post(
                    "/api/v1/auth/login/",
                    {"email": "nobody@ddu.ac.in", "password": "wrong"},
                    format="json",
                    HTTP_X_FORWARDED_FOR=f"10.0.0.{i}, 192.168.1.50",
                )
                self.assertEqual(r.status_code, status.HTTP_401_UNAUTHORIZED)
            r3 = self.client.post(
                "/api/v1/auth/login/",
                {"email": "nobody@ddu.ac.in", "password": "wrong"},
                format="json",
                HTTP_X_FORWARDED_FOR="10.0.0.99, 192.168.1.50",
            )
            self.assertEqual(r3.status_code, status.HTTP_429_TOO_MANY_REQUESTS)

            for _ in range(2):
                r = self.client.post("/api/v1/auth/refresh/", {"refresh": "invalid"}, format="json")
                self.assertEqual(r.status_code, status.HTTP_401_UNAUTHORIZED)
            self.assertEqual(
                self.client.post("/api/v1/auth/refresh/", {"refresh": "invalid"}, format="json").status_code,
                status.HTTP_429_TOO_MANY_REQUESTS,
            )

            # Retrieval search throttle (AllowAny vector view)
            with patch("publications.retrieval_views.search_publications_vector", return_value=([], "BAAI/bge-small-en-v1.5")):
                self.assertEqual(self.client.get("/api/v1/publications/search/vector/?q=ml").status_code, 200)
                self.assertEqual(self.client.get("/api/v1/publications/search/vector/?q=ml").status_code, 200)
                self.assertEqual(self.client.get("/api/v1/publications/search/vector/?q=ml").status_code, 429)

            # Legacy AssistantPlanView throttle
            for _ in range(2):
                r = self.client.post("/api/v1/assistant/plan/", {"question": "list papers"}, format="json")
                self.assertEqual(r.status_code, 200)
            self.assertEqual(
                self.client.post("/api/v1/assistant/plan/", {"question": "list papers"}, format="json").status_code,
                429,
            )

    def test_admin_duplicate_decision_invalid_uuid_returns_400(self):
        self.client.force_authenticate(user=self.admin_user)
        resp = self.client.get("/api/v1/publications/duplicate-decisions/?publication_id=not-a-uuid")
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("publication_id", resp.data)

        valid_resp = self.client.get(f"/api/v1/publications/duplicate-decisions/?publication_id={uuid.uuid4()}")
        self.assertEqual(valid_resp.status_code, status.HTTP_200_OK)

    def test_discovery_preview_serializer_bounds(self):
        ok_ser = DiscoveryPreviewSerializer(data={"records": [{"title": "Paper"}]})
        self.assertTrue(ok_ser.is_valid(), ok_ser.errors)

        too_many = DiscoveryPreviewSerializer(data={"records": [{"title": f"P{i}"} for i in range(MAX_DISCOVERY_RECORDS + 1)]})
        self.assertFalse(too_many.is_valid())
        self.assertIn("records", too_many.errors)

        too_long = DiscoveryPreviewSerializer(data={"bibtex": "a" * (MAX_DISCOVERY_BIBTEX_CHARS + 1)})
        self.assertFalse(too_long.is_valid())
        self.assertIn("bibtex", too_long.errors)

    def test_deduplication_prefilter_parity_with_full_scan(self):
        p_doi = Publication.objects.create(
            title="Exact DOI Paper",
            publication_year=2020,
            doi="10.1000/exact.1",
            venue_name="Conf A",
            metadata_source=MetadataSource.MANUAL,
        )
        p_title_old = Publication.objects.create(
            title="Graph Neural Networks: A Survey!",
            publication_year=2018,
            venue_name="Journal B",
            metadata_source=MetadataSource.MANUAL,
        )
        p_fuzzy = Publication.objects.create(
            title="Federated Learning for Edge Medical Imaging Systems",
            publication_year=2024,
            venue_name="IEEE Access",
            metadata_source=MetadataSource.MANUAL,
        )
        PublicationAuthor.objects.create(publication=p_title_old, author_name="Alice Patel", author_position=1)
        PublicationAuthor.objects.create(publication=p_fuzzy, author_name="Bob Shah", author_position=1)

        all_pubs = list(Publication.objects.prefetch_related("authors").order_by("created_at", "id"))
        candidates = [
            {"title": "Unrelated Title", "doi": "https://doi.org/10.1000/EXACT.1", "publication_year": 2026},
            {"title": "graph neural networks a survey", "publication_year": 2026, "authors": [{"name": "Alice Patel"}]},
            {"title": "graph neural networks a survey", "publication_year": None, "authors": [{"name": "Alice Patel"}]},
            {"title": "Federated Learning for Edge Medical Imaging System", "publication_year": 2025, "authors": [{"name": "Bob Shah"}]},
            {"title": "Completely Unique Unmatched Paper", "publication_year": 2026},
            {"title": "", "doi": None, "publication_year": 2026},
        ]
        for cand in candidates:
            with self.subTest(cand=cand):
                expected = classify_publication_candidate(cand, existing_publications=all_pubs)
                actual = classify_publication_candidate(cand, existing_publications=None)
                self.assertEqual(actual, expected)
        self.assertEqual(
            classify_publication_candidate(candidates[0], existing_publications=None)["matching_publication_id"],
            str(p_doi.id),
        )

    @override_settings(EMBEDDING_MODEL="BAAI/bge-small-en-v1.5", EMBEDDING_DIMENSIONS=384)
    def test_similar_faculty_filters_active_embedding_model(self):
        u1 = User.objects.create_user(email="f1@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY)
        u2 = User.objects.create_user(email="f2@ddu.ac.in", password="StrongPassword123!", role=UserRole.FACULTY)
        f1 = FacultyProfile.objects.create(user=u1, department=self.dept, full_name="Alpha One", designation="Prof", is_active=True)
        f2 = FacultyProfile.objects.create(user=u2, department=self.dept, full_name="Beta Two", designation="Prof", is_active=True)
        p1 = Publication.objects.create(title="Xyzalpha Unique Token", publication_year=2025, metadata_source=MetadataSource.MANUAL)
        p2 = Publication.objects.create(title="Qwrbeta Distinct Token", publication_year=2025, metadata_source=MetadataSource.MANUAL)
        PublicationAuthor.objects.create(publication=p1, faculty=f1, author_name="Alpha One", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p2, faculty=f2, author_name="Beta Two", author_position=1, approval_status=ApprovalStatus.APPROVED)

        vec_same = [0.0] * 384
        vec_same[0] = 1.0
        # Incompatible model_name must NOT be used for similarity scoring!
        PublicationEmbedding.objects.create(publication=p1, embedding=vec_same, model_name="other-model-v9", content_hash="h1")
        PublicationEmbedding.objects.create(publication=p2, embedding=vec_same, model_name="other-model-v9", content_hash="h2")

        res_wrong_model = _tool_find_similar_faculty({}, _CitationBook(), ExecutionContext())
        self.assertEqual(res_wrong_model["facts"]["total_similar_pairs"], 0)
        self.assertNotIn("embedding", res_wrong_model["facts"]["basis"])

        # Active model embeddings match cleanly.
        PublicationEmbedding.objects.filter(publication_id__in=[p1.id, p2.id]).update(model_name="BAAI/bge-small-en-v1.5")
        res_active = _tool_find_similar_faculty({}, _CitationBook(), ExecutionContext())
        self.assertEqual(res_active["facts"]["total_similar_pairs"], 1)
        self.assertIn("embedding", res_active["facts"]["basis"])
        self.assertEqual(res_active["facts"]["pairs"][0]["semantic_similarity"], 1.0)
