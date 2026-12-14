"""Phase 11 unit and integration tests for the optional FastAPI NLP client and endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .author_matching import match_authors_to_faculty
from .models import Publication
from .nlp_client import extract_topics, suggest_author_matches


class NlpClientFailureIsolationTests(TestCase):
    """Verify nlp_client handles all failure modes safely without raising."""

    def _mock_client(self, *, response=None, side_effect=None):
        client_cm = MagicMock()
        client_inst = client_cm.__enter__.return_value
        if side_effect is not None:
            client_inst.post.side_effect = side_effect
        else:
            client_inst.post.return_value = response
        return client_cm

    def test_suggest_author_matches_success_and_empty_candidates(self):
        empty_res = suggest_author_matches(author_name="A. Sharma", candidates=[])
        self.assertTrue(empty_res["available"])
        self.assertEqual(empty_res["ranked_candidates"], [])
        self.assertTrue(empty_res["ambiguous"])

        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "author_name": "A. Sharma",
            "ranked_candidates": [
                {
                    "faculty_profile_id": "11111111-1111-1111-1111-111111111111",
                    "full_name": "Alice Sharma",
                    "similarity_score": 0.82,
                    "supporting_signals": ["initial_and_surname_match"],
                }
            ],
            "ambiguous": True,
            "advisory_only": True,
        }
        with patch("publications.nlp_client.httpx.Client", return_value=self._mock_client(response=resp)):
            res = suggest_author_matches(
                author_name="A. Sharma",
                candidates=[
                    {
                        "faculty_profile_id": "11111111-1111-1111-1111-111111111111",
                        "full_name": "Alice Sharma",
                    }
                ],
            )
        self.assertTrue(res["available"])
        self.assertTrue(res["advisory_only"])
        self.assertTrue(res["ambiguous"])
        self.assertEqual(len(res["ranked_candidates"]), 1)
        self.assertEqual(res["ranked_candidates"][0]["similarity_score"], 0.82)

    def test_suggest_author_matches_failure_modes(self):
        candidates = [{"faculty_profile_id": "fac-1", "full_name": "Alice Sharma"}]

        # Connection refused
        with patch(
            "publications.nlp_client.httpx.Client",
            return_value=self._mock_client(side_effect=httpx.ConnectError("Connection refused")),
        ):
            res = suggest_author_matches(author_name="A. Sharma", candidates=candidates)
        self.assertFalse(res["available"])
        self.assertEqual(res["ranked_candidates"], [])
        self.assertTrue(res["ambiguous"])

        # Timeout
        with patch(
            "publications.nlp_client.httpx.Client",
            return_value=self._mock_client(side_effect=httpx.ReadTimeout("Timed out")),
        ):
            res = suggest_author_matches(author_name="A. Sharma", candidates=candidates)
        self.assertFalse(res["available"])

        # HTTP 500
        err_resp = MagicMock(status_code=500)
        http_err = httpx.HTTPStatusError("Server error", request=MagicMock(), response=err_resp)
        resp_500 = MagicMock()
        resp_500.raise_for_status.side_effect = http_err
        with patch("publications.nlp_client.httpx.Client", return_value=self._mock_client(response=resp_500)):
            res = suggest_author_matches(author_name="A. Sharma", candidates=candidates)
        self.assertFalse(res["available"])

        # Invalid JSON
        resp_bad_json = MagicMock()
        resp_bad_json.raise_for_status.return_value = None
        resp_bad_json.json.side_effect = ValueError("Invalid JSON")
        with patch("publications.nlp_client.httpx.Client", return_value=self._mock_client(response=resp_bad_json)):
            res = suggest_author_matches(author_name="A. Sharma", candidates=candidates)
        self.assertFalse(res["available"])

        # Malformed response (unknown candidate ID / NaN / Inf / out-of-range score / wrong types)
        for bad_payload in (
            ["not-a-dict"],
            {"ranked_candidates": "not-a-list", "ambiguous": True},
            {
                "ranked_candidates": [
                    {
                        "faculty_profile_id": "unknown-id",
                        "full_name": "Alice Sharma",
                        "similarity_score": 0.9,
                        "supporting_signals": [],
                    }
                ],
                "ambiguous": False,
            },
            {
                "ranked_candidates": [
                    {
                        "faculty_profile_id": "fac-1",
                        "full_name": "Alice Sharma",
                        "similarity_score": float("nan"),
                        "supporting_signals": [],
                    }
                ],
                "ambiguous": False,
            },
            {
                "ranked_candidates": [
                    {
                        "faculty_profile_id": "fac-1",
                        "full_name": "Alice Sharma",
                        "similarity_score": float("inf"),
                        "supporting_signals": [],
                    }
                ],
                "ambiguous": False,
            },
            {
                "ranked_candidates": [
                    {
                        "faculty_profile_id": "fac-1",
                        "full_name": "Alice Sharma",
                        "similarity_score": float("-inf"),
                        "supporting_signals": [],
                    }
                ],
                "ambiguous": False,
            },
            {
                "ranked_candidates": [
                    {
                        "faculty_profile_id": "fac-1",
                        "full_name": "Alice Sharma",
                        "similarity_score": 1.5,
                        "supporting_signals": [],
                    }
                ],
                "ambiguous": False,
            },
        ):
            resp_malformed = MagicMock()
            resp_malformed.raise_for_status.return_value = None
            resp_malformed.json.return_value = bad_payload
            with patch(
                "publications.nlp_client.httpx.Client",
                return_value=self._mock_client(response=resp_malformed),
            ):
                res = suggest_author_matches(author_name="A. Sharma", candidates=candidates)
            self.assertFalse(res["available"])


class AuthorMatchingNlpIntegrationAndExtractTopicsTests(TestCase):
    """Verify author_matching fallback and /api/v1/publications/extract-topics/."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user_fac = User.objects.create_user(
            email="alice.sharma@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.user_admin = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.fac = FacultyProfile.objects.create(
            user=self.user_fac,
            department=self.dept,
            full_name="Alice Sharma",
            designation="Professor",
            research_interests="Distributed Systems",
        )
        self.client = APIClient()

    def test_author_matching_preserves_deterministic_outcome_with_or_without_nlp(self):
        authors = [{"name": "A. Sharma", "author_position": 1}]

        # 1. NLP unavailable -> deterministic AMBIGUOUS_MATCH unchanged
        with patch(
            "publications.nlp_client.httpx.Client",
            side_effect=httpx.ConnectError("Connection refused"),
        ):
            offline_res = match_authors_to_faculty(authors, faculty_profiles=[self.fac])
        self.assertEqual(len(offline_res), 1)
        self.assertEqual(offline_res[0]["outcome"], "AMBIGUOUS_MATCH")
        self.assertIsNone(offline_res[0]["matched_faculty_profile_id"])
        self.assertEqual(offline_res[0]["evidence_type"], "NAME_VARIANT")
        self.assertNotIn("nlp_assistance", offline_res[0])

        # 2. NLP returns high score -> still AMBIGUOUS_MATCH (never auto-promoted)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "author_name": "A. Sharma",
            "ranked_candidates": [
                {
                    "faculty_profile_id": str(self.fac.id),
                    "full_name": "Alice Sharma",
                    "similarity_score": 0.92,
                    "supporting_signals": ["initial_and_surname_match"],
                }
            ],
            "ambiguous": False,
            "advisory_only": True,
        }
        cm = MagicMock()
        cm.__enter__.return_value.post.return_value = resp
        with patch("publications.nlp_client.httpx.Client", return_value=cm):
            online_res = match_authors_to_faculty(authors, faculty_profiles=[self.fac])
        self.assertEqual(online_res[0]["outcome"], "AMBIGUOUS_MATCH")
        self.assertIsNone(online_res[0]["matched_faculty_profile_id"])
        self.assertTrue(online_res[0]["nlp_assistance"]["available"])
        self.assertEqual(online_res[0]["nlp_assistance"]["ranked_candidates"][0]["similarity_score"], 0.92)

    def test_author_matching_bounds_sequential_nlp_calls_per_operation(self):
        authors = [
            {"name": "A. Sharma", "author_position": 1},
            {"name": "Alice S.", "author_position": 2},
            {"name": "A Sharma", "author_position": 3},
        ]
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "author_name": "A. Sharma",
            "ranked_candidates": [],
            "ambiguous": True,
            "advisory_only": True,
        }
        cm = MagicMock()
        cm.__enter__.return_value.post.return_value = resp
        with patch("publications.nlp_client.httpx.Client", return_value=cm) as mock_client:
            res = match_authors_to_faculty(authors, faculty_profiles=[self.fac])
        self.assertEqual(len(res), 3)
        self.assertEqual(mock_client.call_count, 1)

    def test_extract_topics_endpoint_permissions_success_and_graceful_failure(self):
        # Unauthenticated -> 401
        self.assertEqual(
            self.client.post("/api/v1/publications/extract-topics/", {"title": "Test"}, format="json").status_code,
            401,
        )
        # Non-faculty -> 403
        self.client.force_authenticate(user=self.user_admin)
        self.assertEqual(
            self.client.post("/api/v1/publications/extract-topics/", {"title": "Test"}, format="json").status_code,
            403,
        )

        # Faculty success (no DB writes)
        self.client.force_authenticate(user=self.user_fac)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"topics": ["distributed systems", "consensus"]}
        cm = MagicMock()
        cm.__enter__.return_value.post.return_value = resp
        with patch("publications.nlp_client.httpx.Client", return_value=cm):
            ok_res = self.client.post(
                "/api/v1/publications/extract-topics/",
                {"title": "Distributed Systems Consensus", "abstract": "Fault-tolerant consensus."},
                format="json",
            )
        self.assertEqual(ok_res.status_code, 200)
        self.assertTrue(ok_res.data["available"])
        self.assertEqual(ok_res.data["topics"], ["distributed systems", "consensus"])
        self.assertEqual(Publication.objects.count(), 0)

        # Graceful fallback when NLP service is down
        with patch("publications.nlp_client.httpx.Client", side_effect=httpx.ConnectError("down")):
            fb_res = self.client.post(
                "/api/v1/publications/extract-topics/",
                {"title": "Distributed Systems Consensus"},
                format="json",
            )
        self.assertEqual(fb_res.status_code, 200)
        self.assertFalse(fb_res.data["available"])
        self.assertEqual(fb_res.data["topics"], [])
        self.assertIn("warning", fb_res.data)
