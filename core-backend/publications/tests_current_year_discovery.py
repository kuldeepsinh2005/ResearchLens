"""Focused tests for Discover Current Year's Works filtering and preservation."""

from __future__ import annotations

import datetime
from unittest.mock import MagicMock, patch

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .discovery import preview_faculty_works_discovery
from .providers import OpenAlexClient


def _mock_oa_work(title: str, year: int, doi: str):
    return {
        "id": f"https://openalex.org/W{year}",
        "title": title,
        "publication_year": year,
        "doi": f"https://doi.org/{doi}",
        "authorships": [{"author": {"display_name": "Alice Patel"}, "raw_author_name": "Alice Patel"}],
        "primary_location": {"source": {"display_name": "IEEE Access"}, "landing_page_url": f"https://doi.org/{doi}"},
    }


class CurrentYearDiscoveryTests(TestCase):
    """Covers dynamic current-year OpenAlex filtering and preservation of Discover My Works."""

    def setUp(self):
        self.client = APIClient()
        self.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        self.user = User.objects.create_user(
            email="alice.year@ddu.ac.in",
            password="StrongPassword123!",
            role=UserRole.FACULTY,
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
            openalex_id="A1234567890",
            is_active=True,
        )

    def test_openalex_fetch_author_works_applies_publication_year_filter(self):
        captured_params = []

        def _fake_get(url, params=None):
            captured_params.append(dict(params or {}))
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "results": [
                    _mock_oa_work("Current Paper", 2027, "10.1000/curr-2027"),
                    _mock_oa_work("Old Paper", 2025, "10.1000/old-2025"),
                ],
                "meta": {"next_cursor": None},
            }
            return resp

        cm = MagicMock()
        cm.__enter__.return_value.get.side_effect = _fake_get

        with patch("publications.providers.httpx.Client", return_value=cm):
            res = OpenAlexClient().fetch_author_works(
                openalex_id="A1234567890",
                publication_year=2027,
            )

        self.assertIn("publication_year:2027", captured_params[0]["filter"])
        self.assertEqual(len(res["candidates"]), 1)
        self.assertEqual(res["candidates"][0]["publication_year"], 2027)

    def test_preview_current_year_only_uses_dynamic_year_and_preserves_default(self):
        fake_verify = {
            "status": "VERIFIED_MATCH",
            "normalized_identifier": "A1234567890",
            "warning": None,
        }
        oa_instance = MagicMock()
        oa_instance.fetch_author_works.return_value = {
            "candidates": [
                {"title": "Paper 2027", "publication_year": 2027, "doi": "10.1000/p27", "authors": []},
                {"title": "Paper 2026", "publication_year": 2026, "doi": "10.1000/p26", "authors": []},
            ],
            "warnings": [],
            "status": "OK",
        }

        with (
            patch("publications.discovery.verify_researcher_identifier", return_value=fake_verify),
            patch("publications.discovery.OpenAlexClient", return_value=oa_instance),
            patch("publications.discovery.timezone.localdate", return_value=datetime.date(2027, 6, 15)),
        ):
            # Current-year-only discovery filters to 2027 dynamically
            curr_res = preview_faculty_works_discovery(
                self.faculty,
                enrich_incomplete=False,
                current_year_only=True,
            )
            self.assertEqual(curr_res["publication_year_filter"], 2027)
            self.assertEqual(len(curr_res["candidates"]), 1)
            self.assertEqual(curr_res["candidates"][0]["candidate"]["publication_year"], 2027)
            oa_instance.fetch_author_works.assert_called_with(
                openalex_id="A1234567890",
                orcid=None,
                publication_year=2027,
            )

            # Default Discover My Works stays unrestricted
            all_res = preview_faculty_works_discovery(
                self.faculty,
                enrich_incomplete=False,
            )
            self.assertIsNone(all_res["publication_year_filter"])
            self.assertEqual(len(all_res["candidates"]), 2)
            oa_instance.fetch_author_works.assert_called_with(
                openalex_id="A1234567890",
                orcid=None,
                publication_year=None,
            )

    def test_api_endpoint_accepts_current_year_only(self):
        self.client.force_authenticate(user=self.user)
        with patch(
            "publications.views.preview_faculty_works_discovery",
            return_value={"status": "OK", "publication_year_filter": 2026, "candidates": [], "warnings": []},
        ) as mock_preview:
            r = self.client.post(
                "/api/v1/discovery/faculty-works/",
                {"current_year_only": True},
                format="json",
            )
        self.assertEqual(r.status_code, 200)
        mock_preview.assert_called_once_with(
            self.faculty,
            enrich_incomplete=True,
            current_year_only=True,
        )
