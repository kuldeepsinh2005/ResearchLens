"""Tests for 10-per-page pagination and newest-first ordering on faculty publication lists."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import (
    ApprovalStatus,
    MetadataSource,
    Publication,
    PublicationAuthor,
)


class FacultyPublicationsPaginationAndOrderingTests(TestCase):
    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="facpag@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.faculty = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept,
            full_name="Alice Patel",
            designation="Professor",
        )
        self.other_user = User.objects.create_user(
            email="facpag.other@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.other_faculty = FacultyProfile.objects.create(
            user=self.other_user,
            department=self.dept,
            full_name="Bob Mehta",
            designation="Professor",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

    def test_faculty_own_publications_paginates_10_newest_first_with_status_filters(self):
        base_time = datetime.now(timezone.utc)
        created_pubs = []
        # Create 13 publications spanning years 2014..2026 (including equal-year tie check)
        years = [2026, 2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015]
        for idx, yr in enumerate(years):
            pub = Publication.objects.create(
                title=f"FacPag Paper {idx:02d} ({yr})",
                publication_year=yr,
                metadata_source=MetadataSource.MANUAL,
            )
            Publication.objects.filter(pk=pub.id).update(
                created_at=base_time - timedelta(minutes=idx)
            )
            status = ApprovalStatus.APPROVED if idx < 11 else ApprovalStatus.PENDING
            PublicationAuthor.objects.create(
                publication=pub,
                faculty=self.faculty,
                author_name="Alice Patel",
                author_position=1,
                approval_status=status,
                is_removed=False,
            )
            created_pubs.append(pub)

        # Page 1: exactly 10 newest records
        r1 = self.client.get("/api/v1/faculty/me/publications/?page=1")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.data["count"], 13)
        self.assertEqual(len(r1.data["results"]), 10)
        self.assertIsNotNone(r1.data["next"])
        self.assertIsNone(r1.data["previous"])
        self.assertEqual(
            [row["publication"]["id"] for row in r1.data["results"]],
            [str(p.id) for p in created_pubs[:10]],
        )

        # Page 2: remaining 3 oldest records
        r2 = self.client.get("/api/v1/faculty/me/publications/?page=2")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(len(r2.data["results"]), 3)
        self.assertIsNone(r2.data["next"])
        self.assertIsNotNone(r2.data["previous"])
        self.assertEqual(
            [row["publication"]["id"] for row in r2.data["results"]],
            [str(p.id) for p in created_pubs[10:]],
        )

        # Status filter + pagination
        r_pending = self.client.get("/api/v1/faculty/me/publications/?status=PENDING")
        self.assertEqual(r_pending.status_code, 200)
        self.assertEqual(r_pending.data["count"], 2)
        self.assertEqual(len(r_pending.data["results"]), 2)

        r_approved_p2 = self.client.get("/api/v1/faculty/me/publications/?status=APPROVED&page=2")
        self.assertEqual(r_approved_p2.status_code, 200)
        self.assertEqual(r_approved_p2.data["count"], 11)
        self.assertEqual(len(r_approved_p2.data["results"]), 1)

        # Out-of-range page -> 404 Invalid page.
        r_oob = self.client.get("/api/v1/faculty/me/publications/?page=3")
        self.assertEqual(r_oob.status_code, 404)

        # Other faculty sees zero of Alice's associations
        self.client.force_authenticate(user=self.other_user)
        r_other = self.client.get("/api/v1/faculty/me/publications/")
        self.assertEqual(r_other.status_code, 200)
        self.assertEqual(r_other.data["count"], 0)

    def test_faculty_dismissed_publications_paginates_10_newest_first(self):
        base_time = datetime.now(timezone.utc)
        fac_id_str = str(self.faculty.id)
        created_pubs = []
        for idx in range(12):
            yr = 2026 - idx
            pub = Publication.objects.create(
                title=f"Dismissed Paper {idx:02d} ({yr})",
                publication_year=yr,
                metadata_source=MetadataSource.MANUAL,
            )
            Publication.objects.filter(pk=pub.id).update(
                created_at=base_time - timedelta(minutes=idx)
            )
            PublicationAuthor.objects.create(
                publication=pub,
                faculty=None,
                author_name="Alice Patel",
                author_position=1,
                approval_status=None,
                unclaimed_faculty_ids=[{"faculty_id": fac_id_str, "reason": "UNCLAIMED"}],
            )
            created_pubs.append(pub)

        r1 = self.client.get("/api/v1/publications/my-dismissed/?page=1")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.data["count"], 12)
        self.assertEqual(len(r1.data["results"]), 10)
        self.assertIsNotNone(r1.data["next"])
        self.assertEqual(
            [str(row["publication_id"]) for row in r1.data["results"]],
            [str(p.id) for p in created_pubs[:10]],
        )

        r2 = self.client.get("/api/v1/publications/my-dismissed/?page=2")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(len(r2.data["results"]), 2)
        self.assertIsNone(r2.data["next"])
        self.assertEqual(
            [str(row["publication_id"]) for row in r2.data["results"]],
            [str(p.id) for p in created_pubs[10:]],
        )

        # Equal-year tie-breaker: publication__created_at DESC, then -publication_id
        tie_a = Publication.objects.create(
            title="Tie A", publication_year=2027, metadata_source=MetadataSource.MANUAL
        )
        tie_b = Publication.objects.create(
            title="Tie B", publication_year=2027, metadata_source=MetadataSource.MANUAL
        )
        Publication.objects.filter(pk__in=[tie_a.id, tie_b.id]).update(created_at=base_time)
        for p in (tie_a, tie_b):
            PublicationAuthor.objects.create(
                publication=p,
                faculty=None,
                author_name="Alice Patel",
                author_position=1,
                approval_status=None,
                unclaimed_faculty_ids=[{"faculty_id": fac_id_str, "reason": "UNCLAIMED"}],
            )
        r_tie = self.client.get("/api/v1/publications/my-dismissed/?page=1")
        expected_first_two = sorted([str(tie_a.id), str(tie_b.id)], reverse=True)
        self.assertEqual(
            [str(row["publication_id"]) for row in r_tie.data["results"][:2]],
            expected_first_two,
        )
