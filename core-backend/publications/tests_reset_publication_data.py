"""Tests for the reset_publication_data management command."""

from __future__ import annotations

from io import StringIO
from unittest.mock import patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import IntegrityError
from django.test import TestCase

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.management.commands.reset_publication_data import CONFIRMATION_PHRASE
from publications.models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    EnrichmentRetryProvider,
    EnrichmentRetryState,
    MetadataSource,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)


class ResetPublicationDataCommandTests(TestCase):
    """Verify dry-run safety, confirmation gates, FK integrity, and rollback behavior."""

    def setUp(self):
        self.department = Department.objects.create(
            code="CE",
            name="Computer Engineering",
            is_active=True,
        )
        self.admin_user = User.objects.create_user(
            email="admin@ddu.ac.in",
            password="StrongAdminPassword123!",
            role=UserRole.SUPER_ADMIN,
            is_staff=True,
        )
        self.faculty_user = User.objects.create_user(
            email="faculty@ddu.ac.in",
            password="StrongFacultyPassword123!",
            role=UserRole.FACULTY,
        )
        self.faculty_profile = FacultyProfile.objects.create(
            user=self.faculty_user,
            department=self.department,
            full_name="Dr. Alice Patel",
            designation="Professor",
            scholar_id="SCHOLAR123",
            orcid="0000-0001-2345-6789",
            openalex_id="A123456789",
            is_active=True,
        )

        self.pub_a = Publication.objects.create(
            title="Publication Alpha",
            publication_year=2024,
            doi="10.1000/alpha",
            metadata_source=MetadataSource.GOOGLE_SCHOLAR,
            last_updated_by=self.faculty_user,
        )
        self.pub_b = Publication.objects.create(
            title="Publication Beta",
            publication_year=2025,
            doi="10.1000/beta",
            metadata_source=MetadataSource.OPENALEX,
            last_updated_by=self.admin_user,
        )
        # Ensure UUID order satisfies chk_pub_dup_pair_ordered
        first_pub, second_pub = sorted([self.pub_a, self.pub_b], key=lambda p: p.id)

        self.author_a = PublicationAuthor.objects.create(
            publication=self.pub_a,
            faculty=self.faculty_profile,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
            updated_by=self.faculty_user,
        )
        self.author_b_ext = PublicationAuthor.objects.create(
            publication=self.pub_b,
            faculty=None,
            author_name="External Coauthor",
            author_position=1,
            approval_status=None,
            is_removed=False,
            updated_by=self.admin_user,
        )
        self.decision = PublicationDuplicateDecision.objects.create(
            publication_a=first_pub,
            publication_b=second_pub,
            publication_a_uuid=first_pub.id,
            publication_b_uuid=second_pub.id,
            decision=DuplicateDecision.NEEDS_REVIEW,
            workflow_status=DuplicateWorkflowStatus.PENDING,
            reported_by=self.admin_user,
            department_ids=[str(self.department.id)],
            evidence_snapshot={"classification": "FUZZY_DUPLICATE_CANDIDATE"},
            decision_history=[],
        )
        self.retry_state = EnrichmentRetryState.objects.create(
            record_fingerprint="a" * 64,
            provider=EnrichmentRetryProvider.OPENALEX,
            retry_count=2,
            last_outcome="RATE_LIMITED",
            is_retryable=True,
        )

    def _counts(self) -> dict[str, int]:
        return {
            "departments": Department.objects.count(),
            "users": User.objects.count(),
            "faculty_profiles": FacultyProfile.objects.count(),
            "publications": Publication.objects.count(),
            "publication_authors": PublicationAuthor.objects.count(),
            "publication_duplicate_decisions": PublicationDuplicateDecision.objects.count(),
            "enrichment_retry_states": EnrichmentRetryState.objects.count(),
        }

    def test_dry_run_does_not_delete_records(self):
        before = self._counts()
        out = StringIO()

        call_command("reset_publication_data", stdout=out)

        self.assertEqual(self._counts(), before)
        output = out.getvalue()
        self.assertIn("DRY RUN ONLY", output)
        self.assertIn("publication_duplicate_decisions", output)
        self.assertIn("publication_authors", output)
        self.assertIn("publications", output)
        self.assertIn("enrichment_retry_states", output)
        self.assertIn("users", output)
        self.assertIn("faculty_profiles", output)
        self.assertIn("departments", output)

    def test_missing_confirm_flag_prevents_deletion(self):
        before = self._counts()
        out = StringIO()

        with patch("builtins.input", return_value=CONFIRMATION_PHRASE) as mock_input:
            call_command("reset_publication_data", stdout=out)

        mock_input.assert_not_called()
        self.assertEqual(self._counts(), before)
        self.assertIn("DRY RUN ONLY", out.getvalue())

    def test_incorrect_confirmation_phrase_prevents_deletion(self):
        before = self._counts()
        out = StringIO()

        with patch("builtins.input", return_value="delete publication data"):
            call_command("reset_publication_data", confirm=True, stdout=out)

        self.assertEqual(self._counts(), before)
        self.assertIn("Aborted", out.getvalue())

    def test_correct_confirmation_deletes_only_publication_data(self):
        admin_pw_hash = self.admin_user.password
        faculty_pw_hash = self.faculty_user.password
        out = StringIO()

        with patch("builtins.input", return_value=CONFIRMATION_PHRASE):
            call_command("reset_publication_data", confirm=True, stdout=out)

        self.assertEqual(
            self._counts(),
            {
                "departments": 1,
                "users": 2,
                "faculty_profiles": 1,
                "publications": 0,
                "publication_authors": 0,
                "publication_duplicate_decisions": 0,
                "enrichment_retry_states": 0,
            },
        )

        # Verify preserved records remain intact with identical attributes
        self.department.refresh_from_db()
        self.assertEqual(self.department.code, "CE")
        self.assertTrue(self.department.is_active)

        self.admin_user.refresh_from_db()
        self.assertEqual(self.admin_user.password, admin_pw_hash)
        self.assertEqual(self.admin_user.role, UserRole.SUPER_ADMIN)
        self.assertTrue(self.admin_user.is_active)

        self.faculty_user.refresh_from_db()
        self.assertEqual(self.faculty_user.password, faculty_pw_hash)
        self.assertEqual(self.faculty_user.role, UserRole.FACULTY)
        self.assertTrue(self.faculty_user.is_active)

        self.faculty_profile.refresh_from_db()
        self.assertEqual(self.faculty_profile.scholar_id, "SCHOLAR123")
        self.assertEqual(self.faculty_profile.orcid, "0000-0001-2345-6789")
        self.assertEqual(self.faculty_profile.openalex_id, "A123456789")
        self.assertEqual(self.faculty_profile.department_id, self.department.id)
        self.assertEqual(self.faculty_profile.user_id, self.faculty_user.id)

        output = out.getvalue()
        self.assertIn("Publication data reset completed successfully.", output)
        self.assertIn("0 remaining", output)
        self.assertIn("2 -> 2", output)
        self.assertIn("1 -> 1", output)

    def test_transaction_rollback_when_deletion_fails(self):
        before = self._counts()
        out = StringIO()

        def failing_delete(self_qs):
            if self_qs.model is Publication:
                raise IntegrityError("Simulated failure during Publication deletion")
            return original_delete(self_qs)

        original_delete = Publication.objects.all().__class__.delete

        with (
            patch("builtins.input", return_value=CONFIRMATION_PHRASE),
            patch(
                "publications.models.PublicationQuerySet.delete",
                new=failing_delete,
            ),
        ):
            with self.assertRaises(IntegrityError):
                call_command("reset_publication_data", confirm=True, stdout=out)

        # Earlier deletions (duplicate decisions, authors) must be rolled back
        self.assertEqual(self._counts(), before)

    def test_unexpected_preserved_count_change_rolls_back(self):
        before = self._counts()
        out = StringIO()

        with (
            patch("builtins.input", return_value=CONFIRMATION_PHRASE),
            patch(
                "publications.management.commands.reset_publication_data.Command._collect_counts",
                side_effect=[
                    # target_counts_before
                    {
                        PublicationDuplicateDecision: 1,
                        PublicationAuthor: 2,
                        Publication: 2,
                        EnrichmentRetryState: 1,
                    },
                    # preserved_counts_before
                    {User: 2, FacultyProfile: 1, Department: 1},
                    # preserved_snapshot inside atomic
                    {User: 2, FacultyProfile: 1, Department: 1},
                    # remaining_counts after delete
                    {
                        PublicationDuplicateDecision: 0,
                        PublicationAuthor: 0,
                        Publication: 0,
                        EnrichmentRetryState: 0,
                    },
                    # preserved_counts_after (simulated unexpected drop)
                    {User: 1, FacultyProfile: 1, Department: 1},
                ],
            ),
        ):
            with self.assertRaises(CommandError):
                call_command("reset_publication_data", confirm=True, stdout=out)

        self.assertEqual(self._counts(), before)

    def test_rerun_after_successful_reset_is_safe(self):
        out_first = StringIO()
        with patch("builtins.input", return_value=CONFIRMATION_PHRASE):
            call_command("reset_publication_data", confirm=True, stdout=out_first)

        out_second = StringIO()
        with patch("builtins.input", return_value=CONFIRMATION_PHRASE):
            call_command("reset_publication_data", confirm=True, stdout=out_second)

        self.assertEqual(
            self._counts(),
            {
                "departments": 1,
                "users": 2,
                "faculty_profiles": 1,
                "publications": 0,
                "publication_authors": 0,
                "publication_duplicate_decisions": 0,
                "enrichment_retry_states": 0,
            },
        )
        self.assertIn("0 deleted, 0 remaining", out_second.getvalue())
