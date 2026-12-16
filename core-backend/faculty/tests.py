"""Tests for Module 2 Faculty onboarding, administration, and lifecycle APIs."""

import json
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from django.core.management import call_command
from django.core.management.base import CommandError

from django.db import IntegrityError
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


class FacultyAdminAPITests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")
        self.dept_inactive = Department.objects.create(code="CH", name="Chemical", is_active=False)

        self.super_admin = User.objects.create_user(
            email="super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin_ce = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.faculty_user_existing = User.objects.create_user(
            email="existing.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_ce = FacultyProfile.objects.create(
            user=self.faculty_user_existing,
            department=self.dept_ce,
            full_name="Dr. Existing CE",
            designation="Professor",
        )
        self.faculty_user_it = User.objects.create_user(
            email="it.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_it = FacultyProfile.objects.create(
            user=self.faculty_user_it,
            department=self.dept_it,
            full_name="Dr. Existing IT",
            designation="Associate Professor",
        )
        self.client = APIClient()

    def test_faculty_user_cannot_access_admin_faculty_endpoints(self):
        self.client.force_authenticate(user=self.faculty_user_existing)
        self.assertEqual(self.client.get("/api/v1/admin/faculty/").status_code, 403)
        self.assertEqual(
            self.client.post(
                "/api/v1/admin/faculty/",
                {"email": "new@ddu.ac.in", "full_name": "New", "designation": "Prof"},
                format="json",
            ).status_code,
            403,
        )

    def test_dept_admin_onboarding_derives_department_and_hides_password(self):
        self.client.force_authenticate(user=self.dept_admin_ce)

        # Supplying IT department_id must be ignored; derived from request.user.department_id (CE)
        res = self.client.post(
            "/api/v1/admin/faculty/",
            {
                "email": "New.Prof@ddu.ac.in",
                "password": "TempPassword123!",
                "department_id": str(self.dept_it.id),
                "full_name": "Prof. New CE",
                "designation": "Assistant Professor",
                "qualifications": "Ph.D.",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 201)
        self.assertNotIn("password", res.data)
        self.assertEqual(res.data["email"], "new.prof@ddu.ac.in")
        self.assertEqual(res.data["department_id"], str(self.dept_ce.id))

        created_user = User.objects.get(email="new.prof@ddu.ac.in")
        self.assertEqual(created_user.role, UserRole.FACULTY)
        self.assertIsNone(created_user.department_id)

        # Duplicate email rejected
        dup_res = self.client.post(
            "/api/v1/admin/faculty/",
            {
                "email": "NEW.PROF@ddu.ac.in",
                "full_name": "Dup Prof",
                "designation": "Professor",
            },
            format="json",
        )
        self.assertEqual(dup_res.status_code, 400)

    def test_onboarding_atomic_rollback_and_inactive_department_rejection(self):
        self.client.force_authenticate(user=self.super_admin)

        # Inactive department rejected
        inactive_res = self.client.post(
            "/api/v1/admin/faculty/",
            {
                "email": "inactive.dept@ddu.ac.in",
                "department_id": str(self.dept_inactive.id),
                "full_name": "Dr. Ch",
                "designation": "Professor",
            },
            format="json",
        )
        self.assertEqual(inactive_res.status_code, 400)

        # Simulate FacultyProfile failure -> User creation must roll back
        with patch("faculty.serializers.FacultyProfile.objects.create", side_effect=RuntimeError("DB failure")):
            with self.assertRaises(RuntimeError):
                self.client.post(
                    "/api/v1/admin/faculty/",
                    {
                        "email": "rollback.test@ddu.ac.in",
                        "password": "TempPassword123!",
                        "department_id": str(self.dept_ce.id),
                        "full_name": "Dr. Rollback",
                        "designation": "Professor",
                    },
                    format="json",
                )
        self.assertFalse(User.objects.filter(email="rollback.test@ddu.ac.in").exists())

    def test_super_admin_can_reassign_faculty_department_and_dept_admin_cannot(self):
        self.client.force_authenticate(user=self.super_admin)

        # Create faculty in dept_ce
        create_res = self.client.post(
            "/api/v1/admin/faculty/",
            {
                "email": "move.target@ddu.ac.in",
                "password": "TempPassword123!",
                "department_id": str(self.dept_ce.id),
                "full_name": "Dr. Move Target",
                "designation": "Assistant Professor",
            },
            format="json",
        )
        self.assertEqual(create_res.status_code, 201)
        fac_id = create_res.data["id"]

        # SUPER_ADMIN PATCH using `department` field moves faculty to dept_it
        patch_res = self.client.patch(
            f"/api/v1/admin/faculty/{fac_id}/",
            {"department": str(self.dept_it.id)},
            format="json",
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertEqual(patch_res.data["department_id"], str(self.dept_it.id))
        self.assertEqual(patch_res.data["department_code"], "IT")
        self.assertEqual(FacultyProfile.objects.get(pk=fac_id).department_id, self.dept_it.id)

        # DEPT_ADMIN cannot move own faculty outside their department -> 403
        self.client.force_authenticate(user=self.dept_admin_ce)
        forbidden_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_ce.id}/",
            {"department": str(self.dept_it.id)},
            format="json",
        )
        self.assertEqual(forbidden_res.status_code, 403)
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.department_id, self.dept_ce.id)

    def test_admin_can_update_faculty_full_name_with_validation(self):
        # DEPT_ADMIN can update own department faculty full_name (trimmed/collapsed)
        self.client.force_authenticate(user=self.dept_admin_ce)
        ok_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_ce.id}/",
            {"full_name": "  Dr.   Updated   Name  "},
            format="json",
        )
        self.assertEqual(ok_res.status_code, 200)
        self.assertEqual(ok_res.data["full_name"], "Dr. Updated Name")
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.full_name, "Dr. Updated Name")

        # Blank full_name rejected with 400
        for blank in ("", "   "):
            bad_res = self.client.patch(
                f"/api/v1/admin/faculty/{self.profile_ce.id}/",
                {"full_name": blank},
                format="json",
            )
            self.assertEqual(bad_res.status_code, 400)

        # DEPT_ADMIN cannot update full_name of faculty in another department -> 404
        cross_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_it.id}/",
            {"full_name": "Unauthorized Edit"},
            format="json",
        )
        self.assertEqual(cross_res.status_code, 404)

        # SUPER_ADMIN can update full_name; protected fields like is_active are not modified via PATCH
        self.client.force_authenticate(user=self.super_admin)
        sa_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_it.id}/",
            {"full_name": "Dr. Super Updated", "is_active": False},
            format="json",
        )
        self.assertEqual(sa_res.status_code, 200)
        self.profile_it.refresh_from_db()
        self.assertEqual(self.profile_it.full_name, "Dr. Super Updated")
        self.assertTrue(self.profile_it.is_active)

    def test_dept_admin_scoping_updates_and_cross_department_404(self):
        self.client.force_authenticate(user=self.dept_admin_ce)

        list_res = self.client.get("/api/v1/admin/faculty/")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(list_res.data["count"], 1)
        self.assertEqual(list_res.data["results"][0]["id"], str(self.profile_ce.id))

        # Queryset scoping excludes other departments across retrieve, patch, and deactivate -> 404
        self.assertEqual(self.client.get(f"/api/v1/admin/faculty/{self.profile_it.id}/").status_code, 404)
        self.assertEqual(
            self.client.patch(
                f"/api/v1/admin/faculty/{self.profile_it.id}/",
                {"designation": "Dean"},
                format="json",
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{self.profile_it.id}/deactivate/").status_code,
            404,
        )

        # Own department update succeeds
        upd_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_ce.id}/",
            {"designation": "Senior Professor", "scholar_id": "abc123XYZ"},
            format="json",
        )
        self.assertEqual(upd_res.status_code, 200)
        self.assertEqual(upd_res.data["designation"], "Senior Professor")
        self.assertEqual(upd_res.data["scholar_id"], "abc123XYZ")

        # SUPER_ADMIN retains global access
        self.client.force_authenticate(user=self.super_admin)
        self.assertEqual(self.client.get("/api/v1/admin/faculty/").data["count"], 2)
        self.assertEqual(self.client.get(f"/api/v1/admin/faculty/{self.profile_it.id}/").status_code, 200)

    def test_onboarding_email_integrity_collision_and_nullable_field_normalization(self):
        self.client.force_authenticate(user=self.super_admin)

        # Known email collision at DB level -> 400
        with patch(
            "faculty.serializers.User.objects.create_user",
            side_effect=IntegrityError('duplicate key value violates unique constraint "uq_user_email_lower"'),
        ):
            res = self.client.post(
                "/api/v1/admin/faculty/",
                {
                    "email": "race@ddu.ac.in",
                    "password": "TempPassword123!",
                    "department_id": str(self.dept_ce.id),
                    "full_name": "Dr. Race",
                    "designation": "Professor",
                },
                format="json",
            )
            self.assertEqual(res.status_code, 400)
            self.assertIn("email", res.data)

        # Unrelated IntegrityError mentioning "email" column is NOT misclassified as duplicate email
        with patch(
            "faculty.serializers.User.objects.create_user",
            side_effect=IntegrityError('null value in column "email" violates not-null constraint'),
        ):
            with self.assertRaises(IntegrityError):
                self.client.post(
                    "/api/v1/admin/faculty/",
                    {
                        "email": "other@ddu.ac.in",
                        "password": "TempPassword123!",
                        "department_id": str(self.dept_ce.id),
                        "full_name": "Dr. Other",
                        "designation": "Professor",
                    },
                    format="json",
                )

        # Issue 3: Normalization of all 7 nullable FacultyProfile text fields
        nullable_fields = (
            "institutional_email",
            "scholar_id",
            "orcid",
            "qualifications",
            "research_interests",
            "official_profile_url",
            "scholar_profile_url",
        )
        for empty_val in (None, "", "   "):
            for fname in nullable_fields:
                setattr(self.profile_ce, fname, empty_val)
            self.profile_ce.save()
            self.profile_ce.refresh_from_db()
            for fname in nullable_fields:
                self.assertIsNone(getattr(self.profile_ce, fname))

        self.profile_ce.institutional_email = "  Prof.CE@DDU.AC.IN  "
        self.profile_ce.scholar_id = "  sch123  "
        self.profile_ce.orcid = "  0000-0001-2345-6789  "
        self.profile_ce.qualifications = "  Ph.D.  "
        self.profile_ce.research_interests = "  Systems  "
        self.profile_ce.official_profile_url = "  https://ddu.ac.in/ce/prof  "
        self.profile_ce.scholar_profile_url = "  https://scholar.google.com/citations?user=sch123  "
        self.profile_ce.save()
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.institutional_email, "prof.ce@ddu.ac.in")
        self.assertEqual(self.profile_ce.scholar_id, "sch123")
        self.assertEqual(self.profile_ce.orcid, "0000-0001-2345-6789")
        self.assertEqual(self.profile_ce.qualifications, "Ph.D.")
        self.assertEqual(self.profile_ce.research_interests, "Systems")
        self.assertEqual(self.profile_ce.official_profile_url, "https://ddu.ac.in/ce/prof")
        self.assertEqual(self.profile_ce.scholar_profile_url, "https://scholar.google.com/citations?user=sch123")

    def test_synchronized_deactivation_blocks_login_and_preserves_publications(self):
        pub = Publication.objects.create(title="Preserved Research Paper", publication_year=2024)
        pa = PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.profile_ce,
            author_name="Dr. Existing CE",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )

        self.client.force_authenticate(user=self.dept_admin_ce)
        deact_res = self.client.post(f"/api/v1/admin/faculty/{self.profile_ce.id}/deactivate/")
        self.assertEqual(deact_res.status_code, 200)
        self.assertFalse(deact_res.data["is_active"])
        self.assertFalse(deact_res.data["user_is_active"])

        # Deactivated user cannot authenticate
        anon_client = APIClient()
        login_res = anon_client.post(
            "/api/v1/auth/login/",
            {"email": "existing.fac@ddu.ac.in", "password": "Password123!"},
            format="json",
        )
        self.assertEqual(login_res.status_code, 401)

        # Historical publication & author association preserved
        self.assertTrue(Publication.objects.filter(pk=pub.pk).exists())
        self.assertTrue(PublicationAuthor.objects.filter(pk=pa.pk).exists())

        # Reactivate restores both User and FacultyProfile
        react_res = self.client.post(f"/api/v1/admin/faculty/{self.profile_ce.id}/reactivate/")
        self.assertEqual(react_res.status_code, 200)
        self.assertTrue(react_res.data["is_active"])
        self.assertTrue(react_res.data["user_is_active"])

        login_after = anon_client.post(
            "/api/v1/auth/login/",
            {"email": "existing.fac@ddu.ac.in", "password": "Password123!"},
            format="json",
        )
        self.assertEqual(login_after.status_code, 200)


class FacultySelfServiceAndPublicDirectoryTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")
        self.dept_inactive = Department.objects.create(code="MECH", name="Mechanical", is_active=False)

        self.super_admin = User.objects.create_user(
            email="super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )

        # Active CE faculty
        self.fac_user_ce = User.objects.create_user(
            email="ce.prof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_ce = FacultyProfile.objects.create(
            user=self.fac_user_ce,
            department=self.dept_ce,
            full_name="Dr. CE Prof",
            designation="Professor",
            qualifications="M.Tech",
            research_interests="Distributed Systems",
            institutional_email="ce.prof@ddu.ac.in",
            scholar_id="scholarCE1",
        )

        # Active IT faculty
        self.fac_user_it = User.objects.create_user(
            email="it.prof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_it = FacultyProfile.objects.create(
            user=self.fac_user_it,
            department=self.dept_it,
            full_name="Dr. IT Prof",
            designation="Assistant Professor",
        )

        # Inactive profile (active user)
        self.fac_user_inactive_prof = User.objects.create_user(
            email="inactive.prof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_inactive = FacultyProfile.objects.create(
            user=self.fac_user_inactive_prof,
            department=self.dept_ce,
            full_name="Dr. Inactive Profile",
            designation="Professor",
            is_active=False,
        )

        # Inactive user (active profile)
        self.fac_user_disabled = User.objects.create_user(
            email="disabled.user@ddu.ac.in", password="Password123!", role=UserRole.FACULTY, is_active=False
        )
        self.profile_disabled_user = FacultyProfile.objects.create(
            user=self.fac_user_disabled,
            department=self.dept_ce,
            full_name="Dr. Disabled User",
            designation="Professor",
            is_active=True,
        )

        # Active faculty in inactive department
        self.fac_user_inactive_dept = User.objects.create_user(
            email="mech.prof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_inactive_dept = FacultyProfile.objects.create(
            user=self.fac_user_inactive_dept,
            department=self.dept_inactive,
            full_name="Dr. Inactive Dept",
            designation="Professor",
            is_active=True,
        )

        # Faculty user with no FacultyProfile
        self.fac_user_no_profile = User.objects.create_user(
            email="noprofile@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )

        self.client = APIClient()

    def test_self_service_authorization_matrix(self):
        # Unauthenticated -> 401
        self.assertEqual(self.client.get("/api/v1/faculty/me/").status_code, 401)
        self.assertEqual(
            self.client.patch("/api/v1/faculty/me/", {"qualifications": "Ph.D."}, format="json").status_code,
            401,
        )

        # DEPT_ADMIN & SUPER_ADMIN -> 403
        for admin_user in (self.dept_admin, self.super_admin):
            self.client.force_authenticate(user=admin_user)
            self.assertEqual(self.client.get("/api/v1/faculty/me/").status_code, 403)
            self.assertEqual(
                self.client.patch("/api/v1/faculty/me/", {"qualifications": "Ph.D."}, format="json").status_code,
                403,
            )

        # FACULTY without profile -> 404
        self.client.force_authenticate(user=self.fac_user_no_profile)
        self.assertEqual(self.client.get("/api/v1/faculty/me/").status_code, 404)

        # FACULTY with profile -> 200
        self.client.force_authenticate(user=self.fac_user_ce)
        get_res = self.client.get("/api/v1/faculty/me/")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.data["full_name"], "Dr. CE Prof")

    def test_self_service_permitted_updates_and_atomic_protected_field_rejection(self):
        self.client.force_authenticate(user=self.fac_user_ce)

        # Valid update of permitted fields
        ok_res = self.client.patch(
            "/api/v1/faculty/me/",
            {"qualifications": "Ph.D. (Computer Engineering)", "research_interests": "AI, Compilers"},
            format="json",
        )
        self.assertEqual(ok_res.status_code, 200)
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.qualifications, "Ph.D. (Computer Engineering)")
        self.assertEqual(self.profile_ce.research_interests, "AI, Compilers")

        # Protected fields alone -> 400
        for payload in (
            {"designation": "Dean"},
            {"department": str(self.dept_it.id)},
            {"institutional_email": "spoof@ddu.ac.in"},
            {"official_profile_url": "https://spoof.example/prof"},
            {"is_active": False},
            {"full_name": "Changed Name"},
            {"role": "SUPER_ADMIN"},
        ):
            res = self.client.patch("/api/v1/faculty/me/", payload, format="json")
            self.assertEqual(res.status_code, 400)

        # Mixed permitted + protected -> reject entire request (400), no partial DB update
        mixed_res = self.client.patch(
            "/api/v1/faculty/me/",
            {
                "qualifications": "Should Not Save",
                "designation": "Dean",
                "scholar_id": "newScholarId1",
            },
            format="json",
        )
        self.assertEqual(mixed_res.status_code, 400)
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.qualifications, "Ph.D. (Computer Engineering)")
        self.assertEqual(self.profile_ce.designation, "Professor")
        self.assertEqual(self.profile_ce.scholar_id, "scholarCE1")

    def test_public_directory_list_detail_filtering_and_privacy(self):
        # Unauthenticated list returns only active profile + active user + active dept
        list_res = self.client.get("/api/v1/faculty/")
        self.assertEqual(list_res.status_code, 200)
        returned_ids = {item["id"] for item in list_res.data["results"]}
        self.assertEqual(returned_ids, {str(self.profile_ce.id), str(self.profile_it.id)})

        # Verify public field shape and absence of private/internal fields
        ce_item = next(item for item in list_res.data["results"] if item["id"] == str(self.profile_ce.id))
        for forbidden_key in ("institutional_email", "user", "user_id", "email", "password", "is_active"):
            self.assertNotIn(forbidden_key, ce_item)
        self.assertEqual(set(ce_item["department"].keys()), {"id", "code", "name"})

        # Department filtering by code and UUID
        ce_filter = self.client.get("/api/v1/faculty/?department=ce")
        self.assertEqual(ce_filter.status_code, 200)
        self.assertEqual([item["id"] for item in ce_filter.data["results"]], [str(self.profile_ce.id)])

        it_filter = self.client.get(f"/api/v1/faculty/?department={self.dept_it.id}")
        self.assertEqual(it_filter.status_code, 200)
        self.assertEqual([item["id"] for item in it_filter.data["results"]], [str(self.profile_it.id)])

        # Filtering by inactive department returns empty list
        mech_filter = self.client.get("/api/v1/faculty/?department=MECH")
        self.assertEqual(mech_filter.status_code, 200)
        self.assertEqual(mech_filter.data["results"], [])

        # Active detail -> 200
        detail_res = self.client.get(f"/api/v1/faculty/{self.profile_ce.id}/")
        self.assertEqual(detail_res.status_code, 200)
        self.assertEqual(detail_res.data["full_name"], "Dr. CE Prof")

        # Inactive profile, inactive user, and inactive department -> 404
        self.assertEqual(self.client.get(f"/api/v1/faculty/{self.profile_inactive.id}/").status_code, 404)
        self.assertEqual(self.client.get(f"/api/v1/faculty/{self.profile_disabled_user.id}/").status_code, 404)
        self.assertEqual(self.client.get(f"/api/v1/faculty/{self.profile_inactive_dept.id}/").status_code, 404)

    def test_public_directory_q_search_and_active_exclusions(self):
        self.profile_ce.research_interests = "Distributed Systems, Machine Learning"
        self.profile_ce.save(update_fields=["research_interests"])
        self.profile_it.research_interests = "Cybersecurity, Networks"
        self.profile_it.save(update_fields=["research_interests"])
        # Inactive profile has matching keyword but must remain excluded
        self.profile_inactive.research_interests = "Machine Learning"
        self.profile_inactive.save(update_fields=["research_interests"])

        # Search by research_interests
        res_ml = self.client.get("/api/v1/faculty/?q=Machine Learning")
        self.assertEqual(res_ml.status_code, 200)
        self.assertEqual([item["id"] for item in res_ml.data["results"]], [str(self.profile_ce.id)])

        # Search by designation
        res_desig = self.client.get("/api/v1/faculty/?q=Assistant")
        self.assertEqual(res_desig.status_code, 200)
        self.assertEqual([item["id"] for item in res_desig.data["results"]], [str(self.profile_it.id)])

        # Search by full_name combined with department filter
        res_combo = self.client.get("/api/v1/faculty/?department=CE&q=CE Prof")
        self.assertEqual(res_combo.status_code, 200)
        self.assertEqual([item["id"] for item in res_combo.data["results"]], [str(self.profile_ce.id)])

        res_mismatch = self.client.get("/api/v1/faculty/?department=IT&q=CE Prof")
        self.assertEqual(res_mismatch.status_code, 200)
        self.assertEqual(res_mismatch.data["results"], [])


class ImportFacultyCommandTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

    def _run_import(self, records, *, dry_run=False, default_password=None):
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_file = Path(tmpdir) / "faculty_seed.json"
            seed_file.write_text(json.dumps(records), encoding="utf-8")
            stdout = StringIO()
            kwargs = {"stdout": stdout, "dry_run": dry_run}
            if default_password is not None:
                kwargs["default_password"] = default_password
            call_command("import_faculty", str(seed_file), **kwargs)
            return json.loads(stdout.getvalue()), stdout.getvalue()

    def test_dry_run_and_successful_seed_creation(self):
        records = [
            {
                "full_name": "Dr. Seed One",
                "designation": "Professor",
                "department": "Computer Engineering",
                "institutional_email": "Seed.One@DDU.AC.IN",
                "official_profile_url": "https://www.ddu.ac.in/ce/seed1",
                "scholar_id": "AbCdEf123456",
                "orcid": "0000-0002-1825-0097",
                "openalex_id": "https://openalex.org/a5023888391",
            }
        ]
        # Dry-run -> zero DB writes
        dry_summary, raw_out = self._run_import(records, dry_run=True)
        self.assertEqual(dry_summary["created"], 1)
        self.assertFalse(User.objects.exists())
        self.assertFalse(FacultyProfile.objects.exists())
        self.assertNotIn("1234567890", raw_out)

        # Actual import
        summary, raw_out = self._run_import(records)
        self.assertEqual(summary["created"], 1)
        self.assertNotIn("1234567890", raw_out)

        user = User.objects.get(email="seed.one@ddu.ac.in")
        self.assertEqual(user.role, UserRole.FACULTY)
        self.assertIsNone(user.department_id)
        self.assertTrue(user.check_password("1234567890"))
        self.assertNotEqual(user.password, "1234567890")

        profile = FacultyProfile.objects.get(user=user)
        self.assertEqual(profile.department_id, self.dept_ce.id)
        self.assertEqual(profile.openalex_id, "A5023888391")
        self.assertEqual(profile.orcid, "0000-0002-1825-0097")

    def test_idempotency_preserves_password_role_dept_and_fills_missing_metadata(self):
        existing_user = User.objects.create_user(
            email="existing@ddu.ac.in",
            password="CustomPassword!99",
            role=UserRole.FACULTY,
        )
        existing_profile = FacultyProfile.objects.create(
            user=existing_user,
            department=self.dept_ce,
            full_name="Dr. Existing",
            designation="Professor",
            institutional_email="existing@ddu.ac.in",
            orcid=None,
        )

        # Re-import with missing optional openalex_id/orcid + different password
        summary, _ = self._run_import(
            [
                {
                    "full_name": "Dr. Attempted Rename",
                    "designation": "Dean",
                    "department": "CE",
                    "institutional_email": "existing@ddu.ac.in",
                    "orcid": "0000-0002-1825-0097",
                    "openalex_id": "A5023888391",
                }
            ]
        )
        self.assertEqual(summary["updated_missing_metadata"], 1)
        self.assertEqual(User.objects.filter(email="existing@ddu.ac.in").count(), 1)
        existing_user.refresh_from_db()
        existing_profile.refresh_from_db()
        self.assertTrue(existing_user.check_password("CustomPassword!99"))
        self.assertEqual(existing_user.role, UserRole.FACULTY)
        self.assertEqual(existing_profile.department_id, self.dept_ce.id)
        self.assertEqual(existing_profile.full_name, "Dr. Existing")
        self.assertEqual(existing_profile.orcid, "0000-0002-1825-0097")
        self.assertEqual(existing_profile.openalex_id, "A5023888391")

        # Second re-import with same data -> existing_preserved
        summary2, _ = self._run_import(
            [
                {
                    "full_name": "Dr. Existing",
                    "designation": "Professor",
                    "department": "CE",
                    "institutional_email": "existing@ddu.ac.in",
                    "orcid": "0000-0002-1825-0097",
                    "openalex_id": "A5023888391",
                }
            ]
        )
        self.assertEqual(summary2["existing_preserved"], 1)

        # Department conflict is skipped without changing department
        summary_conflict, _ = self._run_import(
            [
                {
                    "full_name": "Dr. Existing",
                    "designation": "Professor",
                    "department": "IT",
                    "institutional_email": "existing@ddu.ac.in",
                }
            ]
        )
        self.assertEqual(summary_conflict["skipped"], 1)
        existing_profile.refresh_from_db()
        self.assertEqual(existing_profile.department_id, self.dept_ce.id)

    def test_invalid_records_rollback_and_batch_isolation(self):
        records = [
            {
                "full_name": "Dr. Valid Batch",
                "designation": "Assistant Professor",
                "department": "CE",
                "institutional_email": "valid.batch@ddu.ac.in",
            },
            {
                "full_name": "Dr. Bad Email",
                "designation": "Professor",
                "department": "CE",
                "institutional_email": "not-an-email",
            },
            {
                "full_name": "Dr. Missing Dept",
                "designation": "Professor",
                "department": "NONEXISTENT",
                "institutional_email": "missing.dept@ddu.ac.in",
            },
            {
                "full_name": "",
                "designation": "Professor",
                "department": "CE",
                "institutional_email": "missing.name@ddu.ac.in",
            },
        ]
        summary, _ = self._run_import(records)
        self.assertEqual(summary["created"], 1)
        self.assertEqual(summary["invalid"], 3)
        self.assertTrue(User.objects.filter(email="valid.batch@ddu.ac.in").exists())

        # Simulated FacultyProfile creation failure rolls back User creation
        with patch(
            "faculty.management.commands.import_faculty.FacultyProfile.objects.create",
            side_effect=RuntimeError("Profile DB failure"),
        ):
            fail_summary, _ = self._run_import(
                [
                    {
                        "full_name": "Dr. Rollback Seed",
                        "designation": "Professor",
                        "department": "CE",
                        "institutional_email": "rollback.seed@ddu.ac.in",
                    }
                ]
            )
            self.assertEqual(fail_summary["failed"], 1)
            self.assertFalse(User.objects.filter(email="rollback.seed@ddu.ac.in").exists())

    def test_inactive_department_rejected_and_default_password_validated(self):
        Department.objects.create(code="MECH", name="Mechanical Engineering", is_active=False)

        # Empty or short --default-password raises CommandError before any writes
        for bad_pw in ("", "   ", "short"):
            with self.assertRaises(CommandError):
                self._run_import(
                    [
                        {
                            "full_name": "Dr. Valid User",
                            "designation": "Professor",
                            "department": "CE",
                            "institutional_email": "valid.pw@ddu.ac.in",
                        }
                    ],
                    default_password=bad_pw,
                )
        self.assertFalse(User.objects.filter(email="valid.pw@ddu.ac.in").exists())

        # Inactive department is rejected as invalid
        summary, _ = self._run_import(
            [
                {
                    "full_name": "Dr. Inactive Dept",
                    "designation": "Professor",
                    "department": "MECH",
                    "institutional_email": "inactive.dept@ddu.ac.in",
                }
            ]
        )
        self.assertEqual(summary["invalid"], 1)
        self.assertEqual(summary["created"], 0)
        self.assertFalse(User.objects.filter(email="inactive.dept@ddu.ac.in").exists())

    def test_duplicate_normalized_email_within_seed_file_excludes_conflicting_records(self):
        records = [
            {
                "full_name": "Dr. Dup One",
                "designation": "Professor",
                "department": "CE",
                "institutional_email": "Dup.User@DDU.AC.IN",
            },
            {
                "full_name": "Dr. Dup Two",
                "designation": "Associate Professor",
                "department": "IT",
                "institutional_email": "dup.user@ddu.ac.in",
            },
            {
                "full_name": "Dr. Unique User",
                "designation": "Assistant Professor",
                "department": "CE",
                "institutional_email": "unique.user@ddu.ac.in",
            },
        ]
        summary, _ = self._run_import(records)
        self.assertEqual(summary["created"], 1)
        self.assertEqual(summary["skipped"], 2)
        self.assertFalse(User.objects.filter(email="dup.user@ddu.ac.in").exists())
        self.assertTrue(User.objects.filter(email="unique.user@ddu.ac.in").exists())


class ResearcherIdentityAndVerificationTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.user = User.objects.create_user(
            email="id.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile = FacultyProfile.objects.create(
            user=self.user,
            department=self.dept_ce,
            full_name="Dr. Alice Sharma",
            designation="Professor",
        )
        self.admin = User.objects.create_user(
            email="id.admin@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.client = APIClient()

    def test_identifier_normalization_and_validation(self):
        from rest_framework.exceptions import ValidationError as DrfValidationError

        from faculty.identifiers import (
            normalize_openalex_id,
            normalize_orcid,
            normalize_scholar_id,
        )

        self.assertEqual(
            normalize_orcid("https://orcid.org/0000-0002-1825-0097"),
            "0000-0002-1825-0097",
        )
        with self.assertRaises(DrfValidationError):
            normalize_orcid("0000-0002-1825-0098")  # invalid checksum

        self.assertEqual(
            normalize_openalex_id("https://openalex.org/a5023888391"),
            "A5023888391",
        )
        with self.assertRaises(DrfValidationError):
            normalize_openalex_id("not-openalex")

        self.assertEqual(
            normalize_scholar_id("https://scholar.google.com/citations?user=AbCdEf123456&hl=en"),
            "AbCdEf123456",
        )
        self.assertEqual(
            normalize_scholar_id("https://scholar.google.co.in/citations?user=AbCdEf123456"),
            "AbCdEf123456",
        )
        self.assertEqual(
            normalize_scholar_id("https://SCHOLAR.GOOGLE.COM.AU/citations?user=AbCdEf123456"),
            "AbCdEf123456",
        )
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://scholar.google.com/citations?hl=en")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://example.com/profile?user=AbCdEf123456")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://scholar.google.com.evil.example/citations?user=AbCdEf123456")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://not-scholar.google.com/citations?user=AbCdEf123456")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://scholar.google.com.example.org/citations?user=AbCdEf123456")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("https://scholar.google.com/scholar?user=AbCdEf123456")
        with self.assertRaises(DrfValidationError):
            normalize_scholar_id("bad")

    def test_faculty_profile_clean_normalizes_full_name_and_designation_whitespace(self):
        user = User.objects.create_user(
            email="ws.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        profile = FacultyProfile.objects.create(
            user=user,
            department=self.dept_ce,
            full_name="  Dr.   Alice   Sharma  ",
            designation="  Associate\t\n Professor ",
        )
        profile.refresh_from_db()
        self.assertEqual(profile.full_name, "Dr. Alice Sharma")
        self.assertEqual(profile.designation, "Associate Professor")

    def test_faculty_and_admin_identifier_update_permissions(self):
        self.client.force_authenticate(user=self.user)
        res = self.client.patch(
            "/api/v1/faculty/me/",
            {
                "orcid": "https://orcid.org/0000-0002-1825-0097",
                "openalex_id": "a5023888391",
                "scholar_id": "https://scholar.google.com/citations?user=AbCdEf123456",
            },
            format="json",
        )
        self.assertEqual(res.status_code, 200)
        self.profile.refresh_from_db()
        self.assertEqual(self.profile.orcid, "0000-0002-1825-0097")
        self.assertEqual(self.profile.openalex_id, "A5023888391")
        self.assertEqual(self.profile.scholar_id, "AbCdEf123456")

        # Invalid ORCID checksum rejected
        self.assertEqual(
            self.client.patch(
                "/api/v1/faculty/me/",
                {"orcid": "0000-0002-1825-0098"},
                format="json",
            ).status_code,
            400,
        )

        # Protected fields still rejected
        self.assertEqual(
            self.client.patch(
                "/api/v1/faculty/me/",
                {"full_name": "Hacked", "openalex_id": "A123"},
                format="json",
            ).status_code,
            400,
        )

        # Admin can update openalex_id
        self.client.force_authenticate(user=self.admin)
        admin_res = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile.id}/",
            {"openalex_id": "https://openalex.org/A9999999"},
            format="json",
        )
        self.assertEqual(admin_res.status_code, 200)
        self.profile.refresh_from_db()
        self.assertEqual(self.profile.openalex_id, "A9999999")

    def test_external_identifier_verification_mocked_and_non_mutating(self):
        self.client.force_authenticate(user=self.user)

        def _mock_cm(fake_get):
            fake_client = MagicMock()
            fake_client.get.side_effect = fake_get
            cm = MagicMock()
            cm.__enter__.return_value = fake_client
            cm.__exit__.return_value = False
            return patch("faculty.identifiers.httpx.Client", return_value=cm)

        # 1. OpenAlex VERIFIED_MATCH
        def oa_verified(url, params=None):
            r = MagicMock(status_code=200)
            r.json.return_value = {
                "id": "https://openalex.org/A5023888391",
                "display_name": "Alice Sharma",
                "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
            }
            return r

        with _mock_cm(oa_verified):
            res_v = self.client.post(
                "/api/v1/faculty/me/identifiers/verify/",
                {"provider": "OPENALEX", "identifier": "a5023888391"},
                format="json",
            )
        self.assertEqual(res_v.status_code, 200)
        self.assertEqual(res_v.data["status"], "VERIFIED_MATCH")
        # Never auto-overwrites profile
        self.profile.refresh_from_db()
        self.assertIsNone(self.profile.openalex_id)

        # 2. ORCID UNCERTAIN_MATCH (different name/affiliation)
        def orcid_uncertain(url, params=None):
            r = MagicMock(status_code=200)
            r.json.return_value = {
                "person": {"name": {"credit-name": {"value": "Completely Different Person"}}},
                "activities-summary": {},
            }
            return r

        with _mock_cm(orcid_uncertain):
            res_u = self.client.post(
                "/api/v1/faculty/me/identifiers/verify/",
                {"provider": "ORCID", "identifier": "0000-0002-1825-0097"},
                format="json",
            )
        self.assertEqual(res_u.status_code, 200)
        self.assertEqual(res_u.data["status"], "UNCERTAIN_MATCH")

        # 3. NOT_FOUND (404) & Timeout / HTTP 500 handled gracefully
        def oa_404(url, params=None):
            return MagicMock(status_code=404)

        with _mock_cm(oa_404):
            res_404 = self.client.post(
                "/api/v1/faculty/me/identifiers/verify/",
                {"provider": "OPENALEX", "identifier": "A111111"},
                format="json",
            )
        self.assertEqual(res_404.status_code, 200)
        self.assertEqual(res_404.data["status"], "NOT_FOUND")

        def oa_timeout(url, params=None):
            raise httpx.TimeoutException("timed out")

        with _mock_cm(oa_timeout):
            res_to = self.client.post(
                "/api/v1/faculty/me/identifiers/verify/",
                {"provider": "OPENALEX", "identifier": "A111111"},
                format="json",
            )
        self.assertEqual(res_to.status_code, 200)
        self.assertEqual(res_to.data["status"], "LOOKUP_FAILED")
        self.assertIsNotNone(res_to.data["warning"])

        # Admin cannot access faculty-only self-service verify endpoint
        self.client.force_authenticate(user=self.admin)
        self.assertEqual(
            self.client.post(
                "/api/v1/faculty/me/identifiers/verify/",
                {"provider": "OPENALEX", "identifier": "A111111"},
                format="json",
            ).status_code,
            403,
        )

    def test_external_lookup_failed_distinguished_from_not_found(self):
        self.client.force_authenticate(user=self.user)

        def _mock_cm(fake_get):
            fake_client = MagicMock()
            fake_client.get.side_effect = fake_get
            cm = MagicMock()
            cm.__enter__.return_value = fake_client
            cm.__exit__.return_value = False
            return patch("faculty.identifiers.httpx.Client", return_value=cm)

        # HTTP 429, 500, malformed JSON, and unexpected structure -> LOOKUP_FAILED
        scenarios = [
            ("OPENALEX", "A111111", lambda url, params=None: MagicMock(status_code=429)),
            ("OPENALEX", "A111111", lambda url, params=None: MagicMock(status_code=503)),
            (
                "OPENALEX",
                "A111111",
                lambda url, params=None: MagicMock(
                    status_code=200, json=MagicMock(side_effect=ValueError("bad json"))
                ),
            ),
            (
                "OPENALEX",
                "A111111",
                lambda url, params=None: MagicMock(status_code=200, json=MagicMock(return_value={})),
            ),
            ("ORCID", "0000-0002-1825-0097", lambda url, params=None: MagicMock(status_code=429)),
            (
                "ORCID",
                "0000-0002-1825-0097",
                lambda url, params=None: MagicMock(
                    status_code=200, json=MagicMock(side_effect=ValueError("bad json"))
                ),
            ),
        ]
        for provider, identifier, fake_get in scenarios:
            with _mock_cm(fake_get):
                res = self.client.post(
                    "/api/v1/faculty/me/identifiers/verify/",
                    {"provider": provider, "identifier": identifier},
                    format="json",
                )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.data["status"], "LOOKUP_FAILED")
            self.assertTrue(bool(res.data["warning"]))

    def test_admin_verify_identifier_endpoint_scoping_and_read_only(self):
        dept_it = Department.objects.create(code="IT", name="Information Technology")
        it_user = User.objects.create_user(
            email="it.fac@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        it_profile = FacultyProfile.objects.create(
            user=it_user,
            department=dept_it,
            full_name="Dr. IT Prof",
            designation="Professor",
        )
        super_admin = User.objects.create_user(
            email="super.verify@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )

        fake_client = MagicMock()
        resp_200 = MagicMock(status_code=200)
        resp_200.json.return_value = {
            "id": "https://openalex.org/A5023888391",
            "display_name": "Alice Sharma",
            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
        }
        fake_client.get.return_value = resp_200
        cm = MagicMock()
        cm.__enter__.return_value = fake_client
        cm.__exit__.return_value = False

        # FACULTY -> 403
        self.client.force_authenticate(user=self.user)
        self.assertEqual(
            self.client.post(
                f"/api/v1/admin/faculty/{self.profile.id}/verify-identifier/",
                {"provider": "OPENALEX", "identifier": "A5023888391"},
                format="json",
            ).status_code,
            403,
        )

        # DEPT_ADMIN own department -> 200 and read-only
        self.client.force_authenticate(user=self.admin)
        with patch("faculty.identifiers.httpx.Client", return_value=cm):
            res_own = self.client.post(
                f"/api/v1/admin/faculty/{self.profile.id}/verify-identifier/",
                {"provider": "OPENALEX", "identifier": "a5023888391"},
                format="json",
            )
        self.assertEqual(res_own.status_code, 200)
        self.assertEqual(res_own.data["status"], "VERIFIED_MATCH")
        self.profile.refresh_from_db()
        self.assertIsNone(self.profile.openalex_id)

        # DEPT_ADMIN cross-department -> 404
        self.assertEqual(
            self.client.post(
                f"/api/v1/admin/faculty/{it_profile.id}/verify-identifier/",
                {"provider": "OPENALEX", "identifier": "A5023888391"},
                format="json",
            ).status_code,
            404,
        )

        # SUPER_ADMIN any department -> 200
        self.client.force_authenticate(user=super_admin)
        with patch("faculty.identifiers.httpx.Client", return_value=cm):
            res_super = self.client.post(
                f"/api/v1/admin/faculty/{it_profile.id}/verify-identifier/",
                {"provider": "OPENALEX", "identifier": "A5023888391"},
                format="json",
            )
        self.assertEqual(res_super.status_code, 200)


class Fix3OnboardingPasswordRegressionTests(TestCase):
    """Regression tests for Fix 3: required usable password on faculty onboarding."""

    def setUp(self):
        self.dept = Department.objects.create(code="CE", name="Computer Engineering")
        self.admin = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="AdminPassword123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept,
        )
        self.client = APIClient()

    def test_invalid_onboarding_passwords_rejected_with_zero_writes(self):
        self.client.force_authenticate(user=self.admin)
        base_payload = {
            "email": "new.fac@ddu.ac.in",
            "full_name": "Dr. New Faculty",
            "designation": "Assistant Professor",
            "department_id": str(self.dept.id),
        }

        invalid_cases = [
            ("missing", {}),
            ("empty", {"password": ""}),
            ("whitespace_only", {"password": "        "}),
            ("too_short", {"password": "Short1!"}),
            ("short_with_spaces", {"password": "  abc12  "}),
        ]

        initial_users = User.objects.count()
        initial_profiles = FacultyProfile.objects.count()

        for label, extra in invalid_cases:
            payload = {**base_payload, **extra}
            res = self.client.post("/api/v1/admin/faculty/", payload, format="json")
            self.assertEqual(res.status_code, 400, msg=label)
            self.assertIn("password", res.data, msg=label)
            self.assertEqual(User.objects.count(), initial_users, msg=label)
            self.assertEqual(FacultyProfile.objects.count(), initial_profiles, msg=label)

    def test_valid_onboarding_password_is_hashed_omitted_and_can_login(self):
        self.client.force_authenticate(user=self.admin)
        raw_password = "UsablePassword123!"
        res = self.client.post(
            "/api/v1/admin/faculty/",
            {
                "email": "usable.fac@ddu.ac.in",
                "password": raw_password,
                "full_name": "Dr. Usable Faculty",
                "designation": "Assistant Professor",
                "department_id": str(self.dept.id),
            },
            format="json",
        )
        self.assertEqual(res.status_code, 201)
        self.assertNotIn("password", res.data)

        created_user = User.objects.get(email="usable.fac@ddu.ac.in")
        self.assertNotEqual(created_user.password, raw_password)
        self.assertTrue(created_user.check_password(raw_password))
        self.assertTrue(created_user.has_usable_password())

        # Newly onboarded faculty can log in immediately via JWT endpoint
        anon_client = APIClient()
        login_res = anon_client.post(
            "/api/v1/auth/login/",
            {"email": "usable.fac@ddu.ac.in", "password": raw_password},
            format="json",
        )
        self.assertEqual(login_res.status_code, 200)
        self.assertIn("access", login_res.data)

        # Admin profile update does not reset or alter the faculty user's password
        profile = created_user.faculty_profile
        patch_res = self.client.patch(
            f"/api/v1/admin/faculty/{profile.id}/",
            {"designation": "Associate Professor"},
            format="json",
        )
        self.assertEqual(patch_res.status_code, 200)
        created_user.refresh_from_db()
        self.assertTrue(created_user.check_password(raw_password))


class ResearcherIdentityDiscoveryTests(TestCase):
    """Tests for Researcher Identity Discovery provider search, matching, and admin endpoint."""

    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="disc.super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin_ce = User.objects.create_user(
            email="disc.admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.user_ce = User.objects.create_user(
            email="secret.login.name@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_ce = FacultyProfile.objects.create(
            user=self.user_ce,
            department=self.dept_ce,
            full_name="Dr. Brijesh S. Bhatt",
            designation="Professor",
            institutional_email="brij.ce@ddu.ac.in",
        )
        self.user_it = User.objects.create_user(
            email="disc.it@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.profile_it = FacultyProfile.objects.create(
            user=self.user_it,
            department=self.dept_it,
            full_name="Dr. Alice Sharma",
            designation="Professor",
        )
        self.client = APIClient()

    def _mock_httpx_get(self, side_effect):
        fake_client = MagicMock()
        fake_client.get.side_effect = side_effect
        cm = MagicMock()
        cm.__enter__.return_value = fake_client
        cm.__exit__.return_value = False
        return patch("faculty.identifiers.httpx.Client", return_value=cm)

    def test_search_openalex_authors_success_and_error_modes(self):
        from faculty.identifiers import search_openalex_authors

        def ok_get(url, params=None):
            self.assertIn("api.openalex.org/authors", url)
            self.assertEqual(params["search"], "Brijesh S. Bhatt")
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "results": [
                    {
                        "id": "https://openalex.org/A5023888391",
                        "display_name": "Brijesh S. Bhatt",
                        "display_name_alternatives": ["B. S. Bhatt", "Brijeshkumar Bhatt"],
                        "ids": {"orcid": "https://orcid.org/0000-0002-1825-0097"},
                        "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                        "works_count": 42,
                        "cited_by_count": 120,
                    },
                    {
                        "id": "https://openalex.org/A9999999999",
                        "display_name": "Brijesh Bhatt",
                        "display_name_alternatives": [],
                        "ids": {"orcid": "invalid-orcid"},
                        "affiliations": [],
                        "works_count": 3,
                    },
                ]
            }
            return resp

        with self._mock_httpx_get(ok_get):
            cands, warn = search_openalex_authors("Dr. Brijesh S. Bhatt")
        self.assertIsNone(warn)
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0]["openalex_id"], "A5023888391")
        self.assertEqual(cands[0]["orcid"], "0000-0002-1825-0097")
        self.assertEqual(cands[0]["alternative_names"], ["B. S. Bhatt", "Brijeshkumar Bhatt"])
        self.assertEqual(cands[0]["works_count"], 42)
        self.assertIsNone(cands[1]["orcid"])

        # Empty results
        with self._mock_httpx_get(lambda url, params=None: MagicMock(status_code=200, json=lambda: {"results": []})):
            empty_cands, empty_warn = search_openalex_authors("Nobody Here")
        self.assertEqual(empty_cands, [])
        self.assertIsNone(empty_warn)

        # HTTP 429, timeout, and malformed JSON
        with self._mock_httpx_get(lambda url, params=None: MagicMock(status_code=429)):
            c429, w429 = search_openalex_authors("Brijesh S. Bhatt")
        self.assertEqual(c429, [])
        self.assertIn("429", w429)

        def raise_timeout(url, params=None):
            raise httpx.TimeoutException("timeout")

        with self._mock_httpx_get(raise_timeout):
            cto, wto = search_openalex_authors("Brijesh S. Bhatt")
        self.assertEqual(cto, [])
        self.assertIn("timed out", wto.lower())

        with self._mock_httpx_get(
            lambda url, params=None: MagicMock(status_code=200, json=MagicMock(side_effect=ValueError("bad json")))
        ):
            cbad, wbad = search_openalex_authors("Brijesh S. Bhatt")
        self.assertEqual(cbad, [])
        self.assertIn("malformed json", wbad.lower())

    def test_search_orcid_authors_success_checksum_and_error_modes(self):
        from faculty.identifiers import search_orcid_authors

        def ok_orcid(url, params=None):
            self.assertIn("pub.orcid.org/v3.0/expanded-search/", url)
            self.assertEqual(params["q"], "Brijesh S. Bhatt")
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "expanded-result": [
                    {
                        "orcid-id": "0000-0002-1825-0097",
                        "given-names": "Brijesh S.",
                        "family-names": "Bhatt",
                        "credit-name": "Brijesh S. Bhatt",
                        "other-name": ["B. S. Bhatt"],
                        "institution-name": ["Dharmsinh Desai University"],
                    },
                    {
                        "orcid-id": "0000-0002-1825-0098",  # invalid checksum -> skipped
                        "given-names": "Bad",
                        "family-names": "Checksum",
                    },
                    {
                        "orcid-id": "0000-0001-5109-3700",
                        "given-names": "Brijesh",
                        "family-names": "Bhatt",
                        "institution-name": ["Other University"],
                    },
                ]
            }
            return resp

        with self._mock_httpx_get(ok_orcid):
            cands, warn = search_orcid_authors("Dr. Brijesh S. Bhatt")
        self.assertIsNone(warn)
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0]["orcid"], "0000-0002-1825-0097")
        self.assertEqual(cands[0]["affiliations"], ["Dharmsinh Desai University"])
        self.assertIn("B. S. Bhatt", cands[0]["alternative_names"])

        # 429, timeout, malformed JSON
        with self._mock_httpx_get(lambda url, params=None: MagicMock(status_code=429)):
            _, w429 = search_orcid_authors("Brijesh S. Bhatt")
        self.assertIn("429", w429)

        def raise_timeout(url, params=None):
            raise httpx.TimeoutException("timeout")

        with self._mock_httpx_get(raise_timeout):
            _, wto = search_orcid_authors("Brijesh S. Bhatt")
        self.assertIn("timed out", wto.lower())

        with self._mock_httpx_get(
            lambda url, params=None: MagicMock(status_code=200, json=MagicMock(side_effect=ValueError("bad json")))
        ):
            _, wbad = search_orcid_authors("Brijesh S. Bhatt")
        self.assertIn("malformed json", wbad.lower())

    def test_candidate_matching_rules_corroboration_and_ambiguity(self):
        from faculty.identifiers import discover_researcher_identifiers

        # Add local publication with DOI for DOI-corroboration test
        pub = Publication.objects.create(
            title="Cloud Intrusion Detection",
            doi="10.1000/ddu.brij.2025",
            publication_year=2025,
        )
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.profile_ce,
            author_name="Dr. Brijesh S. Bhatt",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
        )

        # Case 1: OpenAlex missing affiliation but corroborated by local DOI; ORCID missing affiliation -> ambiguous;
        # Candidate matching only login email string must NOT match; surname-only ("Anil Bhatt") must NOT match.
        def fake_get(url, params=None):
            resp = MagicMock(status_code=200)
            if "api.openalex.org/authors" in url:
                resp.json.return_value = {
                    "results": [
                        {
                            "id": "https://openalex.org/A5023888391",
                            "display_name": "Brijeshkumar S. Bhatt",
                            "display_name_alternatives": ["Brijesh S. Bhatt"],
                            "last_known_institutions": [],
                            "works_count": 15,
                        },
                        {
                            "id": "https://openalex.org/A8888888888",
                            "display_name": "Anil Bhatt",
                            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                            "works_count": 8,
                        },
                        {
                            "id": "https://openalex.org/A7777777777",
                            "display_name": "Secret Login Name",
                            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                            "works_count": 4,
                        },
                    ]
                }
                return resp
            if "api.openalex.org/works" in url:
                resp.json.return_value = {
                    "results": [
                        {
                            "title": "Cloud Intrusion Detection",
                            "doi": "https://doi.org/10.1000/ddu.brij.2025",
                            "authorships": [{"author": {"display_name": "Brijesh S. Bhatt"}}],
                        }
                    ]
                }
                return resp
            if "pub.orcid.org" in url:
                resp.json.return_value = {
                    "expanded-result": [
                        {
                            "orcid-id": "0000-0002-1825-0097",
                            "given-names": "Brijesh S.",
                            "family-names": "Bhatt",
                            "credit-name": "Brijesh S. Bhatt",
                            "institution-name": [],  # missing affiliation still retained as AMBIGUOUS_CANDIDATE
                        },
                        {
                            "orcid-id": "0000-0001-5109-3700",
                            "given-names": "B. S.",
                            "family-names": "Bhatt",
                            "institution-name": ["Other Institute"],
                        },
                    ]
                }
                return resp
            return MagicMock(status_code=404)

        with self._mock_httpx_get(fake_get):
            result = discover_researcher_identifiers(self.profile_ce)

        self.assertTrue(result["requires_admin_confirmation"])
        oa_cands = result["providers"]["OPENALEX"]["candidates"]
        # Surname-only and login-email candidate excluded; DOI-corroborated alt-name candidate is STRONG_CANDIDATE
        self.assertEqual(len(oa_cands), 1)
        self.assertEqual(oa_cands[0]["identifier"], "A5023888391")
        self.assertEqual(oa_cands[0]["classification"], "STRONG_CANDIDATE")
        self.assertTrue(any("DOI" in r for r in oa_cands[0]["reasons"]))

        orcid_cands = result["providers"]["ORCID"]["candidates"]
        self.assertEqual(len(orcid_cands), 2)
        self.assertEqual(orcid_cands[0]["classification"], "AMBIGUOUS_CANDIDATE")
        self.assertEqual(orcid_cands[1]["classification"], "AMBIGUOUS_CANDIDATE")

        # Case 2: Multiple strong candidates in the same provider must stay AMBIGUOUS_CANDIDATE
        def multi_strong_get(url, params=None):
            resp = MagicMock(status_code=200)
            if "api.openalex.org/authors" in url:
                resp.json.return_value = {
                    "results": [
                        {
                            "id": "https://openalex.org/A1111111",
                            "display_name": "Brijesh S. Bhatt",
                            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                            "works_count": 20,
                        },
                        {
                            "id": "https://openalex.org/A2222222",
                            "display_name": "Brijesh S. Bhatt",
                            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                            "works_count": 5,
                        },
                    ]
                }
                return resp
            if "pub.orcid.org" in url:
                return MagicMock(status_code=429)  # ORCID failure does not block OpenAlex
            return MagicMock(status_code=404)

        with self._mock_httpx_get(multi_strong_get):
            multi_res = discover_researcher_identifiers(self.profile_ce)
        self.assertEqual(multi_res["providers"]["ORCID"]["status"], "UNAVAILABLE")
        self.assertEqual(multi_res["providers"]["OPENALEX"]["status"], "OK")
        for cand in multi_res["providers"]["OPENALEX"]["candidates"]:
            self.assertEqual(cand["classification"], "AMBIGUOUS_CANDIDATE")

    def test_discover_identifiers_endpoint_permissions_non_mutation_and_scholar_sync(self):
        self.profile_ce.orcid = "0000-0001-5109-3700"
        self.profile_ce.save(update_fields=["orcid", "updated_at"])

        def fake_get(url, params=None):
            resp = MagicMock(status_code=200)
            if "api.openalex.org/authors" in url:
                resp.json.return_value = {
                    "results": [
                        {
                            "id": "https://openalex.org/A5023888391",
                            "display_name": "Brijesh S. Bhatt",
                            "last_known_institutions": [{"display_name": "Dharmsinh Desai University"}],
                            "works_count": 30,
                        }
                    ]
                }
                return resp
            if "pub.orcid.org" in url:
                resp.json.return_value = {"expanded-result": []}
                return resp
            return MagicMock(status_code=404)

        # FACULTY -> 403
        self.client.force_authenticate(user=self.user_ce)
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{self.profile_ce.id}/discover-identifiers/").status_code,
            403,
        )

        # DEPT_ADMIN own department -> 200, never mutates or overwrites existing ORCID
        self.client.force_authenticate(user=self.dept_admin_ce)
        with self._mock_httpx_get(fake_get):
            res_own = self.client.post(
                f"/api/v1/admin/faculty/{self.profile_ce.id}/discover-identifiers/",
                {},
                format="json",
            )
        self.assertEqual(res_own.status_code, 200)
        self.assertEqual(res_own.data["providers"]["OPENALEX"]["candidates"][0]["classification"], "STRONG_CANDIDATE")
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.orcid, "0000-0001-5109-3700")
        self.assertIsNone(self.profile_ce.openalex_id)

        # DEPT_ADMIN cross-department -> 404; nonexistent UUID -> 404
        self.assertEqual(
            self.client.post(f"/api/v1/admin/faculty/{self.profile_it.id}/discover-identifiers/").status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                "/api/v1/admin/faculty/00000000-0000-0000-0000-000000000099/discover-identifiers/"
            ).status_code,
            404,
        )

        # SUPER_ADMIN cross-department -> 200
        self.client.force_authenticate(user=self.super_admin)
        with self._mock_httpx_get(fake_get):
            res_super = self.client.post(
                f"/api/v1/admin/faculty/{self.profile_it.id}/discover-identifiers/",
                {"providers": ["OPENALEX"]},
                format="json",
            )
        self.assertEqual(res_super.status_code, 200)

        # Scholar profile URL syncs scholar_id safely and rejects conflicts
        patch_ok = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_ce.id}/",
            {"scholar_profile_url": "https://scholar.google.com/citations?user=AbCdEf123456"},
            format="json",
        )
        self.assertEqual(patch_ok.status_code, 200)
        self.profile_ce.refresh_from_db()
        self.assertEqual(self.profile_ce.scholar_id, "AbCdEf123456")

        patch_conflict = self.client.patch(
            f"/api/v1/admin/faculty/{self.profile_ce.id}/",
            {
                "scholar_profile_url": "https://scholar.google.com/citations?user=AbCdEf123456",
                "scholar_id": "DifferentId99",
            },
            format="json",
        )
        self.assertEqual(patch_conflict.status_code, 400)

