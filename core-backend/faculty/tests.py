"""Tests for Module 2 Faculty onboarding, administration, and lifecycle APIs."""

from unittest.mock import patch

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
            {"is_active": False},
            {"scholar_id": "hijacked"},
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
                "scholar_id": "newScholarId",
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

