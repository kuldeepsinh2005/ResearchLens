"""Tests for v2.1 User constraints, JWT auth endpoints, and DRF RBAC permissions."""

from django.db import IntegrityError, transaction
from django.test import TestCase
from rest_framework.test import APIClient, APIRequestFactory

from accounts.models import User, UserRole
from accounts.permissions import (
    IsAssociatedFaculty,
    IsDeptAdmin,
    IsDeptAdminOrSuperAdmin,
    IsFaculty,
    IsFacultyOwner,
    IsSuperAdmin,
    object_in_department,
)
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


class AuthAndRBACTests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.faculty_user_a = User.objects.create_user(
            email="faculty.a@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.faculty_user_b = User.objects.create_user(
            email="faculty.b@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
        )
        self.dept_admin_ce = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.super_admin = User.objects.create_user(
            email="superadmin@ddu.ac.in",
            password="Password123!",
            role=UserRole.SUPER_ADMIN,
        )

        self.profile_a = FacultyProfile.objects.create(
            user=self.faculty_user_a,
            department=self.dept_ce,
            full_name="Dr. Faculty A",
            designation="Professor",
        )
        self.profile_b = FacultyProfile.objects.create(
            user=self.faculty_user_b,
            department=self.dept_it,
            full_name="Dr. Faculty B",
            designation="Assistant Professor",
        )
        self.client = APIClient()
        self.factory = APIRequestFactory()

    def test_user_role_and_department_constraints(self):
        with self.assertRaises(ValueError):
            User.objects.create_user(email="pub@ddu.ac.in", password="Password123!", role="PUBLIC")

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                User.objects.bulk_create(
                    [User(email="bad.fac@ddu.ac.in", role=UserRole.FACULTY, department=self.dept_ce)]
                )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                User.objects.bulk_create(
                    [User(email="bad.admin@ddu.ac.in", role=UserRole.DEPT_ADMIN, department=None)]
                )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                User.objects.bulk_create(
                    [User(email="FACULTY.A@ddu.ac.in", role=UserRole.FACULTY, department=None)]
                )

    def test_jwt_login_refresh_and_me_endpoints(self):
        unauth_res = self.client.get("/api/v1/auth/me/")
        self.assertEqual(unauth_res.status_code, 401)

        login_res = self.client.post(
            "/api/v1/auth/login/",
            {"email": "FACULTY.A@ddu.ac.in", "password": "Password123!"},
            format="json",
        )
        self.assertEqual(login_res.status_code, 200)
        self.assertEqual(login_res.data["user"]["role"], UserRole.FACULTY)
        self.assertEqual(login_res.data["user"]["department_id"], str(self.dept_ce.id))
        self.assertEqual(login_res.data["user"]["faculty_profile_id"], str(self.profile_a.id))

        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {login_res.data['access']}")
        me_res = self.client.get("/api/v1/auth/me/")
        self.assertEqual(me_res.status_code, 200)
        self.assertEqual(me_res.data["email"], "faculty.a@ddu.ac.in")

        refresh_res = self.client.post(
            "/api/v1/auth/refresh/",
            {"refresh": login_res.data["refresh"]},
            format="json",
        )
        self.assertEqual(refresh_res.status_code, 200)
        self.assertIn("access", refresh_res.data)

    def test_rbac_department_resolution_and_association_permissions(self):
        req_fac_a = self.factory.get("/")
        req_fac_a.user = self.faculty_user_a

        req_fac_b = self.factory.get("/")
        req_fac_b.user = self.faculty_user_b

        req_dept_ce = self.factory.get("/")
        req_dept_ce.user = self.dept_admin_ce

        req_super = self.factory.get("/")
        req_super.user = self.super_admin

        self.assertTrue(IsFaculty().has_permission(req_fac_a, None))
        self.assertFalse(IsDeptAdmin().has_permission(req_fac_a, None))
        self.assertTrue(IsDeptAdmin().has_permission(req_dept_ce, None))
        self.assertTrue(IsSuperAdmin().has_permission(req_super, None))

        owner_perm = IsFacultyOwner()
        self.assertTrue(owner_perm.has_object_permission(req_fac_a, None, self.profile_a))
        self.assertFalse(owner_perm.has_object_permission(req_fac_a, None, self.profile_b))

        # Publication department resolution & association ownership
        pub_ce_only = Publication.objects.create(title="CE Paper", publication_year=2025)
        link_a = PublicationAuthor.objects.create(
            publication=pub_ce_only,
            faculty=self.profile_a,
            author_name="Dr. Faculty A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
        )
        pub_it_only = Publication.objects.create(title="IT Paper", publication_year=2025)
        link_b_rej = PublicationAuthor.objects.create(
            publication=pub_it_only,
            faculty=self.profile_b,
            author_name="Dr. Faculty B",
            author_position=1,
            approval_status=ApprovalStatus.REJECTED,
        )

        dept_perm = IsDeptAdminOrSuperAdmin()
        self.assertTrue(dept_perm.has_object_permission(req_dept_ce, None, pub_ce_only))
        self.assertFalse(dept_perm.has_object_permission(req_dept_ce, None, pub_it_only))
        self.assertTrue(dept_perm.has_object_permission(req_super, None, pub_it_only))

        self.assertTrue(owner_perm.has_object_permission(req_fac_a, None, link_a))
        self.assertFalse(owner_perm.has_object_permission(req_fac_a, None, link_b_rej))

        # IsAssociatedFaculty grants access for any existing PublicationAuthor link (PENDING/APPROVED/REJECTED/removed),
        # and denies unassociated faculty.
        assoc_perm = IsAssociatedFaculty()
        self.assertTrue(assoc_perm.has_object_permission(req_fac_a, None, pub_ce_only))
        self.assertFalse(assoc_perm.has_object_permission(req_fac_a, None, pub_it_only))
        self.assertTrue(assoc_perm.has_object_permission(req_fac_b, None, pub_it_only))

        link_a.is_removed = True
        link_a.save()
        self.assertTrue(assoc_perm.has_object_permission(req_fac_a, None, pub_ce_only))

    def test_object_in_department_helper_coverage(self):
        # Faculty User object resolves via faculty_profile.department_id
        self.assertTrue(object_in_department(self.faculty_user_a, self.dept_ce.id))
        self.assertFalse(object_in_department(self.faculty_user_a, self.dept_it.id))

        # User without FacultyProfile returns False safely (no RelatedObjectDoesNotExist)
        user_no_prof = User.objects.create_user(
            email="noprof@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.assertFalse(object_in_department(user_no_prof, self.dept_ce.id))

        # Direct department_id (FacultyProfile) and faculty relation (PublicationAuthor)
        self.assertTrue(object_in_department(self.profile_a, self.dept_ce.id))
        pub = Publication.objects.create(title="Dept Helper Pub", publication_year=2025)
        link = PublicationAuthor.objects.create(
            publication=pub,
            faculty=self.profile_a,
            author_name="Dr. Faculty A",
            author_position=1,
            approval_status=ApprovalStatus.PENDING,
        )
        ext_link = PublicationAuthor.objects.create(
            publication=pub,
            faculty=None,
            author_name="External",
            author_position=2,
            approval_status=None,
        )
        self.assertTrue(object_in_department(link, self.dept_ce.id))
        self.assertFalse(object_in_department(ext_link, self.dept_ce.id))
        self.assertFalse(object_in_department(None, self.dept_ce.id))
        self.assertFalse(object_in_department(object(), self.dept_ce.id))
