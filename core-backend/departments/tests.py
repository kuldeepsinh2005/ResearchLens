"""Tests for Module 2 Department management APIs (/api/v1/departments/)."""

from unittest.mock import patch

from django.db import IntegrityError
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import User, UserRole
from departments.models import Department


class DepartmentAPITests(TestCase):
    def setUp(self):
        self.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        self.dept_it = Department.objects.create(code="IT", name="Information Technology")

        self.super_admin = User.objects.create_user(
            email="super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        self.dept_admin_ce = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=self.dept_ce,
        )
        self.faculty_user = User.objects.create_user(
            email="faculty@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        self.client = APIClient()

    def test_super_admin_can_create_list_update_and_toggle_departments(self):
        self.client.force_authenticate(user=self.super_admin)

        create_res = self.client.post(
            "/api/v1/departments/",
            {"code": "ec", "name": "Electronics & Communication"},
            format="json",
        )
        self.assertEqual(create_res.status_code, 201)
        self.assertEqual(create_res.data["code"], "EC")
        dept_id = create_res.data["id"]

        # Duplicate code rejected
        dup_res = self.client.post(
            "/api/v1/departments/",
            {"code": "EC", "name": "Duplicate"},
            format="json",
        )
        self.assertEqual(dup_res.status_code, 400)

        # Update name & deactivate
        patch_res = self.client.patch(
            f"/api/v1/departments/{dept_id}/",
            {"name": "EC Engineering"},
            format="json",
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertEqual(patch_res.data["name"], "EC Engineering")

        deact_res = self.client.post(f"/api/v1/departments/{dept_id}/deactivate/")
        self.assertEqual(deact_res.status_code, 200)
        self.assertFalse(deact_res.data["is_active"])

        # SUPER_ADMIN retains global access across departments
        all_res = self.client.get("/api/v1/departments/")
        self.assertEqual(all_res.status_code, 200)
        self.assertEqual(all_res.data["count"], 3)

    def test_dept_admin_read_only_own_department_and_cross_dept_404(self):
        self.client.force_authenticate(user=self.dept_admin_ce)

        list_res = self.client.get("/api/v1/departments/")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(list_res.data["count"], 1)
        self.assertEqual(list_res.data["results"][0]["code"], "CE")

        own_res = self.client.get(f"/api/v1/departments/{self.dept_ce.id}/")
        self.assertEqual(own_res.status_code, 200)

        # Queryset scoping excludes other departments across detail actions -> 404
        cross_res = self.client.get(f"/api/v1/departments/{self.dept_it.id}/")
        self.assertEqual(cross_res.status_code, 404)

        # DEPT_ADMIN cannot create or update departments
        self.assertEqual(
            self.client.post("/api/v1/departments/", {"code": "ME", "name": "Mech"}, format="json").status_code,
            403,
        )
        self.assertEqual(
            self.client.patch(f"/api/v1/departments/{self.dept_ce.id}/", {"name": "Changed"}, format="json").status_code,
            403,
        )

    def test_faculty_cannot_access_department_admin_endpoints(self):
        self.client.force_authenticate(user=self.faculty_user)
        # Faculty can read active departments via public-safe serializer
        get_res = self.client.get("/api/v1/departments/")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(set(get_res.data["results"][0].keys()), {"id", "code", "name"})
        # Write/admin actions remain forbidden (403)
        self.assertEqual(
            self.client.post("/api/v1/departments/", {"code": "ME", "name": "Mech"}, format="json").status_code,
            403,
        )
        self.assertEqual(
            self.client.patch(f"/api/v1/departments/{self.dept_ce.id}/", {"name": "Changed"}, format="json").status_code,
            403,
        )
        self.assertEqual(
            self.client.post(f"/api/v1/departments/{self.dept_ce.id}/deactivate/").status_code,
            403,
        )

    def test_public_visitor_can_list_active_departments_only(self):
        inactive_dept = Department.objects.create(
            code="MECH", name="Mechanical Engineering", is_active=False
        )
        # Unauthenticated public visitor sees active departments only with public-safe fields
        list_res = self.client.get("/api/v1/departments/")
        self.assertEqual(list_res.status_code, 200)
        codes = [item["code"] for item in list_res.data["results"]]
        self.assertEqual(codes, ["CE", "IT"])
        self.assertNotIn("MECH", codes)
        self.assertEqual(set(list_res.data["results"][0].keys()), {"id", "code", "name"})

        # Active detail -> 200; inactive detail -> 404
        self.assertEqual(self.client.get(f"/api/v1/departments/{self.dept_ce.id}/").status_code, 200)
        self.assertEqual(self.client.get(f"/api/v1/departments/{inactive_dept.id}/").status_code, 404)

        # Unauthenticated writes -> 401
        self.assertEqual(
            self.client.post("/api/v1/departments/", {"code": "EC", "name": "EC"}, format="json").status_code,
            401,
        )
        self.assertEqual(
            self.client.patch(f"/api/v1/departments/{self.dept_ce.id}/", {"name": "X"}, format="json").status_code,
            401,
        )
        self.assertEqual(
            self.client.post(f"/api/v1/departments/{self.dept_ce.id}/activate/").status_code,
            401,
        )

    def test_department_concurrency_integrity_error_and_pagination(self):
        self.client.force_authenticate(user=self.super_admin)

        # Known unique code collision at DB level -> 400
        with patch(
            "departments.serializers.DepartmentSerializer.save",
            side_effect=IntegrityError('duplicate key value violates unique constraint "departments_code_key"'),
        ):
            res = self.client.post("/api/v1/departments/", {"code": "NEWD", "name": "New Dept"}, format="json")
            self.assertEqual(res.status_code, 400)
            self.assertIn("code", res.data)

        # Unrelated IntegrityError mentioning "code" column is NOT misclassified as duplicate code
        with patch(
            "departments.serializers.DepartmentSerializer.save",
            side_effect=IntegrityError('null value in column "code" violates not-null constraint'),
        ):
            with self.assertRaises(IntegrityError):
                self.client.post("/api/v1/departments/", {"code": "NEWD2", "name": "New Dept 2"}, format="json")

        # Pagination: 2 existing + 21 created = 23 -> page 1 has 20, page 2 has 3
        for idx in range(21):
            Department.objects.create(code=f"D{idx:02d}", name=f"Dept {idx}")

        page1 = self.client.get("/api/v1/departments/")
        self.assertEqual(page1.status_code, 200)
        self.assertEqual(page1.data["count"], 23)
        self.assertEqual(len(page1.data["results"]), 20)
        self.assertIsNotNone(page1.data["next"])
        self.assertIsNone(page1.data["previous"])

        page2 = self.client.get("/api/v1/departments/?page=2")
        self.assertEqual(page2.status_code, 200)
        self.assertEqual(len(page2.data["results"]), 3)
        self.assertIsNone(page2.data["next"])
        self.assertIsNotNone(page2.data["previous"])
