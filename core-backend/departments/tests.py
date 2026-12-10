"""Tests for Module 2 Department management APIs (/api/v1/departments/)."""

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

    def test_dept_admin_read_only_own_department_and_cross_dept_403(self):
        self.client.force_authenticate(user=self.dept_admin_ce)

        list_res = self.client.get("/api/v1/departments/")
        self.assertEqual(list_res.status_code, 200)
        self.assertEqual(len(list_res.data), 1)
        self.assertEqual(list_res.data[0]["code"], "CE")

        own_res = self.client.get(f"/api/v1/departments/{self.dept_ce.id}/")
        self.assertEqual(own_res.status_code, 200)

        cross_res = self.client.get(f"/api/v1/departments/{self.dept_it.id}/")
        self.assertEqual(cross_res.status_code, 403)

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
        self.assertEqual(self.client.get("/api/v1/departments/").status_code, 403)
        self.assertEqual(
            self.client.post("/api/v1/departments/", {"code": "ME", "name": "Mech"}, format="json").status_code,
            403,
        )
