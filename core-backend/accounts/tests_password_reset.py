"""Focused tests for email-based password reset (/api/v1/auth/password-reset/*)."""

from __future__ import annotations

from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from django.contrib.auth.tokens import default_token_generator
from django.core import mail
from django.core.cache import cache
from django.test import TestCase, override_settings
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode
from rest_framework.test import APIClient
from rest_framework.throttling import ScopedRateThrottle

from accounts.models import User, UserRole
from accounts.views import GENERIC_PASSWORD_RESET_MESSAGE


@override_settings(
    EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend",
    FRONTEND_BASE_URL="https://researchlens.ddu.ac.in",
    PASSWORD_RESET_TIMEOUT=3600,
)
class PasswordResetFlowTests(TestCase):
    """Covers request, anti-enumeration, email, validate, confirm, expiry, reuse, and throttling."""

    def setUp(self):
        cache.clear()
        self.client = APIClient()
        self.user = User.objects.create_user(
            email="faculty.reset@ddu.ac.in",
            password="InitialStrongPassword#1",
            role=UserRole.FACULTY,
            is_active=True,
        )
        self.inactive_user = User.objects.create_user(
            email="inactive.reset@ddu.ac.in",
            password="InitialStrongPassword#1",
            role=UserRole.FACULTY,
            is_active=False,
        )

    def _extract_uid_token(self, email_body: str) -> tuple[str, str]:
        for line in email_body.splitlines():
            if line.startswith("https://researchlens.ddu.ac.in/reset-password?"):
                qs = parse_qs(urlparse(line.strip()).query)
                return qs["uid"][0], qs["token"][0]
        self.fail("Reset URL not found in email body.")

    def test_request_registered_vs_unregistered_vs_inactive_same_response(self):
        r_reg = self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": "Faculty.Reset@ddu.ac.in"},
            format="json",
        )
        self.assertEqual(r_reg.status_code, 200)
        self.assertEqual(r_reg.data["detail"], GENERIC_PASSWORD_RESET_MESSAGE)
        self.assertEqual(len(mail.outbox), 1)
        sent = mail.outbox[0]
        self.assertEqual(sent.to, ["faculty.reset@ddu.ac.in"])
        self.assertIn("ResearchLens", sent.subject)
        self.assertIn("https://researchlens.ddu.ac.in/reset-password?", sent.body)
        self.assertIn("expire in 60 minutes", sent.body)
        self.assertIn("ignore this email", sent.body.lower())

        # Unregistered email -> identical message, no extra email sent
        r_unreg = self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": "nobody@ddu.ac.in"},
            format="json",
        )
        self.assertEqual(r_unreg.status_code, 200)
        self.assertEqual(r_unreg.data["detail"], GENERIC_PASSWORD_RESET_MESSAGE)
        self.assertEqual(len(mail.outbox), 1)

        # Inactive user -> identical message, no extra email sent
        r_inact = self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": "inactive.reset@ddu.ac.in"},
            format="json",
        )
        self.assertEqual(r_inact.status_code, 200)
        self.assertEqual(r_inact.data["detail"], GENERIC_PASSWORD_RESET_MESSAGE)
        self.assertEqual(len(mail.outbox), 1)

    def test_full_reset_flow_and_token_single_use(self):
        self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": self.user.email},
            format="json",
        )
        uid, token = self._extract_uid_token(mail.outbox[0].body)

        # Validate endpoint accepts valid token
        r_val = self.client.post(
            "/api/v1/auth/password-reset/validate/",
            {"uid": uid, "token": token},
            format="json",
        )
        self.assertEqual(r_val.status_code, 200)
        self.assertTrue(r_val.data["valid"])

        # Confirm reset succeeds
        new_pw = "BrandNewStrongPass#2027"
        r_ok = self.client.post(
            "/api/v1/auth/password-reset/confirm/",
            {
                "uid": uid,
                "token": token,
                "new_password": new_pw,
                "confirm_password": new_pw,
            },
            format="json",
        )
        self.assertEqual(r_ok.status_code, 200)

        # Old password no longer works; new password logs in
        r_old_login = self.client.post(
            "/api/v1/auth/login/",
            {"email": self.user.email, "password": "InitialStrongPassword#1"},
            format="json",
        )
        self.assertEqual(r_old_login.status_code, 401)

        r_new_login = self.client.post(
            "/api/v1/auth/login/",
            {"email": self.user.email, "password": new_pw},
            format="json",
        )
        self.assertEqual(r_new_login.status_code, 200)

        # Reusing the same token must fail
        r_reuse = self.client.post(
            "/api/v1/auth/password-reset/confirm/",
            {
                "uid": uid,
                "token": token,
                "new_password": "AnotherStrongPass#2028",
                "confirm_password": "AnotherStrongPass#2028",
            },
            format="json",
        )
        self.assertEqual(r_reuse.status_code, 400)

    def test_invalid_expired_mismatch_and_weak_password(self):
        uid = urlsafe_base64_encode(force_bytes(self.user.pk))
        token = default_token_generator.make_token(self.user)

        # Invalid token
        r_bad = self.client.post(
            "/api/v1/auth/password-reset/validate/",
            {"uid": uid, "token": "not-a-valid-token"},
            format="json",
        )
        self.assertEqual(r_bad.status_code, 400)

        # Expired token
        with override_settings(PASSWORD_RESET_TIMEOUT=-1):
            r_exp = self.client.post(
                "/api/v1/auth/password-reset/confirm/",
                {
                    "uid": uid,
                    "token": token,
                    "new_password": "ValidPassword#999",
                    "confirm_password": "ValidPassword#999",
                },
                format="json",
            )
        self.assertEqual(r_exp.status_code, 400)

        # Password mismatch
        r_mm = self.client.post(
            "/api/v1/auth/password-reset/confirm/",
            {
                "uid": uid,
                "token": token,
                "new_password": "ValidPassword#999",
                "confirm_password": "DifferentPassword#999",
            },
            format="json",
        )
        self.assertEqual(r_mm.status_code, 400)
        self.assertIn("confirm_password", r_mm.data)

        # Weak password rejected by Django validators
        r_weak = self.client.post(
            "/api/v1/auth/password-reset/confirm/",
            {
                "uid": uid,
                "token": token,
                "new_password": "123",
                "confirm_password": "123",
            },
            format="json",
        )
        self.assertEqual(r_weak.status_code, 400)
        self.assertIn("new_password", r_weak.data)

    def test_password_reset_request_is_throttled(self):
        cache.clear()
        with patch.dict(ScopedRateThrottle.THROTTLE_RATES, {"password_reset_request": "2/hour"}):
            r1 = self.client.post("/api/v1/auth/password-reset/request/", {"email": "a@ddu.ac.in"}, format="json")
            r2 = self.client.post("/api/v1/auth/password-reset/request/", {"email": "b@ddu.ac.in"}, format="json")
            r3 = self.client.post("/api/v1/auth/password-reset/request/", {"email": "c@ddu.ac.in"}, format="json")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 429)
        cache.clear()

    def test_recipient_uses_user_email_not_institutional_email_and_smtp_failure_safe(self):
        import smtplib
        from departments.models import Department
        from faculty.models import FacultyProfile

        dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        FacultyProfile.objects.create(
            user=self.user,
            department=dept,
            full_name="Reset Test Faculty",
            designation="Professor",
            institutional_email="different.inst@ddu.ac.in",
            is_active=True,
        )

        # 1. Requesting institutional_email that is NOT a User.email sends ZERO emails.
        mail.outbox.clear()
        r_inst = self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": "different.inst@ddu.ac.in"},
            format="json",
        )
        self.assertEqual(r_inst.status_code, 200)
        self.assertEqual(r_inst.data["detail"], GENERIC_PASSWORD_RESET_MESSAGE)
        self.assertEqual(len(mail.outbox), 0)

        # 2. Requesting User.email sends strictly to User.email, NOT institutional_email.
        r_user = self.client.post(
            "/api/v1/auth/password-reset/request/",
            {"email": self.user.email},
            format="json",
        )
        self.assertEqual(r_user.status_code, 200)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.user.email])
        self.assertNotIn("different.inst@ddu.ac.in", mail.outbox[0].to)

        # 3. SMTP failure returns identical generic HTTP 200 and logs no tokens or passwords.
        with (
            patch(
                "accounts.views.send_mail",
                side_effect=smtplib.SMTPException("SMTP temporarily unavailable"),
            ),
            self.assertLogs("accounts.views", level="ERROR") as log_cm,
        ):
            r_fail = self.client.post(
                "/api/v1/auth/password-reset/request/",
                {"email": self.user.email},
                format="json",
            )
        self.assertEqual(r_fail.status_code, 200)
        self.assertEqual(r_fail.data["detail"], GENERIC_PASSWORD_RESET_MESSAGE)
        joined_logs = "\n".join(log_cm.output)
        self.assertNotIn("InitialStrongPassword#1", joined_logs)
        self.assertNotIn("reset-password?uid=", joined_logs)
        self.assertNotIn("token=", joined_logs)
