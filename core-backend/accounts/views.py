"""Authentication views: login, refresh, password reset, and current user profile (/api/v1/auth/*)."""

import logging
from urllib.parse import quote

from django.conf import settings
from django.contrib.auth.tokens import default_token_generator
from django.core.mail import send_mail
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_encode
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from .models import User
from .serializers import (
    PasswordResetConfirmSerializer,
    PasswordResetRequestSerializer,
    PasswordResetValidateSerializer,
    ResearchLensTokenObtainPairSerializer,
    UserMeSerializer,
)

logger = logging.getLogger(__name__)

GENERIC_PASSWORD_RESET_MESSAGE = (
    "If an account exists with this email address, password-reset instructions will be sent."
)


class LoginView(TokenObtainPairView):
    permission_classes = [AllowAny]
    serializer_class = ResearchLensTokenObtainPairSerializer
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_login"


class RefreshView(TokenRefreshView):
    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "auth_refresh"


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response(UserMeSerializer(request.user).data)


class PasswordResetRequestView(APIView):
    """Initiate a time-limited email password-reset link without revealing account existence."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "password_reset_request"

    def post(self, request):
        serializer = PasswordResetRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        email = serializer.validated_data["email"]

        user = User.objects.filter(email__iexact=email, is_active=True).first()
        if user is not None:
            uid = urlsafe_base64_encode(force_bytes(user.pk))
            token = default_token_generator.make_token(user)
            base_url = getattr(settings, "FRONTEND_BASE_URL", "http://localhost:5173").rstrip("/")
            reset_url = f"{base_url}/reset-password?uid={quote(uid)}&token={quote(token)}"
            timeout_minutes = max(1, int(getattr(settings, "PASSWORD_RESET_TIMEOUT", 3600)) // 60)

            subject = "ResearchLens — Password Reset Instructions"
            body = (
                "Hello,\n\n"
                "A password reset was requested for your ResearchLens account at "
                "Dharmsinh Desai University.\n\n"
                f"To set a new password, open the link below:\n{reset_url}\n\n"
                f"This link is time-limited and will expire in {timeout_minutes} minutes "
                "or once it is used.\n\n"
                "If you did not request a password reset, you can safely ignore this email. "
                "Your password will remain unchanged.\n\n"
                "— ResearchLens Team"
            )
            try:
                send_mail(
                    subject=subject,
                    message=body,
                    from_email=getattr(settings, "DEFAULT_FROM_EMAIL", "ResearchLens <noreply@ddu.ac.in>"),
                    recipient_list=[user.email],
                    fail_silently=False,
                )
            except Exception:
                # Never leak delivery failures or account existence; log class only without tokens.
                logger.exception("Failed to send password-reset email.")

        return Response({"detail": GENERIC_PASSWORD_RESET_MESSAGE}, status=status.HTTP_200_OK)


class PasswordResetValidateView(APIView):
    """Validate a password-reset uid/token pair via POST so tokens stay out of query logs."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "password_reset_confirm"

    def post(self, request):
        serializer = PasswordResetValidateSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        return Response({"valid": True}, status=status.HTTP_200_OK)


class PasswordResetConfirmView(APIView):
    """Complete a password reset using a valid, single-use, time-limited token."""

    permission_classes = [AllowAny]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "password_reset_confirm"

    def post(self, request):
        serializer = PasswordResetConfirmSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.validated_data["user"]
        user.set_password(serializer.validated_data["new_password"])
        user.save(update_fields=["password", "updated_at"])
        return Response(
            {"detail": "Your password has been reset successfully. You can now sign in."},
            status=status.HTTP_200_OK,
        )
