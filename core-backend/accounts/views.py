"""Authentication views: login, refresh, and current user profile (/api/v1/auth/*)."""

from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from .serializers import ResearchLensTokenObtainPairSerializer, UserMeSerializer


class LoginView(TokenObtainPairView):
    permission_classes = [AllowAny]
    serializer_class = ResearchLensTokenObtainPairSerializer


class RefreshView(TokenRefreshView):
    permission_classes = [AllowAny]


class MeView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        return Response(UserMeSerializer(request.user).data)
