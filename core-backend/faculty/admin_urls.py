"""URL routing for /api/v1/admin/faculty/*."""

from rest_framework.routers import DefaultRouter

from .views import AdminFacultyViewSet

app_name = "faculty_admin"

router = DefaultRouter()
router.register("", AdminFacultyViewSet, basename="admin-faculty")

urlpatterns = router.urls
