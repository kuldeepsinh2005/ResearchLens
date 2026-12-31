import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout.jsx";
import ProtectedRoute from "./components/ProtectedRoute.jsx";
import { AssistantProvider } from "./context/AssistantContext.jsx";
import { AuthProvider } from "./context/AuthContext.jsx";
import AdminWorkspacePage from "./pages/AdminWorkspacePage.jsx";
import AnalyticsPage from "./pages/AnalyticsPage.jsx";
import AssistantPage from "./pages/AssistantPage.jsx";
import FacultyDirectoryPage from "./pages/FacultyDirectoryPage.jsx";
import FacultyProfilePage from "./pages/FacultyProfilePage.jsx";
import FacultyWorkspacePage from "./pages/FacultyWorkspacePage.jsx";
import ForgotPasswordPage from "./pages/ForgotPasswordPage.jsx";
import LoginPage from "./pages/LoginPage.jsx";
import PublicationDetailPage from "./pages/PublicationDetailPage.jsx";
import PublicationsPage from "./pages/PublicationsPage.jsx";
import ResetPasswordPage from "./pages/ResetPasswordPage.jsx";

export default function App() {
  return (
    <AuthProvider>
      <AssistantProvider>
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route path="/" element={<FacultyDirectoryPage />} />
              <Route path="/faculty/:id" element={<FacultyProfilePage />} />
              <Route path="/publications" element={<PublicationsPage />} />
              <Route path="/publications/:id" element={<PublicationDetailPage />} />
              <Route
                path="/analytics"
                element={
                  <ProtectedRoute>
                    <AnalyticsPage />
                  </ProtectedRoute>
                }
              />
              <Route path="/assistant" element={<AssistantPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/forgot-password" element={<ForgotPasswordPage />} />
              <Route path="/reset-password" element={<ResetPasswordPage />} />
              <Route
                path="/faculty-workspace"
                element={
                  <ProtectedRoute allowedRoles={["FACULTY"]}>
                    <FacultyWorkspacePage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/admin"
                element={
                  <ProtectedRoute allowedRoles={["DEPT_ADMIN", "SUPER_ADMIN"]}>
                    <AdminWorkspacePage />
                  </ProtectedRoute>
                }
              />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </AssistantProvider>
    </AuthProvider>
  );
}
