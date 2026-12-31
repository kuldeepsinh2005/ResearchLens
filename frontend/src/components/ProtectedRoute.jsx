import { Navigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";

export default function ProtectedRoute({ allowedRoles, children }) {
  const { user, loading, isAuthenticated } = useAuth();

  if (loading) {
    return (
      <div className="max-w-md mx-auto my-12 rl-card py-10 px-6 text-center space-y-2">
        <div className="w-6 h-6 mx-auto rounded-full border-2 border-rl-border border-t-rl-teal animate-spin" />
        <p className="text-sm text-rl-ink-muted">Checking authentication...</p>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }

  if (allowedRoles && !allowedRoles.includes(user.role)) {
    return (
      <div className="max-w-lg mx-auto my-8 rl-auth-shell">
        <div className="h-1 bg-rl-crimson rounded-t-[0.875rem]" />
        <div className="p-8 text-center space-y-2.5">
          <h2 className="text-xl font-bold text-rl-crimson">Access Restricted</h2>
          <p className="text-sm text-rl-ink-secondary">
            Your account role ({user.role}) does not have access to this workspace.
          </p>
        </div>
      </div>
    );
  }

  return children;
}
