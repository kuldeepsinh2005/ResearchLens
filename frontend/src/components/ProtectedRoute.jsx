import { Navigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";

export default function ProtectedRoute({ allowedRoles, children }) {
  const { user, loading, isAuthenticated } = useAuth();

  if (loading) {
    return (
      <div className="py-12 text-center text-sm text-slate-500">
        Checking authentication...
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }

  if (allowedRoles && !allowedRoles.includes(user.role)) {
    return (
      <div className="max-w-lg mx-auto bg-white border border-rose-200 rounded-xl p-6 text-center space-y-2">
        <h2 className="text-lg font-semibold text-rose-700">Access Restricted</h2>
        <p className="text-sm text-slate-600">
          Your account role ({user.role}) does not have access to this workspace.
        </p>
      </div>
    );
  }

  return children;
}
