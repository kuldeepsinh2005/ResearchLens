import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";

function navLinkClass({ isActive }) {
  return `px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
    isActive
      ? "bg-indigo-50 text-indigo-700"
      : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
  }`;
}

export default function Layout() {
  const { user, isAuthenticated, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate("/");
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <Link to="/" className="flex items-center gap-2.5 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 text-white flex items-center justify-center font-bold text-sm">
              RL
            </div>
            <div>
              <div className="font-bold text-slate-900 leading-tight">ResearchLens</div>
              <div className="text-[11px] text-slate-500 leading-tight">DDU Repository</div>
            </div>
          </Link>

          <nav className="flex items-center gap-1 sm:gap-2 flex-wrap">
            <NavLink to="/" end className={navLinkClass}>
              Faculty Directory
            </NavLink>
            <NavLink to="/publications" className={navLinkClass}>
              Publications
            </NavLink>
            {isAuthenticated && (
              <NavLink to="/analytics" className={navLinkClass}>
                Analytics
              </NavLink>
            )}
            <NavLink to="/assistant" className={navLinkClass}>
              Assistant
            </NavLink>

            {isAuthenticated && user?.role === "FACULTY" && (
              <NavLink to="/faculty-workspace" className={navLinkClass}>
                Faculty Workspace
              </NavLink>
            )}

            {isAuthenticated &&
              (user?.role === "DEPT_ADMIN" || user?.role === "SUPER_ADMIN") && (
                <NavLink to="/admin" className={navLinkClass}>
                  Admin Workspace
                </NavLink>
              )}

            {!isAuthenticated ? (
              <NavLink
                to="/login"
                className="ml-2 px-3.5 py-1.5 rounded-md text-sm font-medium bg-indigo-600 text-white hover:bg-indigo-700 transition-colors"
              >
                Login
              </NavLink>
            ) : (
              <div className="flex items-center gap-2 ml-2 pl-2 border-l border-slate-200">
                <span className="hidden md:inline text-xs text-slate-500">
                  {user.email} ({user.role})
                </span>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="px-3 py-1.5 rounded-md text-sm font-medium border border-slate-300 text-slate-700 hover:bg-slate-100 transition-colors"
                >
                  Logout
                </button>
              </div>
            )}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <Outlet />
      </main>

      <footer className="bg-white border-t border-slate-200 py-4 text-center text-xs text-slate-500">
        ResearchLens — Dharmsinh Desai University Faculty Research Repository
      </footer>
    </div>
  );
}
