import { Link, NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";

function navLinkClass({ isActive }) {
  return `px-3 py-1.5 rounded-md text-sm font-medium transition-colors whitespace-nowrap ${
    isActive
      ? "bg-rl-teal text-white shadow-sm"
      : "text-[#D4DDE8] hover:text-white hover:bg-rl-navy-soft"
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
    <div className="min-h-screen flex flex-col bg-rl-canvas text-rl-ink">
      <header className="rl-masthead sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3 min-h-[4.25rem] flex flex-wrap items-center justify-between gap-3">
          <Link to="/" className="flex items-center gap-3 shrink-0 group focus-visible:outline-white">
            <div className="w-9 h-9 rounded-lg bg-rl-teal text-white flex items-center justify-center font-display font-bold text-base tracking-tight border border-white/15 shadow-sm group-hover:bg-rl-teal-hover transition-colors">
              RL
            </div>
            <div>
              <div className="font-display font-bold text-white text-lg leading-tight tracking-tight">
                ResearchLens
              </div>
              <div className="text-[11px] text-[#A9B8C9] leading-tight tracking-wide">
                DDU Repository
              </div>
            </div>
          </Link>

          <nav className="flex items-center gap-1 sm:gap-1.5 flex-wrap">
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
                className="ml-1 sm:ml-2 px-4 py-1.5 rounded-md text-sm font-semibold bg-[#E6CE9B] text-rl-navy hover:bg-[#F0DCAC] transition-colors shadow-sm"
              >
                Login
              </NavLink>
            ) : (
              <div className="flex items-center gap-2 ml-1 sm:ml-2 pl-2.5 border-l border-white/15">
                <span className="hidden lg:inline text-xs text-[#C7D2DF] max-w-[240px] truncate">
                  {user.email} ({user.role})
                </span>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="px-3 py-1.5 rounded-md text-sm font-medium border border-white/25 text-[#E8EEF5] hover:bg-rl-navy-soft hover:text-white transition-colors"
                >
                  Logout
                </button>
              </div>
            )}
          </nav>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 min-w-0">
        <Outlet />
      </main>

      <footer className="bg-rl-navy text-[#B9C5D4] border-t border-white/10 py-5 px-4 text-center text-xs tracking-wide">
        <span className="font-display text-[#EAE4D7] font-semibold">ResearchLens</span>
        <span className="mx-2 text-[#647890]">|</span>
        Dharmsinh Desai University Faculty Research Repository
      </footer>
    </div>
  );
}
