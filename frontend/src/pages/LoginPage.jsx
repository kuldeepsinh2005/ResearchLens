import { useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import AlertBanner from "../components/AlertBanner.jsx";
import { useAuth } from "../context/AuthContext.jsx";

function getRedirectPath(role) {
  if (role === "FACULTY") return "/faculty-workspace";
  if (role === "DEPT_ADMIN" || role === "SUPER_ADMIN") return "/admin";
  return "/";
}

export default function LoginPage() {
  const { user, isAuthenticated, login } = useAuth();
  const navigate = useNavigate();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  if (isAuthenticated && user) {
    return <Navigate to={getRedirectPath(user.role)} replace />;
  }

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    if (!email.trim() || !password) {
      setError("Please enter both email and password.");
      return;
    }

    setSubmitting(true);
    try {
      const me = await login(email.trim(), password);
      navigate(getRedirectPath(me?.role), { replace: true });
    } catch (err) {
      setError(err.message || "Invalid email or password.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-md mx-auto my-6 sm:my-10 rl-auth-shell">
      <div className="rl-auth-accent" />
      <div className="p-6 sm:p-8 space-y-5">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold text-rl-navy">Sign in to ResearchLens</h1>
          <p className="text-sm text-rl-ink-secondary">
            Use your institutional ResearchLens email and password.
          </p>
        </div>

        <AlertBanner message={error} onDismiss={() => setError("")} />

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-rl-ink-secondary mb-1.5">
              Email address
            </label>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@ddu.ac.in"
              className="w-full rounded-lg border border-rl-border-strong bg-rl-surface px-3.5 py-2.5 text-sm text-rl-ink focus:outline-none focus:ring-2 focus:ring-rl-teal focus:border-rl-teal transition-shadow"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase tracking-wide text-rl-ink-secondary mb-1.5">
              Password
            </label>
            <input
              type="password"
              required
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-rl-border-strong bg-rl-surface px-3.5 py-2.5 text-sm text-rl-ink focus:outline-none focus:ring-2 focus:ring-rl-teal focus:border-rl-teal transition-shadow"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-lg bg-rl-teal text-white py-2.5 text-sm font-semibold hover:bg-rl-teal-hover disabled:opacity-60 transition-colors shadow-sm"
          >
            {submitting ? "Signing in..." : "Sign in"}
          </button>

          <div className="text-center pt-1">
            <Link
              to="/forgot-password"
              className="text-xs font-semibold text-rl-teal hover:text-rl-teal-hover hover:underline underline-offset-2"
            >
              Forgot Password?
            </Link>
          </div>
        </form>
      </div>
    </div>
  );
}
