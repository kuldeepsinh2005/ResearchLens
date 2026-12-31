import { useState } from "react";
import { Link } from "react-router-dom";
import { authApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [successMsg, setSuccessMsg] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccessMsg("");
    const cleaned = email.trim();
    if (!cleaned) {
      setError("Please enter your email address.");
      return;
    }

    setSubmitting(true);
    try {
      const res = await authApi.requestPasswordReset(cleaned);
      setSuccessMsg(
        res?.detail ||
          "If an account exists with this email address, password-reset instructions will be sent."
      );
      setEmail("");
    } catch (err) {
      setError(
        err?.status === 429
          ? "Too many password-reset requests. Please wait before trying again."
          : err?.message || "Unable to submit your request right now. Please try again."
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-md mx-auto my-6 sm:my-10 rl-auth-shell">
      <div className="rl-auth-accent" />
      <div className="p-6 sm:p-8 space-y-5">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold text-rl-navy">Reset your password</h1>
          <p className="text-sm text-rl-ink-secondary">
            Enter your registered ResearchLens email address and we will send you password-reset instructions.
          </p>
        </div>

        <AlertBanner type="error" message={error} onDismiss={() => setError("")} />
        <AlertBanner type="success" message={successMsg} onDismiss={() => setSuccessMsg("")} />

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="reset-email" className="block text-xs font-semibold uppercase tracking-wide text-rl-ink-secondary mb-1.5">
              Email address
            </label>
            <input
              id="reset-email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="name@ddu.ac.in"
              disabled={submitting}
              className="w-full rounded-lg border border-rl-border-strong bg-rl-surface px-3.5 py-2.5 text-sm text-rl-ink focus:outline-none focus:ring-2 focus:ring-rl-teal focus:border-rl-teal transition-shadow"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="w-full rounded-lg bg-rl-teal text-white py-2.5 text-sm font-semibold hover:bg-rl-teal-hover disabled:opacity-60 transition-colors shadow-sm"
          >
            {submitting ? "Sending instructions..." : "Send reset link"}
          </button>

          <div className="text-center pt-1">
            <Link
              to="/login"
              className="text-xs font-semibold text-rl-teal hover:text-rl-teal-hover hover:underline underline-offset-2"
            >
              Back to Sign in
            </Link>
          </div>
        </form>
      </div>
    </div>
  );
}
