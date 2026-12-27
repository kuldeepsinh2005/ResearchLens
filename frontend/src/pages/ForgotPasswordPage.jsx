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
    <div className="max-w-md mx-auto bg-white rounded-xl border border-slate-200 p-6 sm:p-8 shadow-sm space-y-5">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Reset your password</h1>
        <p className="text-sm text-slate-600 mt-1">
          Enter your registered ResearchLens email address and we will send you password-reset instructions.
        </p>
      </div>

      <AlertBanner type="error" message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={successMsg} onDismiss={() => setSuccessMsg("")} />

      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label htmlFor="reset-email" className="block text-sm font-medium text-slate-700 mb-1">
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
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </div>

        <button
          type="submit"
          disabled={submitting}
          className="w-full rounded-lg bg-indigo-600 text-white py-2.5 text-sm font-medium hover:bg-indigo-700 disabled:opacity-60"
        >
          {submitting ? "Sending instructions..." : "Send reset link"}
        </button>

        <div className="text-center">
          <Link
            to="/login"
            className="text-xs font-medium text-indigo-600 hover:text-indigo-700 hover:underline"
          >
            Back to Sign in
          </Link>
        </div>
      </form>
    </div>
  );
}
