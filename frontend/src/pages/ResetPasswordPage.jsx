import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { authApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";

export default function ResetPasswordPage() {
  const [searchParams] = useSearchParams();
  const uid = searchParams.get("uid") || "";
  const token = searchParams.get("token") || "";

  const [checking, setChecking] = useState(true);
  const [tokenValid, setTokenValid] = useState(false);
  const [tokenError, setTokenError] = useState("");

  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState("");
  const [successMsg, setSuccessMsg] = useState("");

  useEffect(() => {
    let active = true;
    if (!uid || !token) {
      setTokenValid(false);
      setTokenError("This password-reset link is invalid or incomplete.");
      setChecking(false);
      return undefined;
    }

    setChecking(true);
    setTokenError("");
    authApi
      .validatePasswordReset(uid, token)
      .then(() => {
        if (active) setTokenValid(true);
      })
      .catch(() => {
        if (active) {
          setTokenValid(false);
          setTokenError("This password-reset link is invalid, expired, or has already been used.");
        }
      })
      .finally(() => {
        if (active) setChecking(false);
      });

    return () => {
      active = false;
    };
  }, [uid, token]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setFormError("");
    if (!newPassword || !confirmPassword) {
      setFormError("Please enter and confirm your new password.");
      return;
    }
    if (newPassword !== confirmPassword) {
      setFormError("Passwords do not match.");
      return;
    }

    setSubmitting(true);
    try {
      const res = await authApi.confirmPasswordReset({
        uid,
        token,
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      setSuccessMsg(
        res?.detail || "Your password has been reset successfully. You can now sign in."
      );
      setTokenValid(false);
      setNewPassword("");
      setConfirmPassword("");
    } catch (err) {
      const data = err?.data;
      if (data && typeof data === "object") {
        if (Array.isArray(data.new_password) && data.new_password.length > 0) {
          setFormError(data.new_password.join(" "));
        } else if (Array.isArray(data.confirm_password) && data.confirm_password.length > 0) {
          setFormError(data.confirm_password.join(" "));
        } else if (typeof data.detail === "string") {
          setFormError(data.detail);
        } else {
          setFormError("Unable to reset password. Please check your input or request a new link.");
        }
      } else {
        setFormError(err?.message || "Unable to reset password. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-md mx-auto my-6 sm:my-10 rl-auth-shell">
      <div className="rl-auth-accent" />
      <div className="p-6 sm:p-8 space-y-5">
        <div className="space-y-1.5">
          <h1 className="text-2xl font-bold text-rl-navy">Set a new password</h1>
          <p className="text-sm text-rl-ink-secondary">
            Choose a strong password for your ResearchLens account.
          </p>
        </div>

        {checking && (
          <p className="text-sm text-rl-ink-muted">Validating your password-reset link...</p>
        )}

        {!checking && successMsg && (
          <div className="space-y-4">
            <AlertBanner type="success" message={successMsg} />
            <div className="text-center">
              <Link
                to="/login"
                className="inline-block rounded-lg bg-rl-teal text-white px-5 py-2.5 text-sm font-semibold hover:bg-rl-teal-hover transition-colors shadow-sm"
              >
                Sign in with new password
              </Link>
            </div>
          </div>
        )}

        {!checking && !successMsg && !tokenValid && (
          <div className="space-y-4">
            <AlertBanner type="error" message={tokenError} />
            <div className="flex items-center justify-center gap-4 text-xs font-semibold">
              <Link to="/forgot-password" className="text-rl-teal hover:underline underline-offset-2">
                Request a new reset link
              </Link>
              <Link to="/login" className="text-rl-ink-secondary hover:underline underline-offset-2">
                Back to Sign in
              </Link>
            </div>
          </div>
        )}

        {!checking && !successMsg && tokenValid && (
          <form onSubmit={handleSubmit} className="space-y-4">
            <AlertBanner type="error" message={formError} onDismiss={() => setFormError("")} />

            <div>
              <label htmlFor="new-password" className="block text-xs font-semibold uppercase tracking-wide text-rl-ink-secondary mb-1.5">
                New password
              </label>
              <input
                id="new-password"
                type="password"
                required
                autoComplete="new-password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                disabled={submitting}
                className="w-full rounded-lg border border-rl-border-strong bg-rl-surface px-3.5 py-2.5 text-sm text-rl-ink focus:outline-none focus:ring-2 focus:ring-rl-teal focus:border-rl-teal transition-shadow"
              />
            </div>

            <div>
              <label htmlFor="confirm-password" className="block text-xs font-semibold uppercase tracking-wide text-rl-ink-secondary mb-1.5">
                Confirm new password
              </label>
              <input
                id="confirm-password"
                type="password"
                required
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                disabled={submitting}
                className="w-full rounded-lg border border-rl-border-strong bg-rl-surface px-3.5 py-2.5 text-sm text-rl-ink focus:outline-none focus:ring-2 focus:ring-rl-teal focus:border-rl-teal transition-shadow"
              />
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="w-full rounded-lg bg-rl-teal text-white py-2.5 text-sm font-semibold hover:bg-rl-teal-hover disabled:opacity-60 transition-colors shadow-sm"
            >
              {submitting ? "Updating password..." : "Reset password"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
