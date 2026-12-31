export default function AlertBanner({ type = "error", title = "", message, onDismiss }) {
  if (!message && !title) return null;
  const styles =
    type === "success"
      ? "bg-rl-sage-soft border-rl-sage-border border-l-4 border-l-rl-sage text-rl-sage-ink"
      : type === "warning"
      ? "bg-rl-amber-soft border-rl-amber-border border-l-4 border-l-rl-amber text-rl-amber-ink"
      : "bg-rl-crimson-soft border-rl-crimson-border border-l-4 border-l-rl-crimson text-rl-crimson";

  return (
    <div
      role="alert"
      className={`rounded-lg border px-4 py-3 text-sm flex items-start justify-between gap-3 shadow-sm ${styles}`}
    >
      <div className="min-w-0 break-words space-y-0.5 leading-relaxed">
        {title && <div className="font-semibold tracking-tight">{title}</div>}
        {message && <div>{message}</div>}
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-semibold underline underline-offset-2 shrink-0 hover:opacity-80 transition-opacity"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}
