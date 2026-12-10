export default function AlertBanner({ type = "error", message, onDismiss }) {
  if (!message) return null;
  const styles =
    type === "success"
      ? "bg-emerald-50 border-emerald-200 text-emerald-800"
      : type === "warning"
      ? "bg-amber-50 border-amber-200 text-amber-800"
      : "bg-rose-50 border-rose-200 text-rose-800";

  return (
    <div className={`rounded-lg border px-4 py-3 text-sm flex items-start justify-between gap-3 ${styles}`}>
      <span>{message}</span>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-xs font-semibold underline shrink-0"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}
