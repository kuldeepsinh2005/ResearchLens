export default function PaginationControls({ count, page, pageSize = 20, hasNext, hasPrevious, onPageChange }) {
  const totalPages = Math.max(1, Math.ceil((count || 0) / pageSize));
  if (!count || totalPages <= 1) return null;

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 border-t border-rl-border pt-4 mt-4 text-sm rl-tabular">
      <div className="text-rl-ink-muted">
        Page <span className="font-semibold text-rl-navy">{page}</span> of{" "}
        <span className="font-semibold text-rl-navy">{totalPages}</span> ({count} total)
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          disabled={!hasPrevious || page <= 1}
          onClick={() => onPageChange(page - 1)}
          className="px-3.5 py-1.5 rounded-md border border-rl-border-strong bg-rl-surface text-rl-ink font-medium disabled:opacity-45 disabled:cursor-not-allowed hover:bg-rl-surface-muted transition-colors"
        >
          Previous
        </button>
        <button
          type="button"
          disabled={!hasNext || page >= totalPages}
          onClick={() => onPageChange(page + 1)}
          className="px-3.5 py-1.5 rounded-md border border-rl-border-strong bg-rl-surface text-rl-ink font-medium disabled:opacity-45 disabled:cursor-not-allowed hover:bg-rl-surface-muted transition-colors"
        >
          Next
        </button>
      </div>
    </div>
  );
}
