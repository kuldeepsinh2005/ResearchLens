export default function PaginationControls({ count, page, pageSize = 20, hasNext, hasPrevious, onPageChange }) {
  const totalPages = Math.max(1, Math.ceil((count || 0) / pageSize));
  if (!count || totalPages <= 1) return null;

  return (
    <div className="flex items-center justify-between border-t border-slate-200 pt-4 mt-4 text-sm">
      <div className="text-slate-600">
        Page <span className="font-medium text-slate-900">{page}</span> of{" "}
        <span className="font-medium text-slate-900">{totalPages}</span> ({count} total)
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          disabled={!hasPrevious || page <= 1}
          onClick={() => onPageChange(page - 1)}
          className="px-3 py-1.5 rounded-md border border-slate-300 bg-white text-slate-700 disabled:opacity-50 disabled:cursor-not-allowed hover:bg-slate-50"
        >
          Previous
        </button>
        <button
          type="button"
          disabled={!hasNext || page >= totalPages}
          onClick={() => onPageChange(page + 1)}
          className="px-3 py-1.5 rounded-md border border-slate-300 bg-white text-slate-700 disabled:opacity-50 disabled:cursor-not-allowed hover:bg-slate-50"
        >
          Next
        </button>
      </div>
    </div>
  );
}
