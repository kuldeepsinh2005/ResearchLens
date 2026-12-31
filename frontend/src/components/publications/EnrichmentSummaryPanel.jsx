import { useEffect, useState } from "react";

const FIELD_LABELS = {
  abstract: "Abstract",
  doi: "DOI",
  keywords: "Keywords",
  venue_name: "Venue Name",
  venue_type: "Venue Type",
  publisher: "Publisher",
  publication_date: "Publication Date",
  publication_year: "Publication Year",
  paper_url: "Paper URL",
  source_url: "Source URL",
};

const STATUS_META = {
  UPDATED: {
    label: "Metadata Updated",
    container: "border-emerald-200 bg-emerald-50 text-emerald-900",
    badge: "bg-emerald-600 text-white",
  },
  NO_MISSING_FIELDS: {
    label: "Already Complete",
    container: "border-slate-200 bg-slate-50 text-slate-800",
    badge: "bg-slate-600 text-white",
  },
  NO_MATCH: {
    label: "No High-Confidence Match",
    container: "border-amber-200 bg-amber-50 text-amber-900",
    badge: "bg-amber-600 text-white",
  },
  NO_NEW_FIELDS_FOUND: {
    label: "No Additional Fields Available",
    container: "border-slate-200 bg-slate-50 text-slate-800",
    badge: "bg-slate-600 text-white",
  },
  AMBIGUOUS: {
    label: "Review Required — Ambiguous Match",
    container: "border-rl-amber-border bg-rl-amber-soft text-rl-amber-ink",
    badge: "bg-rl-amber text-white",
  },
  PARTIAL_ERROR: {
    label: "Partial Provider Failure",
    container: "border-amber-200 bg-amber-50 text-amber-900",
    badge: "bg-amber-600 text-white",
  },
  PROVIDER_ERROR: {
    label: "Sources Unavailable",
    container: "border-rose-200 bg-rose-50 text-rose-900",
    badge: "bg-rose-600 text-white",
  },
};

function fieldLabel(name) {
  return FIELD_LABELS[name] || name;
}

function formatPreviewValue(field, val) {
  if (Array.isArray(val)) return val.join(", ");
  if (val === null || val === undefined) return "";
  return String(val);
}

function ReviewCandidateCard({ candidateItem, onApproveFields, approving }) {
  const fillable = candidateItem.fillable_fields || {};
  const fieldKeys = Array.isArray(candidateItem.fields_to_fill)
    ? candidateItem.fields_to_fill
    : Object.keys(fillable);

  const [selected, setSelected] = useState(() => {
    const initial = {};
    for (const k of fieldKeys) initial[k] = true;
    return initial;
  });

  useEffect(() => {
    const initial = {};
    for (const k of fieldKeys) initial[k] = true;
    setSelected(initial);
    // Reset selection only when the candidate payload changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [candidateItem.provider, candidateItem.candidate?.doi, candidateItem.candidate?.source_url]);

  const checkedKeys = fieldKeys.filter((k) => selected[k]);
  const cand = candidateItem.candidate || {};
  const discrepancies = Array.isArray(candidateItem.discrepancies)
    ? candidateItem.discrepancies
    : [];

  const handleApprove = () => {
    if (!onApproveFields || checkedKeys.length === 0) return;
    const approvedFields = {};
    for (const k of checkedKeys) {
      approvedFields[k] = fillable[k];
    }
    onApproveFields(approvedFields, candidateItem.provider);
  };

  return (
    <div className="rounded-md border border-rl-amber-border bg-white p-3 space-y-2.5 text-slate-800">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="px-1.5 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-indigo-700 font-semibold">
          {candidateItem.provider}
        </span>
        <span className="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-700 font-medium">
          {candidateItem.match_tier}
        </span>
        {discrepancies.map((d) => (
          <span
            key={d}
            className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-amber-900 font-semibold"
          >
            {d}
          </span>
        ))}
      </div>

      <div className="text-xs text-slate-700 space-y-0.5">
        {cand.title && (
          <div>
            <strong>Matched title:</strong> {cand.title}
          </div>
        )}
        <div>
          {cand.publication_year && <span>Year: {cand.publication_year}</span>}
          {cand.venue_name && (
            <span>
              {cand.publication_year ? " • " : ""}
              Venue: <strong>{cand.venue_name}</strong>
            </span>
          )}
          {cand.publisher && <span> • Publisher: {cand.publisher}</span>}
        </div>
        {(cand.doi || cand.source_url) && (
          <div className="flex flex-wrap gap-2 text-slate-500">
            {cand.doi && <span>DOI: {cand.doi}</span>}
            {cand.source_url && (
              <a
                href={cand.source_url}
                target="_blank"
                rel="noreferrer"
                className="text-indigo-600 hover:underline"
              >
                View Source Record
              </a>
            )}
          </div>
        )}
      </div>

      <div className="space-y-1.5 border-t border-slate-100 pt-2">
        <div className="text-xs font-semibold text-slate-700">
          Select missing field(s) to approve and apply (existing values will not be overwritten):
        </div>
        {fieldKeys.map((field) => {
          const valStr = formatPreviewValue(field, fillable[field]);
          const isLong = field === "abstract" || valStr.length > 140;
          return (
            <label
              key={field}
              className="flex items-start gap-2 rounded border border-slate-200 bg-slate-50 p-2 cursor-pointer hover:bg-slate-100"
            >
              <input
                type="checkbox"
                checked={Boolean(selected[field])}
                disabled={approving}
                onChange={(e) =>
                  setSelected((prev) => ({ ...prev, [field]: e.target.checked }))
                }
                className="mt-0.5 rounded border-slate-300 text-indigo-600"
              />
              <div className="min-w-0 flex-1 space-y-0.5">
                <span className="font-semibold text-slate-800">{fieldLabel(field)}</span>
                {isLong ? (
                  <p className="text-slate-600 max-h-28 overflow-y-auto whitespace-pre-wrap leading-relaxed">
                    {valStr}
                  </p>
                ) : (
                  <span className="text-slate-600 ml-1.5 break-all">{valStr}</span>
                )}
              </div>
            </label>
          );
        })}
      </div>

      {onApproveFields && (
        <div className="flex flex-wrap items-center justify-end gap-2 pt-1">
          <button
            type="button"
            disabled={approving || checkedKeys.length === 0}
            onClick={handleApprove}
            className="px-3 py-1.5 rounded bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700 disabled:opacity-50"
          >
            {approving
              ? "Applying..."
              : `Approve Selected (${checkedKeys.length})`}
          </button>
        </div>
      )}
    </div>
  );
}

export default function EnrichmentSummaryPanel({
  result,
  onDismiss,
  onApproveFields,
  approving = false,
}) {
  if (!result) return null;

  const meta = STATUS_META[result.status] || {
    label: result.status || "Enrichment Result",
    container: "border-slate-200 bg-slate-50 text-slate-800",
    badge: "bg-slate-600 text-white",
  };

  const updated = Array.isArray(result.updated_fields) ? result.updated_fields : [];
  const fieldSources = result.field_sources || {};
  const preserved = Array.isArray(result.preserved_fields) ? result.preserved_fields : [];
  const notFound = Array.isArray(result.not_found_fields) ? result.not_found_fields : [];
  const skippedAmbiguous = Array.isArray(result.skipped_ambiguous_fields)
    ? result.skipped_ambiguous_fields
    : [];
  const reviewCandidates = Array.isArray(result.review_candidates)
    ? result.review_candidates
    : [];
  const unavailable = Array.isArray(result.unavailable_providers)
    ? result.unavailable_providers
    : [];

  return (
    <div className={`rounded-lg border p-3 text-xs space-y-2.5 ${meta.container}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 flex-wrap">
          <span className={`px-2 py-0.5 rounded font-semibold ${meta.badge}`}>
            {meta.label}
          </span>
          {result.match_info?.summary && (
            <span className="opacity-90">{result.match_info.summary}</span>
          )}
        </div>
        {onDismiss && (
          <button
            type="button"
            disabled={approving}
            onClick={onDismiss}
            className="text-xs font-medium underline hover:opacity-80 disabled:opacity-50"
          >
            {reviewCandidates.length > 0 ? "Skip & Dismiss" : "Dismiss"}
          </button>
        )}
      </div>

      {updated.length > 0 && (
        <div>
          <strong>Discovered &amp; updated:</strong>{" "}
          {updated.map((f, idx) => (
            <span key={f}>
              {idx > 0 ? ", " : ""}
              {fieldLabel(f)}
              {fieldSources[f] ? ` (${fieldSources[f]})` : ""}
            </span>
          ))}
          {result.embedding_sync_triggered && (
            <span className="block mt-0.5 opacity-80">
              Search embedding synchronization scheduled for updated content.
            </span>
          )}
        </div>
      )}

      {preserved.length > 0 && (
        <div>
          <strong>Already present &amp; preserved:</strong>{" "}
          {preserved.map(fieldLabel).join(", ")}
        </div>
      )}

      {notFound.length > 0 && (
        <div>
          <strong>Not found:</strong> {notFound.map(fieldLabel).join(", ")}
        </div>
      )}

      {skippedAmbiguous.length > 0 && (
        <div>
          <strong>Skipped pending approval:</strong>{" "}
          {skippedAmbiguous.map(fieldLabel).join(", ")}
        </div>
      )}

      {reviewCandidates.length > 0 && (
        <div className="space-y-2 pt-1">
          {reviewCandidates.map((candItem, idx) => (
            <ReviewCandidateCard
              key={`${candItem.provider}-${candItem.candidate?.doi || candItem.candidate?.source_url || idx}`}
              candidateItem={candItem}
              onApproveFields={onApproveFields}
              approving={approving}
            />
          ))}
        </div>
      )}

      {unavailable.length > 0 && (
        <div className="text-rose-800">
          <strong>Unavailable sources:</strong>{" "}
          {unavailable
            .map((p) => `${p.provider}: ${p.message || p.outcome}`)
            .join(" • ")}
        </div>
      )}
    </div>
  );
}
