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
    label: "Skipped — Ambiguous Match",
    container: "border-orange-200 bg-orange-50 text-orange-900",
    badge: "bg-orange-600 text-white",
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

export default function EnrichmentSummaryPanel({ result, onDismiss }) {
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
  const unavailable = Array.isArray(result.unavailable_providers)
    ? result.unavailable_providers
    : [];

  return (
    <div className={`rounded-lg border p-3 text-xs space-y-2 ${meta.container}`}>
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
            onClick={onDismiss}
            className="text-xs font-medium underline hover:opacity-80"
          >
            Dismiss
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
          <strong>Skipped (ambiguous or low confidence):</strong>{" "}
          {skippedAmbiguous.map(fieldLabel).join(", ")}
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
