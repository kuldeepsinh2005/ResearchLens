const STATUS_STYLES = {
  MATCH: "bg-emerald-50 text-emerald-700 border-emerald-200",
  DIFFERENT: "bg-amber-50 text-amber-800 border-amber-200",
  UNAVAILABLE: "bg-slate-100 text-slate-600 border-slate-200",
  NOT_COMPARABLE: "bg-rose-50 text-rose-700 border-rose-200",
};

const MATCH_KIND_STYLES = {
  EXACT: "bg-emerald-50 text-emerald-700 border-emerald-200",
  NORMALIZED_EXACT: "bg-emerald-50 text-emerald-700 border-emerald-200",
  BIBLIOGRAPHIC_SIMILARITY: "bg-indigo-50 text-indigo-700 border-indigo-200",
  CONFLICT: "bg-rose-50 text-rose-700 border-rose-200",
  DISCREPANCY: "bg-amber-50 text-amber-800 border-amber-200",
  NO_MATCH: "bg-slate-100 text-slate-700 border-slate-200",
  MISSING_DATA: "bg-slate-100 text-slate-600 border-slate-200",
  UNPARSEABLE: "bg-rose-50 text-rose-700 border-rose-200",
  REDACTED: "bg-slate-100 text-slate-500 border-slate-200",
};

function formatFieldLabel(field) {
  if (field === "publication_year") return "Year";
  if (field === "doi") return "DOI";
  if (field === "title") return "Title";
  if (field === "venue") return "Venue";
  if (field === "authors") return "Authors";
  return field || "Field";
}

function formatComparisonValue(value) {
  if (value === null || value === undefined || value === "") {
    return <span className="italic text-slate-400">Not provided</span>;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      return <span className="italic text-slate-400">Not provided</span>;
    }
    return value.join(", ");
  }
  return String(value);
}

function PublicationHeaderCard({ label, pub, uuid, exists }) {
  const isRedacted = Boolean(pub?.redacted);
  const isMissing = exists === false;

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5 text-xs">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <span className="font-semibold uppercase tracking-wide text-slate-600">{label}</span>
        <div className="flex items-center gap-1.5">
          {isRedacted && (
            <span className="px-1.5 py-0.5 rounded border border-slate-300 bg-slate-200 text-slate-700 font-medium">
              Restricted
            </span>
          )}
          {isMissing && (
            <span className="px-1.5 py-0.5 rounded border border-rose-200 bg-rose-50 text-rose-700 font-medium">
              Deleted / unavailable
            </span>
          )}
        </div>
      </div>

      {isRedacted ? (
        <div className="text-sm font-medium text-slate-600 italic">Restricted publication</div>
      ) : pub ? (
        <>
          <div className="text-sm font-semibold text-slate-900">
            {pub.title || <span className="italic text-slate-400">Untitled</span>}
          </div>
          <div className="text-slate-600 flex flex-wrap gap-x-3 gap-y-0.5">
            <span>DOI: {pub.doi || "—"}</span>
            <span>Year: {pub.publication_year ?? "—"}</span>
            <span>Venue: {pub.venue_name || "—"}</span>
          </div>
          <div className="text-slate-600">
            Authors:{" "}
            {Array.isArray(pub.authors) && pub.authors.length > 0
              ? pub.authors.map((a) => a.author_name).join(", ")
              : "Not provided"}
          </div>
        </>
      ) : (
        <div className="text-sm text-slate-500 italic">Snapshot unavailable</div>
      )}

      {uuid && <div className="font-mono text-[11px] text-slate-400 break-all">{uuid}</div>}
    </div>
  );
}

export default function DuplicateComparisonCard({
  evidenceSnapshot,
  publicationAUuid,
  publicationBUuid,
  publicationAExists,
  publicationBExists,
}) {
  const snap = evidenceSnapshot || {};
  const comparisonRedacted = Boolean(snap.comparison_redacted);
  const comparison = !comparisonRedacted && snap.comparison ? snap.comparison : null;
  const legacyEvidence = !comparisonRedacted && snap.evidence ? snap.evidence : null;
  const discovery = !comparisonRedacted && snap.discovery ? snap.discovery : null;
  const tokens = comparison?.significant_tokens || null;
  const hasTokenDetails =
    tokens &&
    ((tokens.shared && tokens.shared.length > 0) ||
      (tokens.left_only && tokens.left_only.length > 0) ||
      (tokens.right_only && tokens.right_only.length > 0));

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        <PublicationHeaderCard
          label="Publication A"
          pub={snap.publication_a}
          uuid={publicationAUuid || snap.publication_a?.id}
          exists={publicationAExists}
        />
        <PublicationHeaderCard
          label="Publication B"
          pub={snap.publication_b}
          uuid={publicationBUuid || snap.publication_b?.id}
          exists={publicationBExists}
        />
      </div>

      {comparisonRedacted ? (
        <div className="rounded-lg border border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-700">
          {snap.summary ||
            "Comparison details are restricted because one or both publications are not visible to your account."}
        </div>
      ) : (
        <>
          <div className="rounded-lg border border-slate-200 bg-white p-3.5 space-y-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {snap.pair_tier && (
                <span className="px-2 py-0.5 rounded border border-indigo-200 bg-indigo-50 text-indigo-700 font-semibold">
                  {snap.pair_tier}
                </span>
              )}
              {discovery?.origin && (
                <span className="px-2 py-0.5 rounded border border-slate-200 bg-slate-100 text-slate-700 font-medium">
                  Origin: {discovery.origin}
                </span>
              )}
              {discovery?.initiated_by_role && discovery.origin === "REPOSITORY_SCAN" && (
                <span className="text-slate-500">
                  Initiated by: {discovery.initiated_by_role}
                </span>
              )}
            </div>

            {snap.summary && <p className="text-sm text-slate-700">{snap.summary}</p>}

            {Array.isArray(comparison?.matched_rules) && comparison.matched_rules.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-medium text-slate-600">Triggered rules:</span>
                {comparison.matched_rules.map((rule) => (
                  <span
                    key={rule}
                    className="px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 font-mono text-[11px] text-slate-700"
                  >
                    {rule}
                  </span>
                ))}
              </div>
            )}

            {Array.isArray(comparison?.metadata_discrepancies) &&
              comparison.metadata_discrepancies.length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-amber-800">
                  <span className="font-medium">Discrepancies:</span>
                  {comparison.metadata_discrepancies.map((item) => (
                    <span
                      key={item}
                      className="px-1.5 py-0.5 rounded bg-amber-50 border border-amber-200 font-mono text-[11px]"
                    >
                      {item}
                    </span>
                  ))}
                </div>
              )}
          </div>

          {comparison && Array.isArray(comparison.fields) && comparison.fields.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50 text-left text-slate-600">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Field</th>
                    <th className="px-3 py-2 font-semibold">Status</th>
                    <th className="px-3 py-2 font-semibold">Publication A</th>
                    <th className="px-3 py-2 font-semibold">Publication B</th>
                    <th className="px-3 py-2 font-semibold">Detail</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {comparison.fields.map((row) => (
                    <tr key={row.field} className="align-top">
                      <td className="px-3 py-2.5 font-medium text-slate-900 whitespace-nowrap">
                        {formatFieldLabel(row.field)}
                      </td>
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <div className="flex flex-col gap-1 items-start">
                          <span
                            className={`px-2 py-0.5 rounded border font-semibold ${
                              STATUS_STYLES[row.status] ||
                              "bg-slate-100 text-slate-700 border-slate-200"
                            }`}
                          >
                            {row.status}
                          </span>
                          {row.match_kind && (
                            <span
                              className={`px-1.5 py-0.5 rounded border text-[10px] font-medium ${
                                MATCH_KIND_STYLES[row.match_kind] ||
                                "bg-slate-100 text-slate-600 border-slate-200"
                              }`}
                            >
                              {row.match_kind}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-3 py-2.5 text-slate-700 max-w-xs break-words">
                        {formatComparisonValue(row.left_value)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700 max-w-xs break-words">
                        {formatComparisonValue(row.right_value)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-600 min-w-[200px]">
                        <div>{row.detail || "—"}</div>
                        {row.field === "authors" && row.meta && (
                          <div className="mt-1.5 space-y-1 text-[11px] text-slate-500">
                            {Array.isArray(row.meta.matched_exact) &&
                              row.meta.matched_exact.length > 0 && (
                                <div>
                                  Exact matches:{" "}
                                  {row.meta.matched_exact.map((m) => m.left).join(", ")}
                                </div>
                              )}
                            {Array.isArray(row.meta.matched_variant) &&
                              row.meta.matched_variant.length > 0 && (
                                <div>
                                  Variant matches:{" "}
                                  {row.meta.matched_variant
                                    .map((m) => `${m.left} ↔ ${m.right}`)
                                    .join(", ")}
                                </div>
                              )}
                            {Array.isArray(row.meta.left_unmatched) &&
                              row.meta.left_unmatched.length > 0 && (
                                <div>
                                  Pub A only: {row.meta.left_unmatched.join(", ")}
                                </div>
                              )}
                            {Array.isArray(row.meta.right_unmatched) &&
                              row.meta.right_unmatched.length > 0 && (
                                <div>
                                  Pub B only: {row.meta.right_unmatched.join(", ")}
                                </div>
                              )}
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            legacyEvidence && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-2 text-xs text-slate-700">
                <div className="font-semibold text-slate-800">
                  Legacy comparison evidence (field-by-field breakdown not recorded)
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-1">
                  {"doi_match" in legacyEvidence && (
                    <span>DOI match: {legacyEvidence.doi_match}</span>
                  )}
                  {"title_exact" in legacyEvidence && (
                    <span>Exact title: {legacyEvidence.title_exact ? "Yes" : "No"}</span>
                  )}
                  {"venue_match" in legacyEvidence && (
                    <span>Venue match: {legacyEvidence.venue_match}</span>
                  )}
                  {legacyEvidence.year_diff !== null && legacyEvidence.year_diff !== undefined && (
                    <span>Year diff: {legacyEvidence.year_diff}</span>
                  )}
                </div>
                {Array.isArray(legacyEvidence.matched_rules) &&
                  legacyEvidence.matched_rules.length > 0 && (
                    <div>Rules: {legacyEvidence.matched_rules.join(", ")}</div>
                  )}
              </div>
            )
          )}

          {hasTokenDetails && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1.5">
              <div className="font-semibold text-slate-700">Significant Title Tokens</div>
              <div className="flex flex-wrap gap-1.5 items-center">
                <span className="text-slate-500">Shared:</span>
                {(tokens.shared || []).length > 0 ? (
                  tokens.shared.map((tok) => (
                    <span
                      key={`shared-${tok}`}
                      className="px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 font-mono text-[11px]"
                    >
                      {tok}
                    </span>
                  ))
                ) : (
                  <span className="italic text-slate-400">None</span>
                )}
              </div>
              {(tokens.left_only || []).length > 0 && (
                <div className="flex flex-wrap gap-1.5 items-center">
                  <span className="text-slate-500">Pub A only:</span>
                  {tokens.left_only.map((tok) => (
                    <span
                      key={`left-${tok}`}
                      className="px-1.5 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800 font-mono text-[11px]"
                    >
                      {tok}
                    </span>
                  ))}
                </div>
              )}
              {(tokens.right_only || []).length > 0 && (
                <div className="flex flex-wrap gap-1.5 items-center">
                  <span className="text-slate-500">Pub B only:</span>
                  {tokens.right_only.map((tok) => (
                    <span
                      key={`right-${tok}`}
                      className="px-1.5 py-0.5 rounded bg-indigo-50 border border-indigo-200 text-indigo-700 font-mono text-[11px]"
                    >
                      {tok}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
