import { useState } from "react";
import { Link } from "react-router-dom";
import {
  buildClarificationFollowUp,
  extractTableSpec,
  formatExplainRow,
  formatMetricValue,
  getAuthorBadge,
  getClarificationCandidateLabel,
  getDomainStateLabel,
  getSafeExternalUrl,
  getSafeInternalPath,
  shouldOfferLegacyFallback,
  tokenizeInlineCitations,
} from "../../utils/assistantV2.js";

const V2_STATUS_STYLES = {
  ok: "bg-emerald-50 text-emerald-700 border-emerald-200",
  partial_data: "bg-amber-50 text-amber-800 border-amber-200",
  empty: "bg-slate-100 text-slate-700 border-slate-300",
  clarification_required: "bg-amber-50 text-amber-800 border-amber-200",
  unsupported: "bg-slate-100 text-slate-700 border-slate-300",
  restricted: "bg-rose-50 text-rose-700 border-rose-200",
  failed: "bg-rose-50 text-rose-700 border-rose-200",
  service_unavailable: "bg-rose-50 text-rose-700 border-rose-200",
};

const VERIFICATION_STYLES = {
  verified: "bg-emerald-50 text-emerald-700 border-emerald-200",
  partially_verified: "bg-amber-50 text-amber-800 border-amber-200",
  fallback_deterministic: "bg-rl-info-soft text-rl-info border-rl-info-border",
  not_applicable: "bg-slate-100 text-slate-600 border-slate-200",
};

const VERIFICATION_LABELS = {
  verified: "Verified against evidence",
  partially_verified: "Partially verified",
  fallback_deterministic: "Deterministic evidence summary",
  not_applicable: "No prose synthesis",
};

const BADGE_TONES = {
  amber: "bg-amber-50 text-amber-800 border-amber-200",
  emerald: "bg-emerald-50 text-emerald-700 border-emerald-200",
  slate: "bg-slate-100 text-slate-700 border-slate-200",
};

function renderAnswerTokens(answer, citations) {
  const tokens = tokenizeInlineCitations(answer, citations);
  return tokens.map((tok, idx) => {
    if (tok.type !== "citation") {
      return <span key={idx}>{tok.value}</span>;
    }
    const safeInternal = getSafeInternalPath(tok.citation?.internal_path);
    const title = tok.citation?.label || tok.citation?.entity_name || tok.value;
    if (safeInternal) {
      return (
        <Link
          key={idx}
          to={safeInternal}
          title={title}
          className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-indigo-50 text-indigo-700 font-mono text-[11px] font-semibold hover:bg-indigo-100"
        >
          {tok.value}
        </Link>
      );
    }
    return (
      <span
        key={idx}
        title={title}
        className="inline-flex items-center px-1.5 py-0.5 mx-0.5 rounded bg-slate-100 text-slate-700 font-mono text-[11px] font-semibold"
      >
        {tok.value}
      </span>
    );
  });
}

function renderCellValue(key, value, row) {
  if (key === "citation_tag" && value) {
    return <span className="font-mono font-semibold text-indigo-700">[{value}]</span>;
  }
  const bare = key.includes(".") ? key.split(".")[1] : key;
  if (["paper_url", "source_url", "official_profile_url", "scholar_profile_url"].includes(bare)) {
    const safeUrl = getSafeExternalUrl(value);
    if (!safeUrl) return "—";
    return (
      <a
        href={safeUrl}
        target="_blank"
        rel="noopener noreferrer"
        className="text-indigo-700 hover:underline break-all"
      >
        Link
      </a>
    );
  }
  if (bare === "author_type") {
    const badge = getAuthorBadge(row);
    if (badge) {
      return (
        <span className={`inline-flex px-1.5 py-0.5 rounded border text-[11px] ${BADGE_TONES[badge.tone]}`}>
          {badge.label}
        </span>
      );
    }
  }
  if (bare === "hop_distance") {
    if (value === 2) return "2-hop (approved only)";
    if (value === 1) return "1-hop";
  }
  return formatMetricValue(value);
}

export default function AssistantV2ResponseCard({
  question,
  response,
  onTryLegacyV1,
  onSelectClarification,
  submitting,
}) {
  const [showEvidence, setShowEvidence] = useState(false);
  const [showTrace, setShowTrace] = useState(false);

  const statusKey = response?.status || "failed";
  const statusClass = V2_STATUS_STYLES[statusKey] || V2_STATUS_STYLES.failed;
  const verStatus = response?.verification_status || "not_applicable";
  const verClass = VERIFICATION_STYLES[verStatus] || VERIFICATION_STYLES.not_applicable;
  const domainLabel = getDomainStateLabel(response?.domain_state);

  const citations = Array.isArray(response?.citations) ? response.citations : [];
  const evidence = response?.evidence && typeof response.evidence === "object" ? response.evidence : null;
  const flags = evidence?.flags && typeof evidence.flags === "object" ? evidence.flags : {};
  const warnings = Array.isArray(response?.warnings) ? response.warnings : [];
  const verIssues = Array.isArray(response?.verification_issues) ? response.verification_issues : [];
  const suggestions = Array.isArray(response?.suggestions) ? response.suggestions : [];
  const safeTrace = Array.isArray(response?.safe_trace) ? response.safe_trace : [];
  const clarification = response?.clarification && typeof response.clarification === "object"
    ? response.clarification
    : null;

  const offerLegacy = shouldOfferLegacyFallback(response);
  const tableSpec = extractTableSpec(evidence);
  const hasEvidenceDetails = Boolean(
    evidence &&
      (evidence.is_explain_result ||
        evidence.comparison ||
        evidence.result_type === "AggregateResult" ||
        evidence.result_type === "ScalarResult" ||
        tableSpec.rows.length > 0)
  );

  const notices = [];
  if (flags.total_count_is_lower_bound) {
    notices.push("Totals shown are lower bounds (at least N), not exact totals.");
  }
  if (flags.scan_incomplete) {
    notices.push("Scan was incomplete due to runtime bounds.");
  }
  if (flags.shared_pub_ids_capped) {
    notices.push("Shared publication lists are a capped sample, not a complete list.");
  }
  if (flags.intermediate_partner_budget_exceeded) {
    notices.push("Intermediate co-author partner budget was exceeded.");
  }
  if (flags.hop2_skipped_incomplete_hop1_exclusion) {
    notices.push("2-hop expansion was skipped because hop-1 exclusion was incomplete.");
  }
  if (flags.is_ambiguous_faculty_match) {
    notices.push("One or more ambiguous author matches are unconfirmed and redacted.");
  }
  if (flags.partial_lexical) {
    notices.push("Relaxed lexical matching fallback was used.");
  }
  if (flags.missing_research_interests > 0) {
    notices.push(
      `${flags.missing_research_interests} faculty profile(s) lack listed research interests (not proof of no expertise).`
    );
  }
  if (flags.publication_date_completeness && flags.publication_date_completeness.total > 0) {
    const pd = flags.publication_date_completeness;
    notices.push(
      `Exact publication dates recorded in ResearchLens for ${pd.available ?? 0}/${pd.total} matching publication(s).`
    );
  }
  if (evidence?.evidence_truncated) {
    const omitted = evidence.omitted_row_count ?? 0;
    notices.push(
      omitted > 0
        ? `Evidence truncated (${omitted} row(s) omitted); not a complete list.`
        : "Result set is limited upstream (all returned row(s) shown); not a complete list."
    );
  }

  return (
    <div className="rl-card border-l-4 border-l-rl-teal p-5 sm:p-6 space-y-4 min-w-0">
      <div>
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">Question</div>
        <div className="text-slate-900 font-medium mt-0.5">{question}</div>
      </div>

      <div className="border-t border-slate-100 pt-3 space-y-2">
        <div className="flex items-center gap-2 flex-wrap">
          <span className={`text-xs font-medium px-2 py-0.5 rounded-full border ${statusClass}`}>
            {statusKey.replaceAll("_", " ")}
          </span>
          <span className={`text-xs font-medium px-2 py-0.5 rounded-full border ${verClass}`}>
            {VERIFICATION_LABELS[verStatus] || verStatus}
          </span>
          {domainLabel && (
            <span className="text-xs text-slate-500">Domain: {domainLabel}</span>
          )}
          {response?.execution_mode && (
            <span className="text-xs text-slate-400">Mode: {response.execution_mode}</span>
          )}
        </div>

        <p className="text-sm text-slate-800 whitespace-pre-wrap leading-relaxed">
          {renderAnswerTokens(response?.answer || response?.interpreted_as || "No response text returned.", citations)}
        </p>

        {offerLegacy && (
          <div className="pt-1 flex items-center gap-2 flex-wrap">
            <button
              type="button"
              onClick={() => onTryLegacyV1?.(question)}
              disabled={submitting}
              className="text-xs font-medium px-3 py-1.5 rounded-md border border-indigo-300 bg-indigo-50 text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
            >
              Try legacy v1
            </button>
            <span className="text-xs text-slate-500">
              Switches to legacy v1 with your question pre-filled (does not auto-submit).
            </span>
          </div>
        )}
      </div>

      {clarification && Array.isArray(clarification.candidates) && clarification.candidates.length > 0 && (
        <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3 space-y-2">
          <div className="text-xs font-semibold text-amber-900 uppercase tracking-wide">
            Clarification needed
          </div>
          {clarification.message && (
            <p className="text-xs text-amber-900">{clarification.message}</p>
          )}
          <div className="flex flex-wrap gap-2">
            {clarification.candidates.map((cand, idx) => {
              const label = getClarificationCandidateLabel(cand);
              const followUp = buildClarificationFollowUp(question, cand);
              if (!label || !followUp) return null;
              return (
                <button
                  key={cand.id || idx}
                  type="button"
                  disabled={submitting}
                  onClick={() => onSelectClarification?.(followUp)}
                  className="text-xs px-2.5 py-1.5 rounded-md bg-white border border-amber-300 text-amber-900 hover:bg-amber-100 disabled:opacity-50"
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {notices.length > 0 && (
        <div className="rounded-md bg-rl-info-soft border border-rl-info-border px-3 py-2 text-xs text-rl-info space-y-1">
          <div className="font-semibold uppercase tracking-wide text-[11px] text-rl-info">
            Completeness & Scope Notices
          </div>
          {notices.map((n, i) => (
            <div key={i}>• {n}</div>
          ))}
        </div>
      )}

      {verIssues.length > 0 && (
        <div className="rounded-md bg-amber-50 border border-amber-200 px-3 py-2 text-xs text-amber-900 space-y-1">
          <div className="font-semibold uppercase tracking-wide text-[11px] text-amber-800">
            Verification Notes
          </div>
          {verIssues.map((iss, i) => (
            <div key={i}>
              • [{iss.severity}] {iss.message}
            </div>
          ))}
        </div>
      )}

      {citations.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
            Factual Citations
          </div>
          <ul className="space-y-1.5">
            {citations.map((c) => {
              const safeInternal = getSafeInternalPath(c.internal_path);
              const safeExternal = Array.isArray(c.external_urls)
                ? c.external_urls.map(getSafeExternalUrl).filter(Boolean)
                : [];
              return (
                <li
                  key={c.tag}
                  className="text-xs flex items-start gap-2 rounded-md border border-slate-200 bg-slate-50 px-3 py-2"
                >
                  <span className="font-mono font-semibold text-indigo-700 shrink-0">
                    [{c.tag}]
                  </span>
                  <div className="min-w-0 space-y-0.5">
                    <div>
                      {safeInternal ? (
                        <Link to={safeInternal} className="text-indigo-700 hover:underline font-medium">
                          {c.label}
                        </Link>
                      ) : (
                        <span className="font-medium text-slate-800">{c.label}</span>
                      )}
                      <span className="text-slate-400 ml-1.5">({c.entity_name})</span>
                    </div>
                    {safeExternal.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {safeExternal.map((u, uIdx) => (
                          <a
                            key={uIdx}
                            href={u}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="text-[11px] text-indigo-600 hover:underline"
                          >
                            External link {safeExternal.length > 1 ? uIdx + 1 : ""}
                          </a>
                        ))}
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      {hasEvidenceDetails && (
        <div className="border-t border-slate-100 pt-2">
          <button
            type="button"
            onClick={() => setShowEvidence((v) => !v)}
            className="text-xs font-medium text-indigo-700 hover:underline"
          >
            {showEvidence ? "Hide structured evidence" : "Show structured evidence"}
          </button>

          {showEvidence && (
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-3 text-xs">
              {evidence.is_explain_result ? (
                <div className="space-y-2">
                  {evidence.items.map((row, idx) => {
                    const ex = formatExplainRow(row);
                    return (
                      <div key={idx} className="rounded border border-slate-200 bg-white p-2.5 space-y-1">
                        <div className="font-semibold text-slate-700 uppercase tracking-wide text-[11px]">
                          {ex.target}
                        </div>
                        <div className="text-slate-800">{ex.summary}</div>
                        {ex.details.length > 0 && (
                          <ul className="list-disc list-inside text-slate-600 space-y-0.5">
                            {ex.details.map((d, dIdx) => (
                              <li key={dIdx}>{d}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : evidence.comparison ? (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  <div className="rounded border border-slate-200 bg-white p-2">
                    <div className="text-slate-500">Left</div>
                    <div className="font-semibold text-slate-900">{formatMetricValue(evidence.comparison.left)}</div>
                  </div>
                  <div className="rounded border border-slate-200 bg-white p-2">
                    <div className="text-slate-500">Right</div>
                    <div className="font-semibold text-slate-900">{formatMetricValue(evidence.comparison.right)}</div>
                  </div>
                  <div className="rounded border border-slate-200 bg-white p-2">
                    <div className="text-slate-500">{evidence.comparison.mode || "Result"}</div>
                    <div className="font-semibold text-slate-900">
                      {evidence.comparison.mode === "side_by_side"
                        ? "Side by side"
                        : formatMetricValue(evidence.comparison.value)}
                    </div>
                  </div>
                </div>
              ) : evidence.result_type === "AggregateResult" || evidence.result_type === "ScalarResult" ? (
                <div className="rounded border border-slate-200 bg-white p-2.5 flex flex-wrap items-center gap-3">
                  <div>
                    <span className="text-slate-500">Value: </span>
                    <strong className="text-slate-900">
                      {flags.total_count_is_lower_bound && evidence.scalar_value !== "N/A"
                        ? `at least ${formatMetricValue(evidence.scalar_value)}`
                        : formatMetricValue(evidence.scalar_value)}
                    </strong>
                  </div>
                  {(evidence.count_unit || evidence.metric_unit) && (
                    <span className="text-slate-500">
                      Unit: {evidence.count_unit || evidence.metric_unit}
                    </span>
                  )}
                  {evidence.association_scope && (
                    <span className="text-slate-500">Scope: {evidence.association_scope}</span>
                  )}
                </div>
              ) : tableSpec.rows.length > 0 ? (
                <div className="overflow-x-auto">
                  <table className="min-w-full border border-slate-200 bg-white rounded text-left">
                    <thead className="bg-slate-100 text-slate-600">
                      <tr>
                        {tableSpec.columns.map((col) => (
                          <th key={col.key} className="px-2.5 py-1.5 font-semibold border-b border-slate-200">
                            {col.label}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {tableSpec.rows.map((row, rIdx) => {
                        const rowBadge = getAuthorBadge(row);
                        return (
                          <tr key={rIdx} className="border-b border-slate-100 last:border-b-0">
                            {tableSpec.columns.map((col) => (
                              <td key={col.key} className="px-2.5 py-1.5 text-slate-800 align-top">
                                {renderCellValue(col.key, row[col.key], row)}
                                {col.key === tableSpec.columns[0].key &&
                                  rowBadge &&
                                  !tableSpec.columns.some((c) => c.key.endsWith("author_type")) && (
                                    <span className={`ml-1.5 inline-flex px-1.5 py-0.5 rounded border text-[10px] ${BADGE_TONES[rowBadge.tone]}`}>
                                      {rowBadge.label}
                                    </span>
                                  )}
                              </td>
                            ))}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          )}
        </div>
      )}

      {suggestions.length > 0 && (
        <div className="space-y-2 border-t border-slate-100 pt-3">
          <div className="text-xs font-semibold text-rl-info uppercase tracking-wide">
            Optional semantic suggestions — not factual evidence
          </div>
          <p className="text-xs text-slate-500">
            These suggestions are excluded from factual citations and counts.
            {flags.threshold_uncalibrated
              ? " Similarity thresholds are currently uncalibrated."
              : ""}
          </p>
          <ul className="space-y-1.5">
            {suggestions.map((sug, sIdx) => {
              const title =
                sug["Publication.title"] ||
                sug.title ||
                sug["FacultyProfile.full_name"] ||
                sug.full_name ||
                sug.label ||
                "Suggested record";
              const isFacultySug = Boolean(sug["FacultyProfile.full_name"] || sug.full_name);
              const sugYear = sug["Publication.publication_year"] ?? sug.publication_year;
              const safeUrl = getSafeExternalUrl(
                sug["Publication.paper_url"] ||
                  sug.paper_url ||
                  sug["Publication.source_url"] ||
                  sug.source_url
              );
              const safeLink =
                sug.id && /^[0-9a-fA-F-]{36}$/.test(sug.id)
                  ? getSafeInternalPath(`/${isFacultySug ? "faculty" : "publications"}/${sug.id}`)
                  : null;
              return (
                <li
                  key={sug.id || sIdx}
                  className="text-xs rounded-md border border-rl-info-border bg-rl-info-soft/70 px-3 py-2 flex items-center justify-between gap-2"
                >
                  <div>
                    {safeLink ? (
                      <Link to={safeLink} className="text-indigo-700 hover:underline font-medium">
                        {title}
                      </Link>
                    ) : (
                      <span className="font-medium text-slate-800">{title}</span>
                    )}
                    {sugYear && <span className="text-slate-500 ml-1">({sugYear})</span>}
                  </div>
                  {safeUrl ? (
                    <a
                      href={safeUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-[11px] text-indigo-600 hover:underline shrink-0"
                    >
                      Source
                    </a>
                  ) : (
                    <span className="text-[11px] text-rl-info shrink-0">Optional</span>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      )}

      {warnings.length > 0 && (
        <div className="rounded-md bg-amber-50 border border-amber-200 px-3 py-2 text-xs text-amber-800 space-y-1">
          {warnings.map((w, wIdx) => (
            <div key={wIdx}>• {w}</div>
          ))}
        </div>
      )}

      {safeTrace.length > 0 && (
        <div className="border-t border-slate-100 pt-2">
          <button
            type="button"
            onClick={() => setShowTrace((v) => !v)}
            className="text-xs text-slate-500 hover:text-slate-800 hover:underline"
          >
            {showTrace ? "Hide execution trace" : `Show execution trace (${safeTrace.length} steps)`}
          </button>
          {showTrace && (
            <div className="mt-2 overflow-x-auto">
              <table className="min-w-full text-[11px] border border-slate-200 bg-slate-50 rounded text-left">
                <thead className="text-slate-600 bg-slate-100">
                  <tr>
                    <th className="px-2 py-1 border-b border-slate-200">Step</th>
                    <th className="px-2 py-1 border-b border-slate-200">Operation</th>
                    <th className="px-2 py-1 border-b border-slate-200">Status</th>
                    <th className="px-2 py-1 border-b border-slate-200">Rows</th>
                    <th className="px-2 py-1 border-b border-slate-200">Summary</th>
                  </tr>
                </thead>
                <tbody>
                  {safeTrace.map((t, tIdx) => (
                    <tr key={tIdx} className="border-b border-slate-100 last:border-b-0">
                      <td className="px-2 py-1">{t.step}</td>
                      <td className="px-2 py-1 font-mono">{t.operation}</td>
                      <td className="px-2 py-1">{t.status}</td>
                      <td className="px-2 py-1">{t.row_count ?? "—"}</td>
                      <td className="px-2 py-1 text-slate-600">{t.summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
