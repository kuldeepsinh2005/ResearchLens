import { useCallback, useEffect, useRef, useState } from "react";
import { duplicateDecisionsApi, facultyApi, publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";
import PaginationControls from "../PaginationControls.jsx";
import DuplicateComparisonCard from "../duplicates/DuplicateComparisonCard.jsx";

const WORKFLOW_STATUS_OPTIONS = [
  { value: "", label: "All Workflow States" },
  { value: "PENDING", label: "Pending" },
  { value: "DEFERRED", label: "Deferred" },
  { value: "RESOLVED", label: "Resolved" },
];

const DECISION_OPTIONS = [
  { value: "", label: "All Decisions" },
  { value: "NEEDS_REVIEW", label: "Needs Review" },
  { value: "REOPENED", label: "Reopened" },
  { value: "DEFERRED", label: "Deferred" },
  { value: "CONFIRMED_DISTINCT", label: "Confirmed Distinct" },
  { value: "CONFIRMED_DUPLICATE", label: "Confirmed Duplicate" },
  { value: "SUPERSEDED", label: "Superseded" },
];

const EMPTY_PAGE = { count: 0, results: [], next: null, previous: null };

function normalizePage(res) {
  return {
    count: typeof res?.count === "number" ? res.count : 0,
    results: Array.isArray(res?.results) ? res.results : [],
    next: res?.next || null,
    previous: res?.previous || null,
  };
}

function DecisionBadge({ decision }) {
  const styles = {
    NEEDS_REVIEW: "bg-amber-50 text-amber-800 border-amber-200",
    REOPENED: "bg-indigo-50 text-indigo-700 border-indigo-200",
    DEFERRED: "bg-slate-100 text-slate-700 border-slate-300",
    CONFIRMED_DISTINCT: "bg-emerald-50 text-emerald-700 border-emerald-200",
    CONFIRMED_DUPLICATE: "bg-purple-50 text-purple-700 border-purple-200",
    SUPERSEDED: "bg-slate-100 text-slate-500 border-slate-200",
  };
  return (
    <span
      className={`px-2 py-0.5 rounded border text-xs font-semibold ${
        styles[decision] || "bg-slate-100 text-slate-700 border-slate-200"
      }`}
    >
      {decision}
    </span>
  );
}

function formatPubSummaryLabel(pub, uuid, exists) {
  if (pub?.redacted) return "Restricted publication";
  if (exists === false) return `${pub?.title || uuid} (Deleted)`;
  return pub?.title || uuid || "Unavailable";
}

function formatTimestamp(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

export default function FacultyDuplicateReviewTab() {
  // Reports list state (read-only faculty endpoint)
  const [filters, setFilters] = useState({ workflow_status: "", decision: "" });
  const [listPage, setListPage] = useState(1);
  const [reportsData, setReportsData] = useState(EMPTY_PAGE);
  const [loadingList, setLoadingList] = useState(true);
  const [expandedId, setExpandedId] = useState(null);

  // Report submission state
  const [pubA, setPubA] = useState(null);
  const [pubB, setPubB] = useState(null);
  const [reportNotes, setReportNotes] = useState("");
  const [submittingReport, setSubmittingReport] = useState(false);

  // Bounded publication picker state (My Publications or Public Repository search)
  const [pickerSource, setPickerSource] = useState("mine");
  const [searchInput, setSearchInput] = useState("");
  const [appliedSearch, setAppliedSearch] = useState("");
  const [pickerPage, setPickerPage] = useState(1);
  const [pickerData, setPickerData] = useState(EMPTY_PAGE);
  const [loadingPicker, setLoadingPicker] = useState(false);

  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const listReqIdRef = useRef(0);
  const pickerReqIdRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const loadReports = useCallback(async () => {
    const reqId = ++listReqIdRef.current;
    setLoadingList(true);
    try {
      const params = { page: listPage };
      if (filters.workflow_status) params.workflow_status = filters.workflow_status;
      if (filters.decision) params.decision = filters.decision;
      const res = await duplicateDecisionsApi.myList(params);
      if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
      setReportsData(normalizePage(res));
    } catch (err) {
      if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
      setError(err.message || "Failed to load your duplicate reports.");
    } finally {
      if (isMountedRef.current && listReqIdRef.current === reqId) {
        setLoadingList(false);
      }
    }
  }, [filters.decision, filters.workflow_status, listPage]);

  useEffect(() => {
    loadReports();
  }, [loadReports]);

  const loadPicker = useCallback(async () => {
    const reqId = ++pickerReqIdRef.current;
    setLoadingPicker(true);
    try {
      if (pickerSource === "mine") {
        const res = await facultyApi.getMyPublications({ page: pickerPage });
        if (!isMountedRef.current || pickerReqIdRef.current !== reqId) return;
        const normalized = normalizePage(res);
        setPickerData({
          ...normalized,
          results: normalized.results
            .map((assoc) => assoc?.publication)
            .filter((pub) => Boolean(pub?.id)),
        });
      } else {
        const params = { page: pickerPage };
        if (appliedSearch) params.q = appliedSearch;
        const res = await publicationsApi.listPublic(params);
        if (!isMountedRef.current || pickerReqIdRef.current !== reqId) return;
        setPickerData(normalizePage(res));
      }
    } catch (err) {
      if (!isMountedRef.current || pickerReqIdRef.current !== reqId) return;
      setError(err.message || "Failed to load publications for selection.");
    } finally {
      if (isMountedRef.current && pickerReqIdRef.current === reqId) {
        setLoadingPicker(false);
      }
    }
  }, [appliedSearch, pickerPage, pickerSource]);

  useEffect(() => {
    loadPicker();
  }, [loadPicker]);

  const handleFilterChange = (field, value) => {
    setListPage(1);
    setExpandedId(null);
    setFilters((prev) => ({ ...prev, [field]: value }));
  };

  const handlePickerSourceChange = (nextSource) => {
    if (nextSource === pickerSource) return;
    setPickerSource(nextSource);
    setPickerPage(1);
    setPickerData(EMPTY_PAGE);
  };

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    setPickerPage(1);
    setAppliedSearch(searchInput.trim());
  };

  const handleSelectSlot = (slot, pub) => {
    if (!pub?.id) return;
    setError("");
    setSuccess("");
    if (slot === "A") {
      if (pubB?.id === pub.id) {
        setError("You cannot select the same publication for both Publication A and Publication B.");
        return;
      }
      setPubA(pub);
    } else {
      if (pubA?.id === pub.id) {
        setError("You cannot select the same publication for both Publication A and Publication B.");
        return;
      }
      setPubB(pub);
    }
  };

  const handleSubmitReport = async (e) => {
    e.preventDefault();
    if (submittingReport) return;
    if (!pubA?.id || !pubB?.id) {
      setError("Please select both Publication A and Publication B before submitting a report.");
      return;
    }
    if (pubA.id === pubB.id) {
      setError("A publication cannot be reported as a duplicate of itself.");
      return;
    }

    setSubmittingReport(true);
    setError("");
    setSuccess("");
    try {
      const payload = {
        publication_a_id: pubA.id,
        publication_b_id: pubB.id,
      };
      const trimmedNotes = reportNotes.trim();
      if (trimmedNotes) payload.notes = trimmedNotes;
      const res = await duplicateDecisionsApi.report(payload);
      if (!isMountedRef.current) return;
      setPubA(null);
      setPubB(null);
      setReportNotes("");
      setSuccess("Potential duplicate reported for administrative review.");
      if (res?.id) setExpandedId(res.id);
      if (listPage !== 1) {
        setListPage(1);
      } else {
        await loadReports();
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      setError(err.message || "Failed to report potential duplicate.");
    } finally {
      if (isMountedRef.current) {
        setSubmittingReport(false);
      }
    }
  };

  return (
    <div className="space-y-6">
      <AlertBanner type="error" message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      {/* Report a Potential Duplicate */}
      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Report a Potential Duplicate</h2>
          <p className="text-xs text-slate-500">
            Select two distinct eligible publications to flag them for administrator review.
          </p>
        </div>

        <form onSubmit={handleSubmitReport} className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold uppercase tracking-wide text-slate-600">
                  Publication A
                </span>
                {pubA && (
                  <button
                    type="button"
                    disabled={submittingReport}
                    onClick={() => setPubA(null)}
                    className="text-slate-500 underline hover:text-slate-800 disabled:opacity-50"
                  >
                    Clear
                  </button>
                )}
              </div>
              {pubA ? (
                <>
                  <div className="text-sm font-semibold text-slate-900">{pubA.title}</div>
                  <div className="text-slate-600">
                    Year: {pubA.publication_year ?? "—"} • DOI: {pubA.doi || "—"}
                  </div>
                </>
              ) : (
                <div className="text-slate-400 italic">No publication selected yet.</div>
              )}
            </div>

            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold uppercase tracking-wide text-slate-600">
                  Publication B
                </span>
                {pubB && (
                  <button
                    type="button"
                    disabled={submittingReport}
                    onClick={() => setPubB(null)}
                    className="text-slate-500 underline hover:text-slate-800 disabled:opacity-50"
                  >
                    Clear
                  </button>
                )}
              </div>
              {pubB ? (
                <>
                  <div className="text-sm font-semibold text-slate-900">{pubB.title}</div>
                  <div className="text-slate-600">
                    Year: {pubB.publication_year ?? "—"} • DOI: {pubB.doi || "—"}
                  </div>
                </>
              ) : (
                <div className="text-slate-400 italic">No publication selected yet.</div>
              )}
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Notes (optional)
            </label>
            <textarea
              rows={2}
              maxLength={2000}
              disabled={submittingReport}
              value={reportNotes}
              onChange={(e) => setReportNotes(e.target.value)}
              placeholder="Explain why these two publications may be duplicates..."
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm disabled:opacity-50"
            />
          </div>

          <button
            type="submit"
            disabled={submittingReport || !pubA || !pubB || pubA.id === pubB.id}
            className="rounded-lg bg-indigo-600 text-white px-4 py-2 text-xs font-medium hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {submittingReport ? "Submitting Report..." : "Submit Duplicate Report"}
          </button>
        </form>

        {/* Paginated Publication Selector */}
        <div className="border-t border-slate-200 pt-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-lg border border-slate-300 p-0.5 text-xs bg-slate-50">
              <button
                type="button"
                onClick={() => handlePickerSourceChange("mine")}
                className={`px-3 py-1 rounded-md font-medium ${
                  pickerSource === "mine"
                    ? "bg-white text-indigo-700 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                My Publications
              </button>
              <button
                type="button"
                onClick={() => handlePickerSourceChange("public")}
                className={`px-3 py-1 rounded-md font-medium ${
                  pickerSource === "public"
                    ? "bg-white text-indigo-700 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                Public Repository
              </button>
            </div>

            {pickerSource === "public" && (
              <form onSubmit={handleSearchSubmit} className="flex items-center gap-2 text-xs">
                <input
                  type="text"
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  placeholder="Search title, DOI, or author..."
                  className="rounded-lg border border-slate-300 px-3 py-1.5 w-60"
                />
                <button
                  type="submit"
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
                >
                  Search
                </button>
              </form>
            )}
          </div>

          {loadingPicker ? (
            <div className="py-5 text-center text-xs text-slate-500">Loading publications...</div>
          ) : pickerData.results.length === 0 ? (
            <div className="rounded-lg border border-dashed border-slate-300 py-5 text-center text-xs text-slate-500">
              No eligible publications found.
            </div>
          ) : (
            <div className="space-y-2">
              {pickerData.results.map((pub) => {
                const isSelectedA = pubA?.id === pub.id;
                const isSelectedB = pubB?.id === pub.id;
                return (
                  <div
                    key={pub.id}
                    className="rounded-lg border border-slate-200 px-3 py-2.5 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="font-medium text-slate-900 truncate">{pub.title}</div>
                      <div className="text-slate-500">
                        Year: {pub.publication_year ?? "—"} • DOI: {pub.doi || "—"}
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        disabled={submittingReport || isSelectedB}
                        onClick={() => handleSelectSlot("A", pub)}
                        className={`px-2.5 py-1 rounded border font-medium disabled:opacity-40 disabled:cursor-not-allowed ${
                          isSelectedA
                            ? "border-indigo-600 bg-indigo-600 text-white"
                            : "border-indigo-200 bg-white text-indigo-700 hover:bg-indigo-50"
                        }`}
                      >
                        {isSelectedA ? "Selected A" : "Select A"}
                      </button>
                      <button
                        type="button"
                        disabled={submittingReport || isSelectedA}
                        onClick={() => handleSelectSlot("B", pub)}
                        className={`px-2.5 py-1 rounded border font-medium disabled:opacity-40 disabled:cursor-not-allowed ${
                          isSelectedB
                            ? "border-indigo-600 bg-indigo-600 text-white"
                            : "border-indigo-200 bg-white text-indigo-700 hover:bg-indigo-50"
                        }`}
                      >
                        {isSelectedB ? "Selected B" : "Select B"}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          <PaginationControls
            count={pickerData.count}
            page={pickerPage}
            hasNext={Boolean(pickerData.next)}
            hasPrevious={Boolean(pickerData.previous)}
            onPageChange={setPickerPage}
          />
        </div>
      </section>

      {/* My Duplicate Reports (Read-Only) */}
      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              My Duplicate Reports ({reportsData.count})
            </h2>
            <p className="text-xs text-slate-500">
              Read-only status view of duplicate pairs involving your publications or submitted by you.
            </p>
          </div>
          <button
            type="button"
            disabled={loadingList}
            onClick={loadReports}
            className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            {loadingList ? "Refreshing..." : "Refresh"}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div>
            <label className="block font-medium text-slate-600 mb-1">Workflow Status</label>
            <select
              value={filters.workflow_status}
              onChange={(e) => handleFilterChange("workflow_status", e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5"
            >
              {WORKFLOW_STATUS_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block font-medium text-slate-600 mb-1">Decision</label>
            <select
              value={filters.decision}
              onChange={(e) => handleFilterChange("decision", e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5"
            >
              {DECISION_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        {loadingList ? (
          <div className="py-6 text-center text-sm text-slate-500">Loading duplicate reports...</div>
        ) : reportsData.results.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-300 py-8 text-center text-sm text-slate-500">
            No duplicate reports match the current filters.
          </div>
        ) : (
          <div className="space-y-3">
            {reportsData.results.map((item) => {
              const snap = item.evidence_snapshot || {};
              const isExpanded = expandedId === item.id;
              return (
                <div
                  key={item.id}
                  className="rounded-lg border border-slate-200 bg-white p-4 space-y-3 text-sm"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <DecisionBadge decision={item.decision} />
                        <span className="px-2 py-0.5 rounded border border-slate-200 bg-slate-50 text-xs text-slate-600">
                          {item.workflow_status}
                        </span>
                        {snap.comparison_redacted && (
                          <span className="px-2 py-0.5 rounded border border-slate-300 bg-slate-100 text-xs text-slate-600">
                            Restricted
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-slate-800 truncate">
                        <span className="font-medium">A:</span>{" "}
                        {formatPubSummaryLabel(
                          snap.publication_a,
                          item.publication_a_uuid,
                          item.publication_a_exists
                        )}
                      </div>
                      <div className="text-xs text-slate-800 truncate">
                        <span className="font-medium">B:</span>{" "}
                        {formatPubSummaryLabel(
                          snap.publication_b,
                          item.publication_b_uuid,
                          item.publication_b_exists
                        )}
                      </div>
                      {item.notes && (
                        <div className="text-xs text-slate-600">Note: {item.notes}</div>
                      )}
                      <div className="text-[11px] text-slate-500">
                        Updated: {formatTimestamp(item.updated_at)}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setExpandedId(isExpanded ? null : item.id)}
                      className="shrink-0 px-3 py-1.5 rounded-lg border border-indigo-200 text-indigo-700 text-xs font-medium hover:bg-indigo-50"
                    >
                      {isExpanded ? "Hide Comparison" : "View Comparison"}
                    </button>
                  </div>

                  {isExpanded && (
                    <div className="border-t border-slate-200 pt-3">
                      <DuplicateComparisonCard
                        evidenceSnapshot={item.evidence_snapshot}
                        publicationAUuid={item.publication_a_uuid}
                        publicationBUuid={item.publication_b_uuid}
                        publicationAExists={item.publication_a_exists}
                        publicationBExists={item.publication_b_exists}
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <PaginationControls
          count={reportsData.count}
          page={listPage}
          hasNext={Boolean(reportsData.next)}
          hasPrevious={Boolean(reportsData.previous)}
          onPageChange={setListPage}
        />
      </section>
    </div>
  );
}
