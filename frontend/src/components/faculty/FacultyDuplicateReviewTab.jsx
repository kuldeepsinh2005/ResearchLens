import { useCallback, useEffect, useRef, useState } from "react";
import { duplicateDecisionsApi } from "../../api/client.js";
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

const PAIR_TIER_BADGES = {
  EXACT_DOI_MATCH: {
    label: "Exact DOI Match",
    style: "bg-rose-50 text-rose-700 border-rose-200",
  },
  STRONG_BIBLIOGRAPHIC_MATCH: {
    label: "Strong Bibliographic Match",
    style: "bg-indigo-50 text-indigo-700 border-indigo-200",
  },
  FUZZY_DUPLICATE_CANDIDATE: {
    label: "Potential Duplicate (Fuzzy)",
    style: "bg-amber-50 text-amber-800 border-amber-200",
  },
};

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

function PairClassificationBadge({ snap }) {
  if (snap?.comparison_redacted) {
    return (
      <span className="px-2 py-0.5 rounded border border-slate-300 bg-slate-100 text-xs text-slate-600 font-medium">
        Restricted
      </span>
    );
  }
  const tier = snap?.pair_tier;
  if (!tier) return null;
  const badge = PAIR_TIER_BADGES[tier] || {
    label: tier,
    style: "bg-slate-100 text-slate-700 border-slate-200",
  };
  return (
    <span className={`px-2 py-0.5 rounded border text-xs font-medium ${badge.style}`}>
      {badge.label}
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
  const [filters, setFilters] = useState({ workflow_status: "", decision: "" });
  const [listPage, setListPage] = useState(1);
  const [reportsData, setReportsData] = useState(EMPTY_PAGE);
  const [loadingList, setLoadingList] = useState(true);
  const [expandedId, setExpandedId] = useState(null);
  const [error, setError] = useState("");

  const listReqIdRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const loadDetections = useCallback(async () => {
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
      setError(err.message || "Failed to load potential duplicate detections.");
    } finally {
      if (isMountedRef.current && listReqIdRef.current === reqId) {
        setLoadingList(false);
      }
    }
  }, [filters.decision, filters.workflow_status, listPage]);

  useEffect(() => {
    loadDetections();
  }, [loadDetections]);

  const handleFilterChange = (field, value) => {
    setListPage(1);
    setExpandedId(null);
    setFilters((prev) => ({ ...prev, [field]: value }));
  };

  return (
    <div className="space-y-6">
      <AlertBanner type="error" message={error} onDismiss={() => setError("")} />

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Potential Duplicates ({reportsData.count})
            </h2>
            <p className="text-xs text-slate-500">
              Read-only view of existing duplicate detections within your profile or across the repository. Opening or refreshing this page does not trigger a new scan.
            </p>
          </div>
          <button
            type="button"
            disabled={loadingList}
            onClick={loadDetections}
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
          <div className="py-6 text-center text-sm text-slate-500">
            Loading potential duplicate detections...
          </div>
        ) : reportsData.results.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-300 py-8 text-center text-sm text-slate-500">
            No potential duplicate detections match the current filters.
          </div>
        ) : (
          <div className="space-y-3">
            {reportsData.results.map((item) => {
              const snap = item.evidence_snapshot || {};
              const isExpanded = expandedId === item.id;
              const isFuzzy =
                !snap.comparison_redacted && snap.pair_tier === "FUZZY_DUPLICATE_CANDIDATE";

              return (
                <div
                  key={item.id}
                  className="rounded-lg border border-slate-200 bg-white p-4 space-y-3 text-sm"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div className="space-y-1 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <PairClassificationBadge snap={snap} />
                        <DecisionBadge decision={item.decision} />
                        <span className="px-2 py-0.5 rounded border border-slate-200 bg-slate-50 text-xs text-slate-600">
                          {item.workflow_status}
                        </span>
                      </div>
                      {isFuzzy && (
                        <div className="text-[11px] text-amber-800">
                          Potential match requiring administrative review — not a confirmed duplicate.
                        </div>
                      )}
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
