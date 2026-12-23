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

// Exact source-state sets mirrored from core-backend/publications/duplicate_decisions.py
const UNRESOLVED_DECISIONS = new Set(["NEEDS_REVIEW", "REOPENED", "DEFERRED"]);
const PENDING_DECISIONS = new Set(["NEEDS_REVIEW", "REOPENED"]);
const REOPENABLE_DECISIONS = new Set(["DEFERRED", "CONFIRMED_DISTINCT"]);

const QUEUE_PAGE_SIZE = 10;
const EMPTY_PAGE = { count: 0, results: [], next: null, previous: null };

function isInvalidPageError(err) {
  if (!err || err.status !== 404) return false;
  const detail =
    typeof err.data?.detail === "string"
      ? err.data.detail
      : typeof err.message === "string"
      ? err.message
      : "";
  return /^invalid page\.?$/i.test(detail.trim());
}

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

export default function AdminDuplicateReviewPanel({ isSuperAdmin, onChanged }) {
  const [filters, setFilters] = useState({ workflow_status: "", decision: "" });
  const [page, setPage] = useState(1);
  const [queueData, setQueueData] = useState(EMPTY_PAGE);
  const [loadingList, setLoadingList] = useState(false);

  const [selectedId, setSelectedId] = useState(null);
  const [selectedDetail, setSelectedDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const [actionNotes, setActionNotes] = useState("");
  const [canonicalTargetId, setCanonicalTargetId] = useState("");
  const [confirmMergeChecked, setConfirmMergeChecked] = useState(false);
  const [submittingAction, setSubmittingAction] = useState(false);

  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // SUPER_ADMIN repository scan state (local only; no auto-loop or persistence)
  const [scanLimitInput, setScanLimitInput] = useState("50");
  const [scanUpdatedAfterInput, setScanUpdatedAfterInput] = useState("");
  const [scanning, setScanning] = useState(false);
  const [scanSession, setScanSession] = useState(null);

  const listReqIdRef = useRef(0);
  const detailReqIdRef = useRef(0);
  const selectedIdRef = useRef(null);
  const skipNextLoadPageRef = useRef(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const loadQueue = useCallback(async () => {
    const reqId = ++listReqIdRef.current;
    setLoadingList(true);
    const params = { page };
    if (filters.workflow_status) params.workflow_status = filters.workflow_status;
    if (filters.decision) params.decision = filters.decision;
    try {
      const res = await duplicateDecisionsApi.list(params);
      if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
      setQueueData(normalizePage(res));
    } catch (err) {
      if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
      if (page > 1 && isInvalidPageError(err)) {
        // Clear stale rows immediately before single bounded recovery against page 1
        setQueueData(EMPTY_PAGE);
        try {
          const baseParams = { page: 1 };
          if (filters.workflow_status) baseParams.workflow_status = filters.workflow_status;
          if (filters.decision) baseParams.decision = filters.decision;
          const firstPageRes = await duplicateDecisionsApi.list(baseParams);
          if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
          const normalizedFirst = normalizePage(firstPageRes);
          const lastValidPage =
            normalizedFirst.count > 0
              ? Math.max(1, Math.ceil(normalizedFirst.count / QUEUE_PAGE_SIZE))
              : 1;
          if (lastValidPage === 1) {
            skipNextLoadPageRef.current = 1;
            setQueueData(normalizedFirst);
            setPage(1);
          } else {
            setPage(lastValidPage);
          }
          return;
        } catch (recoveryErr) {
          if (!isMountedRef.current || listReqIdRef.current !== reqId) return;
          setError(recoveryErr.message || "Failed to load duplicate review queue.");
          return;
        }
      }
      setError(err.message || "Failed to load duplicate review queue.");
    } finally {
      if (isMountedRef.current && listReqIdRef.current === reqId) {
        setLoadingList(false);
      }
    }
  }, [filters.decision, filters.workflow_status, page]);

  useEffect(() => {
    if (skipNextLoadPageRef.current !== null && skipNextLoadPageRef.current === page) {
      skipNextLoadPageRef.current = null;
      return;
    }
    loadQueue();
  }, [loadQueue, page]);

  const loadDetail = useCallback(async (decisionId, { resetForm = true } = {}) => {
    if (!decisionId) return;
    const reqId = ++detailReqIdRef.current;
    setLoadingDetail(true);
    selectedIdRef.current = decisionId;
    setSelectedId(decisionId);
    if (resetForm) {
      setActionNotes("");
      setCanonicalTargetId("");
      setConfirmMergeChecked(false);
    }
    try {
      const detail = await duplicateDecisionsApi.getDetail(decisionId);
      if (!isMountedRef.current || detailReqIdRef.current !== reqId) return;
      setSelectedDetail(detail);
    } catch (err) {
      if (!isMountedRef.current || detailReqIdRef.current !== reqId) return;
      setSelectedDetail(null);
      setError(err.message || "Failed to load duplicate decision detail.");
    } finally {
      if (isMountedRef.current && detailReqIdRef.current === reqId) {
        setLoadingDetail(false);
      }
    }
  }, []);

  const handleFilterChange = (field, value) => {
    setPage(1);
    setFilters((prev) => ({ ...prev, [field]: value }));
  };

  const handleTransition = async (actionType) => {
    if (!selectedDetail || submittingAction) return;
    const targetDecisionId = selectedDetail.id;
    const trimmedNotes = actionNotes.trim();

    if (
      actionType === "reopen" &&
      selectedDetail.decision === "CONFIRMED_DISTINCT" &&
      !trimmedNotes
    ) {
      setError("A reason note is required to reopen a CONFIRMED_DISTINCT decision.");
      return;
    }

    setSubmittingAction(true);
    setError("");
    setSuccess("");
    const payload = {
      expected_decision: selectedDetail.decision,
      notes: trimmedNotes,
    };
    try {
      let updated;
      if (actionType === "confirm_distinct") {
        updated = await duplicateDecisionsApi.confirmDistinct(targetDecisionId, payload);
        if (isMountedRef.current) setSuccess("Decision marked as CONFIRMED_DISTINCT.");
      } else if (actionType === "defer") {
        updated = await duplicateDecisionsApi.defer(targetDecisionId, payload);
        if (isMountedRef.current) setSuccess("Decision deferred.");
      } else if (actionType === "reopen") {
        updated = await duplicateDecisionsApi.reopen(targetDecisionId, payload);
        if (isMountedRef.current) setSuccess("Decision reopened.");
      }
      if (!isMountedRef.current) return;
      if (selectedIdRef.current === targetDecisionId) {
        setSelectedDetail(updated);
        setActionNotes("");
        setCanonicalTargetId("");
        setConfirmMergeChecked(false);
      }
      await loadQueue();
      if (onChanged) await onChanged();
    } catch (err) {
      if (!isMountedRef.current) return;
      setError(err.message || "Could not update duplicate decision.");
      // Refresh both detail (only if still selected) and queue to recover from stale errors
      const refreshes = [loadQueue()];
      if (selectedIdRef.current === targetDecisionId) {
        refreshes.push(loadDetail(targetDecisionId, { resetForm: false }));
      }
      await Promise.all(refreshes);
    } finally {
      if (isMountedRef.current) {
        setSubmittingAction(false);
      }
    }
  };

  const handleConfirmMerge = async () => {
    if (!isSuperAdmin || !selectedDetail || submittingAction) return;
    const targetDecisionId = selectedDetail.id;
    if (!selectedDetail.publication_a_exists || !selectedDetail.publication_b_exists) {
      setError("Both publications must exist before merging.");
      return;
    }
    const validTargets = new Set([
      String(selectedDetail.publication_a_uuid),
      String(selectedDetail.publication_b_uuid),
    ]);
    if (!canonicalTargetId || !validTargets.has(String(canonicalTargetId))) {
      setError("Please explicitly select which publication should remain canonical.");
      return;
    }
    if (!confirmMergeChecked) {
      setError("Please confirm the destructive merge checkbox before proceeding.");
      return;
    }

    setSubmittingAction(true);
    setError("");
    setSuccess("");
    try {
      const res = await duplicateDecisionsApi.confirmDuplicate(targetDecisionId, {
        canonical_publication_id: canonicalTargetId,
        notes: actionNotes.trim(),
      });
      if (!isMountedRef.current) return;
      if (selectedIdRef.current === targetDecisionId) {
        setSelectedDetail(res?.decision || null);
        setActionNotes("");
        setCanonicalTargetId("");
        setConfirmMergeChecked(false);
      }
      setSuccess("Duplicate confirmed and publications merged canonically.");
      await loadQueue();
      if (onChanged) await onChanged();
    } catch (err) {
      if (!isMountedRef.current) return;
      setError(err.message || "Failed to confirm duplicate and merge.");
      const refreshes = [loadQueue()];
      if (selectedIdRef.current === targetDecisionId) {
        refreshes.push(loadDetail(targetDecisionId, { resetForm: false }));
      }
      await Promise.all(refreshes);
    } finally {
      if (isMountedRef.current) {
        setSubmittingAction(false);
      }
    }
  };

  const parseScanLimit = () => {
    const trimmed = String(scanLimitInput).trim();
    if (!/^\d+$/.test(trimmed)) return null;
    const parsed = Number.parseInt(trimmed, 10);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 200) return null;
    return parsed;
  };

  const handleStartScan = async (dryRun) => {
    if (!isSuperAdmin) return;
    const parsedLimit = parseScanLimit();
    if (parsedLimit === null) {
      setError("Scan batch limit must be an integer between 1 and 200.");
      return;
    }
    const updatedAfter = scanUpdatedAfterInput.trim();

    setScanning(true);
    setError("");
    setSuccess("");
    // New scan omits after_id, scan_run_id, scan_started_at, and continuation_token
    const payload = {
      limit: parsedLimit,
      dry_run: dryRun,
    };
    if (updatedAfter) {
      payload.updated_after = updatedAfter;
    }

    try {
      const res = await duplicateDecisionsApi.scan(payload);
      if (!isMountedRef.current) return;
      setScanSession({
        scan_run_id: res.scan_run_id,
        scan_started_at: res.scan_started_at,
        continuation_token: res.continuation_token,
        dry_run: Boolean(res.dry_run),
        limit: res.limit,
        updated_after: res.updated_after || null,
        next_cursor: res.next_cursor || null,
        has_more: Boolean(res.has_more),
        lastBatch: res,
        batchesRun: 1,
      });
      if (res.dry_run) {
        setSuccess(
          res.has_more
            ? "Dry-run batch complete. More publications remain."
            : "Dry-run scan complete."
        );
      } else {
        setSuccess(
          res.has_more
            ? "Live scan batch complete. More publications remain."
            : "Live scan complete."
        );
        await loadQueue();
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      setError(err.message || "Failed to start duplicate scan.");
    } finally {
      if (isMountedRef.current) {
        setScanning(false);
      }
    }
  };

  const handleContinueScan = async () => {
    if (!isSuperAdmin || !scanSession || !scanSession.has_more || !scanSession.next_cursor) return;
    setScanning(true);
    setError("");
    setSuccess("");
    // Continuation preserves exact original metadata from the preceding response
    const payload = {
      after_id: scanSession.next_cursor,
      limit: scanSession.limit,
      scan_run_id: scanSession.scan_run_id,
      scan_started_at: scanSession.scan_started_at,
      continuation_token: scanSession.continuation_token,
      dry_run: scanSession.dry_run,
    };
    if (scanSession.updated_after) {
      payload.updated_after = scanSession.updated_after;
    }

    try {
      const res = await duplicateDecisionsApi.scan(payload);
      if (!isMountedRef.current) return;
      setScanSession((prev) => ({
        ...prev,
        continuation_token: res.continuation_token,
        next_cursor: res.next_cursor || null,
        has_more: Boolean(res.has_more),
        lastBatch: res,
        batchesRun: (prev?.batchesRun || 1) + 1,
      }));
      if (res.dry_run) {
        setSuccess(
          res.has_more
            ? "Next dry-run batch complete. More publications remain."
            : "Dry-run scan finished — no more batches remain."
        );
      } else {
        setSuccess(
          res.has_more
            ? "Next live scan batch complete. More publications remain."
            : "Live scan finished — no more batches remain."
        );
        await loadQueue();
      }
    } catch (err) {
      if (!isMountedRef.current) return;
      setError(err.message || "Failed to continue duplicate scan.");
    } finally {
      if (isMountedRef.current) {
        setScanning(false);
      }
    }
  };

  const handleResetScan = () => {
    setScanSession(null);
    setError("");
    setSuccess("");
  };

  const canConfirmDistinct =
    selectedDetail && UNRESOLVED_DECISIONS.has(selectedDetail.decision);
  const canDefer = selectedDetail && PENDING_DECISIONS.has(selectedDetail.decision);
  const canReopen = selectedDetail && REOPENABLE_DECISIONS.has(selectedDetail.decision);
  const canMerge =
    isSuperAdmin &&
    selectedDetail &&
    UNRESOLVED_DECISIONS.has(selectedDetail.decision) &&
    selectedDetail.publication_a_exists &&
    selectedDetail.publication_b_exists;
  const scanLocked = Boolean(scanSession && scanSession.has_more);

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Duplicate Review Queue ({queueData.count})
          </h2>
          <p className="text-xs text-slate-500">
            Review candidate duplicate pairs, inspect explainable field comparisons, and record decisions.
          </p>
        </div>
        <button
          type="button"
          onClick={loadQueue}
          disabled={loadingList}
          className="px-3 py-1.5 rounded-lg border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
        >
          {loadingList ? "Refreshing..." : "Refresh Queue"}
        </button>
      </div>

      <AlertBanner type="error" message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      {isSuperAdmin && (
        <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-4 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Repository-Wide Duplicate Scan
              </h3>
              <p className="text-xs text-slate-600">
                Bounded synchronous batch scan (SUPER_ADMIN only). No automatic merging.
              </p>
            </div>
            {scanSession && (
              <span className="text-xs font-medium text-indigo-700">
                {scanSession.dry_run ? "Dry-Run" : "Live"} • Batch #{scanSession.batchesRun} •{" "}
                {scanSession.has_more ? "More batches available" : "Complete"}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs items-end">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Batch Limit (1–200)</label>
              <input
                type="number"
                min={1}
                max={200}
                step={1}
                disabled={scanning || scanLocked}
                value={scanLimitInput}
                onChange={(e) => setScanLimitInput(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 disabled:opacity-50"
              />
            </div>
            <div className="sm:col-span-2">
              <label className="block font-medium text-slate-700 mb-1">
                Updated After (optional ISO-8601)
              </label>
              <input
                type="text"
                disabled={scanning || scanLocked}
                value={scanUpdatedAfterInput}
                onChange={(e) => setScanUpdatedAfterInput(e.target.value)}
                placeholder="e.g. 2026-12-01T00:00:00Z"
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 disabled:opacity-50"
              />
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={scanning || scanLocked}
                onClick={() => handleStartScan(true)}
                className="flex-1 rounded-lg border border-indigo-300 bg-white px-3 py-1.5 font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
              >
                Dry-Run
              </button>
              <button
                type="button"
                disabled={scanning || scanLocked}
                onClick={() => handleStartScan(false)}
                className="flex-1 rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                Live Scan
              </button>
            </div>
          </div>

          {scanSession && (
            <div className="flex flex-wrap items-center gap-2">
              {scanSession.has_more && (
                <button
                  type="button"
                  disabled={scanning}
                  onClick={handleContinueScan}
                  className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  {scanning ? "Scanning..." : "Continue Next Batch"}
                </button>
              )}
              <button
                type="button"
                disabled={scanning}
                onClick={handleResetScan}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                Reset Scan
              </button>
              {scanLocked && (
                <span className="text-xs text-slate-600">
                  Settings locked while continuing scan run{" "}
                  <span className="font-mono">{scanSession.scan_run_id}</span>.
                </span>
              )}
            </div>
          )}

          {scanSession?.lastBatch && (
            <div className="rounded-lg border border-slate-200 bg-white p-3 space-y-2 text-xs">
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-slate-700">
                <span>Scanned: <strong>{scanSession.lastBatch.scanned_count}</strong></span>
                <span>Evaluated: <strong>{scanSession.lastBatch.pairs_evaluated}</strong></span>
                {scanSession.lastBatch.dry_run ? (
                  <>
                    <span>
                      Would create: <strong>{scanSession.lastBatch.would_create_count}</strong>
                    </span>
                    <span>
                      Would refresh: <strong>{scanSession.lastBatch.would_refresh_count}</strong>
                    </span>
                  </>
                ) : (
                  <>
                    <span>Created: <strong>{scanSession.lastBatch.created_count}</strong></span>
                    <span>Refreshed: <strong>{scanSession.lastBatch.refreshed_count}</strong></span>
                  </>
                )}
                <span>Preserved: <strong>{scanSession.lastBatch.preserved_count}</strong></span>
                <span>Skipped: <strong>{scanSession.lastBatch.skipped_count}</strong></span>
                <span>Errors: <strong>{scanSession.lastBatch.error_count}</strong></span>
              </div>

              {scanSession.lastBatch.dry_run && (
                <div className="space-y-1.5">
                  <div className="font-semibold text-slate-800">
                    Dry-Run Preview ({(scanSession.lastBatch.preview || []).length}
                    {scanSession.lastBatch.preview_truncated ? " — truncated" : ""})
                  </div>
                  {(scanSession.lastBatch.preview || []).length === 0 ? (
                    <div className="text-slate-500 italic">
                      No duplicate candidate pairs found in this batch.
                    </div>
                  ) : (
                    <div className="overflow-x-auto rounded border border-slate-200">
                      <table className="min-w-full divide-y divide-slate-200 text-[11px]">
                        <thead className="bg-slate-50 text-left text-slate-600">
                          <tr>
                            <th className="px-2 py-1.5 font-semibold">Pair UUIDs</th>
                            <th className="px-2 py-1.5 font-semibold">Classification</th>
                            <th className="px-2 py-1.5 font-semibold">Existing</th>
                            <th className="px-2 py-1.5 font-semibold">Planned Action</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {scanSession.lastBatch.preview.map((item) => (
                            <tr
                              key={`${item.publication_a_uuid}-${item.publication_b_uuid}`}
                            >
                              <td className="px-2 py-1.5 font-mono text-slate-600">
                                {item.publication_a_uuid} / {item.publication_b_uuid}
                              </td>
                              <td className="px-2 py-1.5">{item.classification}</td>
                              <td className="px-2 py-1.5">
                                {item.existing_decision || "None"}
                              </td>
                              <td className="px-2 py-1.5 font-medium">
                                {item.planned_action}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {Array.isArray(scanSession.lastBatch.errors) &&
                scanSession.lastBatch.errors.length > 0 && (
                  <div className="rounded border border-rose-200 bg-rose-50 p-2 space-y-1 text-rose-800">
                    <div className="font-semibold">
                      Pair Errors
                      {scanSession.lastBatch.errors_truncated ? " (truncated)" : ""}
                    </div>
                    {scanSession.lastBatch.errors.map((errItem, idx) => (
                      <div key={`${errItem.publication_a_uuid}-${idx}`} className="text-[11px]">
                        <span className="font-mono">{errItem.code}</span>: {errItem.error}
                      </div>
                    ))}
                  </div>
                )}
            </div>
          )}
        </div>
      )}

      {/* Filters */}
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

      {/* Queue List */}
      {loadingList ? (
        <div className="py-6 text-center text-sm text-slate-500">Loading duplicate decisions...</div>
      ) : queueData.results.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-300 py-8 text-center text-sm text-slate-500">
          No duplicate decisions match the current filters.
        </div>
      ) : (
        <div className="space-y-2.5">
          {queueData.results.map((item) => {
            const snap = item.evidence_snapshot || {};
            const isSelected = selectedId === item.id;
            return (
              <div
                key={item.id}
                className={`rounded-lg border p-3.5 text-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                  isSelected
                    ? "border-indigo-400 bg-indigo-50/30"
                    : "border-slate-200 bg-white"
                }`}
              >
                <div className="space-y-1 min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <DecisionBadge decision={item.decision} />
                    <span className="px-2 py-0.5 rounded border border-slate-200 bg-slate-50 text-xs text-slate-600">
                      {item.workflow_status}
                    </span>
                    {snap.comparison_redacted ? (
                      <span className="px-2 py-0.5 rounded border border-slate-300 bg-slate-100 text-xs text-slate-600">
                        Restricted
                      </span>
                    ) : (
                      snap.pair_tier && (
                        <span className="px-2 py-0.5 rounded border border-indigo-200 bg-indigo-50 text-xs text-indigo-700 font-medium">
                          {snap.pair_tier}
                        </span>
                      )
                    )}
                    {snap.discovery?.origin && !snap.comparison_redacted && (
                      <span className="text-[11px] text-slate-500">
                        {snap.discovery.origin}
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
                  <div className="text-[11px] text-slate-500">
                    Updated: {formatTimestamp(item.updated_at)}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={submittingAction}
                  onClick={() => loadDetail(item.id)}
                  className="shrink-0 px-3 py-1.5 rounded-lg border border-indigo-200 text-indigo-700 text-xs font-medium hover:bg-indigo-50 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {isSelected ? "Reload Detail" : "Review Pair"}
                </button>
              </div>
            );
          })}
        </div>
      )}

      <PaginationControls
        count={queueData.count}
        page={page}
        pageSize={QUEUE_PAGE_SIZE}
        hasNext={Boolean(queueData.next)}
        hasPrevious={Boolean(queueData.previous)}
        onPageChange={setPage}
      />

      {/* Selected Detail & Actions */}
      {selectedId && (
        <div className="rounded-xl border border-slate-300 bg-white p-4 space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-sm font-semibold text-slate-900">Decision Review Detail</h3>
              {selectedDetail && <DecisionBadge decision={selectedDetail.decision} />}
            </div>
            <button
              type="button"
              disabled={submittingAction}
              onClick={() => {
                detailReqIdRef.current += 1;
                selectedIdRef.current = null;
                setSelectedId(null);
                setSelectedDetail(null);
                setCanonicalTargetId("");
                setConfirmMergeChecked(false);
                setActionNotes("");
              }}
              className="text-xs text-slate-600 underline hover:text-slate-900 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Close
            </button>
          </div>

          {loadingDetail ? (
            <div className="py-6 text-center text-sm text-slate-500">Loading pair detail...</div>
          ) : !selectedDetail ? (
            <div className="py-4 text-sm text-slate-500 italic">
              Could not display selected decision.
            </div>
          ) : (
            <>
              <DuplicateComparisonCard
                evidenceSnapshot={selectedDetail.evidence_snapshot}
                publicationAUuid={selectedDetail.publication_a_uuid}
                publicationBUuid={selectedDetail.publication_b_uuid}
                publicationAExists={selectedDetail.publication_a_exists}
                publicationBExists={selectedDetail.publication_b_exists}
              />

              {(canConfirmDistinct || canDefer || canReopen || canMerge) && (
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-3">
                  <div>
                    <label className="block text-xs font-medium text-slate-700 mb-1">
                      Review Notes
                      {selectedDetail.decision === "CONFIRMED_DISTINCT" && canReopen
                        ? " (required to reopen)"
                        : " (optional)"}
                    </label>
                    <textarea
                      rows={2}
                      disabled={submittingAction}
                      value={actionNotes}
                      onChange={(e) => setActionNotes(e.target.value)}
                      placeholder="Add concise reasoning for this decision..."
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm disabled:opacity-50"
                    />
                  </div>

                  <div className="flex flex-wrap gap-2">
                    {canConfirmDistinct && (
                      <button
                        type="button"
                        disabled={submittingAction}
                        onClick={() => handleTransition("confirm_distinct")}
                        className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700 disabled:opacity-50"
                      >
                        Confirm Distinct
                      </button>
                    )}
                    {canDefer && (
                      <button
                        type="button"
                        disabled={submittingAction}
                        onClick={() => handleTransition("defer")}
                        className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-xs font-medium hover:bg-slate-100 disabled:opacity-50"
                      >
                        Defer
                      </button>
                    )}
                    {canReopen && (
                      <button
                        type="button"
                        disabled={submittingAction}
                        onClick={() => handleTransition("reopen")}
                        className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50"
                      >
                        Reopen
                      </button>
                    )}
                  </div>

                  {canMerge && (
                    <div className="border-t border-slate-200 pt-3 space-y-2.5">
                      <div className="text-xs font-semibold text-rose-800">
                        Confirm Duplicate &amp; Merge (SUPER_ADMIN only — permanent)
                      </div>
                      <div className="space-y-1.5 text-xs">
                        <label className="flex items-start gap-2 cursor-pointer">
                          <input
                            type="radio"
                            disabled={submittingAction}
                            name={`canonical-target-${selectedDetail.id}`}
                            value={String(selectedDetail.publication_a_uuid)}
                            checked={
                              canonicalTargetId === String(selectedDetail.publication_a_uuid)
                            }
                            onChange={(e) => {
                              setCanonicalTargetId(e.target.value);
                              setConfirmMergeChecked(false);
                            }}
                          />
                          <span>
                            Keep <strong>Publication A</strong> as canonical (
                            {formatPubSummaryLabel(
                              selectedDetail.evidence_snapshot?.publication_a,
                              selectedDetail.publication_a_uuid,
                              selectedDetail.publication_a_exists
                            )}
                            )
                          </span>
                        </label>
                        <label className="flex items-start gap-2 cursor-pointer">
                          <input
                            type="radio"
                            disabled={submittingAction}
                            name={`canonical-target-${selectedDetail.id}`}
                            value={String(selectedDetail.publication_b_uuid)}
                            checked={
                              canonicalTargetId === String(selectedDetail.publication_b_uuid)
                            }
                            onChange={(e) => {
                              setCanonicalTargetId(e.target.value);
                              setConfirmMergeChecked(false);
                            }}
                          />
                          <span>
                            Keep <strong>Publication B</strong> as canonical (
                            {formatPubSummaryLabel(
                              selectedDetail.evidence_snapshot?.publication_b,
                              selectedDetail.publication_b_uuid,
                              selectedDetail.publication_b_exists
                            )}
                            )
                          </span>
                        </label>
                      </div>

                      <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer">
                        <input
                          type="checkbox"
                          disabled={submittingAction}
                          checked={confirmMergeChecked}
                          onChange={(e) => setConfirmMergeChecked(e.target.checked)}
                        />
                        <span>
                          I understand the non-canonical publication will be permanently deleted
                          and its author associations reconciled onto the selected canonical record.
                        </span>
                      </label>

                      <button
                        type="button"
                        disabled={
                          submittingAction || !canonicalTargetId || !confirmMergeChecked
                        }
                        onClick={handleConfirmMerge}
                        className="px-3.5 py-1.5 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700 disabled:opacity-50"
                      >
                        Confirm Duplicate &amp; Merge
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Decision History Timeline */}
              <div className="space-y-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Decision History
                </h4>
                {!Array.isArray(selectedDetail.decision_history) ||
                selectedDetail.decision_history.length === 0 ? (
                  <div className="text-xs text-slate-500 italic">No history entries recorded.</div>
                ) : (
                  <ol className="space-y-2">
                    {selectedDetail.decision_history.map((entry, idx) => (
                      <li
                        key={`${entry.seq ?? idx}-${entry.timestamp || idx}`}
                        className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs space-y-0.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-slate-800">
                            {entry.action}
                            {entry.from_decision && entry.to_decision
                              ? `: ${entry.from_decision} → ${entry.to_decision}`
                              : entry.to_decision
                              ? `: ${entry.to_decision}`
                              : ""}
                          </span>
                          <span className="text-[11px] text-slate-500">
                            {formatTimestamp(entry.timestamp)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-600 flex flex-wrap gap-x-3">
                          {entry.actor_role && <span>Role: {entry.actor_role}</span>}
                          {entry.source && <span>Source: {entry.source}</span>}
                          {entry.initiated_by_role && (
                            <span>Initiated by: {entry.initiated_by_role}</span>
                          )}
                        </div>
                        {entry.notes && (
                          <div className="text-slate-700 pt-0.5">Note: {entry.notes}</div>
                        )}
                      </li>
                    ))}
                  </ol>
                )}
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}
