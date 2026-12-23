import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { facultyApi, publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";
import PaginationControls from "../PaginationControls.jsx";
import CorrectAuthorPositionPanel from "./CorrectAuthorPositionPanel.jsx";

const FACULTY_PUB_PAGE_SIZE = 10;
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

function normalizePageResponse(res) {
  return {
    count: typeof res?.count === "number" ? res.count : 0,
    results: Array.isArray(res?.results) ? res.results : [],
    next: res?.next || null,
    previous: res?.previous || null,
  };
}

function StatusBadge({ status, isRemoved }) {
  const statusStyles = {
    APPROVED: "bg-emerald-50 text-emerald-700 border-emerald-200",
    PENDING: "bg-amber-50 text-amber-700 border-amber-200",
    REJECTED: "bg-rose-50 text-rose-700 border-rose-200",
  };
  return (
    <div className="flex items-center gap-1.5 flex-wrap">
      <span
        className={`px-2 py-0.5 rounded border text-xs font-semibold ${
          statusStyles[status] || "bg-slate-100 text-slate-700 border-slate-200"
        }`}
      >
        {status}
      </span>
      {isRemoved && (
        <span className="px-2 py-0.5 rounded border text-xs font-semibold bg-slate-100 text-slate-600 border-slate-300">
          HIDDEN
        </span>
      )}
    </div>
  );
}

export default function MyPublicationsTab() {
  const [assocData, setAssocData] = useState(EMPTY_PAGE);
  const [dismissedData, setDismissedData] = useState(EMPTY_PAGE);
  const [statusFilter, setStatusFilter] = useState("");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [busyId, setBusyId] = useState(null);
  const [correctingPubId, setCorrectingPubId] = useState(null);
  const [confirmUnclaimPubId, setConfirmUnclaimPubId] = useState(null);
  const [confirmReaddKey, setConfirmReaddKey] = useState(null);

  const requestIdRef = useRef(0);
  const skipNextLoadPageRef = useRef(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const isDismissedView = statusFilter === "DISMISSED";
  const activeData = isDismissedView ? dismissedData : assocData;

  const loadAssociations = useCallback(async () => {
    const reqId = ++requestIdRef.current;
    setLoading(true);
    setError("");
    const fetchPage = (targetPage) =>
      statusFilter === "DISMISSED"
        ? publicationsApi.getMyDismissed({ page: targetPage })
        : facultyApi.getMyPublications(
            statusFilter ? { page: targetPage, status: statusFilter } : { page: targetPage }
          );
    const applyPageData = (normalized) => {
      if (statusFilter === "DISMISSED") {
        setDismissedData(normalized);
      } else {
        setAssocData(normalized);
      }
    };

    try {
      const res = await fetchPage(page);
      if (!isMountedRef.current || requestIdRef.current !== reqId) return;
      applyPageData(normalizePageResponse(res));
    } catch (err) {
      if (!isMountedRef.current || requestIdRef.current !== reqId) return;
      if (page > 1 && isInvalidPageError(err)) {
        // Clear stale rows before single bounded recovery against page 1
        applyPageData(EMPTY_PAGE);
        try {
          const firstPageRes = await fetchPage(1);
          if (!isMountedRef.current || requestIdRef.current !== reqId) return;
          const normalizedFirst = normalizePageResponse(firstPageRes);
          const lastValidPage =
            normalizedFirst.count > 0
              ? Math.max(1, Math.ceil(normalizedFirst.count / FACULTY_PUB_PAGE_SIZE))
              : 1;
          if (lastValidPage === 1) {
            skipNextLoadPageRef.current = 1;
            applyPageData(normalizedFirst);
            setPage(1);
          } else {
            setPage(lastValidPage);
          }
          return;
        } catch (recoveryErr) {
          if (!isMountedRef.current || requestIdRef.current !== reqId) return;
          setError(recoveryErr.message || "Failed to load your publication associations.");
          return;
        }
      }
      setError(err.message || "Failed to load your publication associations.");
    } finally {
      if (isMountedRef.current && requestIdRef.current === reqId) {
        setLoading(false);
      }
    }
  }, [page, statusFilter]);

  useEffect(() => {
    if (skipNextLoadPageRef.current !== null && skipNextLoadPageRef.current === page) {
      skipNextLoadPageRef.current = null;
      return;
    }
    loadAssociations();
  }, [loadAssociations, page]);

  const handleReaddDismissed = async (item) => {
    const itemKey = `${item.publication_id}-${item.author_position}`;
    setBusyId(itemKey);
    setError("");
    setSuccess("");
    try {
      await publicationsApi.readdDismissedAssociation(item.publication_id, {});
      setConfirmReaddKey(null);
      setSuccess(
        `Re-added "${item.title}" at your original position #${item.author_position}. Your association is now active.`
      );
      await loadAssociations();
    } catch (err) {
      setError(err.message || "Failed to re-add publication.");
      setConfirmReaddKey(null);
    } finally {
      setBusyId(null);
    }
  };

  const handleAction = async (pubId, actionFn, label) => {
    setBusyId(pubId);
    setError("");
    setSuccess("");
    try {
      await actionFn(pubId);
      setSuccess(`Association ${label} successfully.`);
      await loadAssociations();
    } catch (err) {
      setError(err.message || `Failed to ${label} association.`);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-4">
      <AlertBanner message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      <div className="flex flex-wrap items-center justify-between gap-2 bg-white rounded-xl border border-slate-200 px-4 py-3">
        <div className="text-xs font-semibold text-slate-700">
          Filter Associations:
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          {[
            { value: "", label: "All" },
            { value: "PENDING", label: "Pending Co-author Requests" },
            { value: "APPROVED", label: "Approved" },
            { value: "REJECTED", label: "Legacy Rejected" },
            { value: "DISMISSED", label: "Rejected & Unclaimed" },
          ].map((opt) => (
            <button
              key={opt.value || "ALL"}
              type="button"
              onClick={() => {
                if (opt.value !== statusFilter) {
                  setLoading(true);
                }
                setStatusFilter(opt.value);
                setPage(1);
                setCorrectingPubId(null);
                setConfirmUnclaimPubId(null);
                setConfirmReaddKey(null);
                setError("");
                setSuccess("");
              }}
              className={`px-3 py-1.5 rounded-md font-medium border ${
                statusFilter === opt.value
                  ? "bg-indigo-600 text-white border-indigo-600"
                  : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <div className="py-10 text-center text-sm text-slate-500">
          Loading your publications...
        </div>
      ) : activeData.results.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
          {statusFilter === "PENDING"
            ? "No pending co-author requests right now."
            : isDismissedView
            ? "No rejected or unclaimed publications found."
            : "You have no publication associations yet. Use Manual Submit or Discovery Import to add publications."}
        </div>
      ) : isDismissedView ? (
        <div className="space-y-3">
          {dismissedData.results.map((item) => {
            if (!item?.publication_id) return null;
            const itemKey = `${item.publication_id}-${item.author_position}`;
            const isBusy = busyId === itemKey;
            const actionLabel =
              item.action === "REJECTED"
                ? "Rejected"
                : item.action === "UNCLAIMED"
                ? "Unclaimed"
                : "Previously dismissed";
            const actionStyle =
              item.action === "REJECTED"
                ? "bg-rose-50 text-rose-700 border-rose-200"
                : item.action === "UNCLAIMED"
                ? "bg-amber-50 text-amber-700 border-amber-200"
                : "bg-slate-100 text-slate-700 border-slate-300";
            const isConfirming = confirmReaddKey === itemKey;

            return (
              <div
                key={itemKey}
                className="bg-white rounded-xl border border-slate-200 p-5 space-y-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className={`px-2 py-0.5 rounded border text-xs font-semibold ${actionStyle}`}>
                        {actionLabel}
                      </span>
                      <span className="text-xs text-slate-500">
                        Original position #{item.author_position} ({item.author_name})
                      </span>
                    </div>
                    <div className="text-base font-semibold text-slate-900">
                      <Link
                        to={`/publications/${item.publication_id}`}
                        className="hover:text-indigo-600"
                      >
                        {item.title}
                      </Link>
                    </div>
                    <div className="text-xs text-slate-500">
                      {item.publication_year}
                      {item.venue_name ? ` • ${item.venue_name}` : ""}
                      {item.doi ? ` • DOI: ${item.doi}` : ""}
                      {item.paper_url && (
                        <>
                          {" • "}
                          <a
                            href={item.paper_url}
                            target="_blank"
                            rel="noreferrer"
                            className="text-indigo-600 hover:underline"
                          >
                            External Link
                          </a>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {!item.is_position_occupied && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => setConfirmReaddKey(isConfirming ? null : itemKey)}
                        className="px-3 py-1.5 rounded-md text-xs font-medium bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {isBusy ? "Re-adding..." : isConfirming ? "Cancel" : "Re-add"}
                      </button>
                    )}
                  </div>
                </div>

                {item.is_position_occupied && (
                  <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded px-3 py-2">
                    Your original author position is currently occupied. You can re-add this publication after the current faculty member unclaims that position.
                  </p>
                )}

                {isConfirming && !item.is_position_occupied && (
                  <div className="rounded-lg border border-indigo-200 bg-indigo-50 p-3 text-xs flex flex-wrap items-center justify-between gap-2">
                    <span className="text-indigo-900">
                      Confirm restoring your association at your original position{" "}
                      <strong>#{item.author_position}</strong> ({item.author_name})?
                    </span>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => setConfirmReaddKey(null)}
                        className="px-3 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleReaddDismissed(item)}
                        className="px-3 py-1.5 rounded bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {isBusy ? "Confirming..." : "Confirm Re-add"}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="space-y-3">
          {assocData.results.map((assoc) => {
            const pub = assoc?.publication;
            if (!pub?.id) return null;
            const isBusy = busyId === pub.id;

            return (
              <div
                key={assoc.id}
                className="bg-white rounded-xl border border-slate-200 p-5 space-y-3"
              >
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 flex-wrap">
                      <StatusBadge
                        status={assoc.approval_status}
                        isRemoved={assoc.is_removed}
                      />
                      <span className="text-xs text-slate-500">
                        Position #{assoc.author_position} ({assoc.author_name})
                      </span>
                      {assoc.is_publicly_visible && (
                        <span className="text-xs text-emerald-700 font-medium">
                          Publicly Visible
                        </span>
                      )}
                    </div>
                    <Link
                      to={`/publications/${pub.id}`}
                      className="block text-base font-semibold text-slate-900 hover:text-indigo-600"
                    >
                      {pub.title}
                    </Link>
                    <div className="text-xs text-slate-500">
                      {pub.publication_year}
                      {pub.venue_name ? ` • ${pub.venue_name}` : ""}
                      {pub.doi ? ` • DOI: ${pub.doi}` : ""}
                    </div>
                    {Array.isArray(pub.authors) && pub.authors.length > 0 && (
                      <div className="text-xs text-slate-600">
                        Authors:{" "}
                        {pub.authors
                          .map((a) => `${a.author_position}. ${a.author_name}`)
                          .join(", ")}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-2 shrink-0">
                    {(assoc.approval_status === "PENDING" ||
                      assoc.approval_status === "REJECTED") &&
                      !assoc.is_removed && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() =>
                          handleAction(pub.id, publicationsApi.approveAssociation, "approved")
                        }
                        className="px-3 py-1.5 rounded-md text-xs font-medium bg-emerald-600 text-white hover:bg-emerald-700 disabled:opacity-50"
                      >
                        Approve
                      </button>
                    )}
                    {assoc.approval_status === "PENDING" && !assoc.is_removed && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() =>
                          handleAction(pub.id, publicationsApi.rejectAssociation, "rejected")
                        }
                        className="px-3 py-1.5 rounded-md text-xs font-medium bg-rose-600 text-white hover:bg-rose-700 disabled:opacity-50"
                      >
                        Reject
                      </button>
                    )}
                    {!assoc.is_removed ? (
                      <button
                        type="button"
                        disabled={isBusy}
                        title="This publication will no longer appear on your public profile. Your author position remains assigned to you."
                        onClick={() =>
                          handleAction(pub.id, publicationsApi.removeAssociation, "hidden from your profile")
                        }
                        className="px-3 py-1.5 rounded-md text-xs font-medium border border-slate-300 text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                      >
                        Hide from Profile
                      </button>
                    ) : (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() =>
                          handleAction(pub.id, publicationsApi.restoreAssociation, "restored to your profile")
                        }
                        className="px-3 py-1.5 rounded-md text-xs font-medium border border-indigo-300 text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
                      >
                        Restore to Profile
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setCorrectingPubId(null);
                        setConfirmUnclaimPubId(confirmUnclaimPubId === pub.id ? null : pub.id);
                      }}
                      className="px-3 py-1.5 rounded-md text-xs font-medium border border-rose-300 text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                    >
                      Unclaim — This is not my paper
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmUnclaimPubId(null);
                        setCorrectingPubId(correctingPubId === pub.id ? null : pub.id);
                      }}
                      className="px-3 py-1.5 rounded-md text-xs font-medium border border-slate-300 text-slate-700 hover:bg-slate-50"
                    >
                      {correctingPubId === pub.id ? "Close Position" : "Correct Position"}
                    </button>
                  </div>
                </div>

                {!assoc.is_removed ? (
                  <p className="text-xs text-slate-500">
                    Hide keeps your author position assigned to you while removing it from your public profile.
                  </p>
                ) : (
                  <p className="text-xs text-slate-500">
                    This publication will no longer appear on your public profile. Your author position remains assigned to you.
                  </p>
                )}

                {confirmUnclaimPubId === pub.id && (
                  <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs space-y-2">
                    <p className="text-rose-900">
                      This removes your association and releases this author position for the correct faculty member. You will not be automatically suggested for this position again.
                    </p>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => setConfirmUnclaimPubId(null)}
                        className="px-3 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={async () => {
                          setConfirmUnclaimPubId(null);
                          await handleAction(pub.id, publicationsApi.unclaimAssociation, "unclaimed");
                        }}
                        className="px-3 py-1.5 rounded bg-rose-600 text-white font-medium hover:bg-rose-700 disabled:opacity-50"
                      >
                        Confirm Unclaim
                      </button>
                    </div>
                  </div>
                )}

                {correctingPubId === pub.id && (
                  <CorrectAuthorPositionPanel
                    publicationId={pub.id}
                    association={assoc}
                    onCancel={() => setCorrectingPubId(null)}
                    onSuccess={async () => {
                      setCorrectingPubId(null);
                      setSuccess("Author position updated.");
                      await loadAssociations();
                    }}
                  />
                )}
              </div>
            );
          })}
        </div>
      )}

      <PaginationControls
        count={activeData.count}
        page={page}
        pageSize={FACULTY_PUB_PAGE_SIZE}
        hasNext={Boolean(activeData.next)}
        hasPrevious={Boolean(activeData.previous)}
        onPageChange={setPage}
      />
    </div>
  );
}
