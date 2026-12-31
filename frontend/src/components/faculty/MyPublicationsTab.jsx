import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { facultyApi, publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";
import PaginationControls from "../PaginationControls.jsx";
import EnrichmentSummaryPanel from "../publications/EnrichmentSummaryPanel.jsx";
import CorrectAuthorPositionPanel from "./CorrectAuthorPositionPanel.jsx";
import {
  EMPTY_PAGE,
  VENUE_TYPE_OPTIONS as VENUE_TYPES,
  isInvalidPageError,
  normalizePage as normalizePageResponse,
} from "../../utils/constants.js";

const FACULTY_PUB_PAGE_SIZE = 10;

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
  const [editingPubId, setEditingPubId] = useState(null);
  const [correctingPubId, setCorrectingPubId] = useState(null);
  const [confirmUnclaimPubId, setConfirmUnclaimPubId] = useState(null);
  const [confirmReaddKey, setConfirmReaddKey] = useState(null);
  const [editForm, setEditForm] = useState({});
  const [savingEdit, setSavingEdit] = useState(false);
  const [enrichingPubId, setEnrichingPubId] = useState(null);
  const [enrichResultByPubId, setEnrichResultByPubId] = useState({});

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

  const openEditor = (pub) => {
    setEditingPubId(pub.id);
    setEditForm({
      title: pub.title || "",
      doi: pub.doi || "",
      abstract: pub.abstract || "",
      publication_year: pub.publication_year ?? "",
      publication_date: pub.publication_date || "",
      venue_name: pub.venue_name || "",
      venue_type: pub.venue_type || "",
      publisher: pub.publisher || "",
      keywords: Array.isArray(pub.keywords) ? pub.keywords.join(", ") : "",
      paper_url: pub.paper_url || "",
      source_url: pub.source_url || "",
    });
  };

  const handleSaveMetadata = async (e, pubId) => {
    e.preventDefault();
    setSavingEdit(true);
    setError("");
    setSuccess("");
    try {
      const payload = {
        title: editForm.title,
        doi: editForm.doi.trim() || null,
        abstract: editForm.abstract.trim() || null,
        publication_year: Number(editForm.publication_year),
        publication_date: editForm.publication_date.trim() || null,
        venue_name: editForm.venue_name.trim() || null,
        venue_type: editForm.venue_type || null,
        publisher: editForm.publisher.trim() || null,
        keywords: editForm.keywords
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        paper_url: editForm.paper_url.trim() || null,
        source_url: editForm.source_url.trim(),
      };
      await publicationsApi.updateMetadata(pubId, payload);
      setSuccess("Shared publication metadata updated.");
      setEditingPubId(null);
      await loadAssociations();
    } catch (err) {
      setError(err.message || "Failed to update publication metadata.");
    } finally {
      setSavingEdit(false);
    }
  };

  const handleApplyEnrichmentResult = async (pub, res) => {
    setEnrichResultByPubId((prev) => ({ ...prev, [pub.id]: res }));
    if (Array.isArray(res?.updated_fields) && res.updated_fields.length > 0) {
      setSuccess(
        `Updated ${res.updated_fields.length} missing metadata field(s) for "${pub.title}".`
      );
      if (editingPubId === pub.id && res.publication) {
        setEditForm((prev) => {
          const next = { ...prev };
          for (const field of res.updated_fields) {
            const updatedVal = res.publication[field];
            next[field] =
              field === "keywords"
                ? Array.isArray(updatedVal)
                  ? updatedVal.join(", ")
                  : ""
                : updatedVal ?? "";
          }
          return next;
        });
      }
      await loadAssociations();
    }
  };

  const handleFindMissingMetadata = async (pub) => {
    setEnrichingPubId(pub.id);
    setError("");
    setSuccess("");
    try {
      const res = await publicationsApi.enrichMissingMetadata(pub.id);
      await handleApplyEnrichmentResult(pub, res);
    } catch (err) {
      setError(err.message || "Failed to discover missing metadata.");
    } finally {
      setEnrichingPubId(null);
    }
  };

  const handleApproveEnrichmentFields = async (pub, approvedFields, provider) => {
    setEnrichingPubId(pub.id);
    setError("");
    setSuccess("");
    try {
      const res = await publicationsApi.enrichMissingMetadata(pub.id, {
        approved_fields: approvedFields,
        provider,
      });
      await handleApplyEnrichmentResult(pub, res);
    } catch (err) {
      setError(err.message || "Failed to apply approved metadata.");
    } finally {
      setEnrichingPubId(null);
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
                setEditingPubId(null);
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
            const isEditing = editingPubId === pub.id;
            const isEnriching = enrichingPubId === pub.id;
            const enrichResult = enrichResultByPubId[pub.id];

  return (
              <div
                key={assoc.id}
                className="rl-card p-5 sm:p-6 space-y-3"
              >
                <div className="flex flex-col lg:flex-row lg:items-stretch lg:justify-between gap-4 lg:gap-6">
                  <div className="min-w-0 flex-1 flex flex-col justify-between gap-2">
                    <div className="space-y-1.5">
                      <div className="flex items-center gap-2 flex-wrap">
                        <StatusBadge
                          status={assoc.approval_status}
                          isRemoved={assoc.is_removed}
                        />
                        <span className="text-xs text-rl-ink-muted">
                          Position #{assoc.author_position} ({assoc.author_name})
                        </span>
                        {assoc.is_publicly_visible && (
                          <span className="text-xs text-rl-sage-ink font-semibold">
                            Publicly Visible
                          </span>
                        )}
                      </div>
                      <Link
                        to={`/publications/${pub.id}`}
                        className="block font-display text-lg leading-snug font-semibold text-rl-navy hover:text-rl-teal transition-colors break-words"
                      >
                        {pub.title}
                      </Link>
                      <div className="text-xs text-rl-ink-muted leading-relaxed break-words rl-tabular">
                        {pub.publication_year}
                        {pub.venue_name ? ` • ${pub.venue_name}` : ""}
                        {pub.doi ? ` • DOI: ${pub.doi}` : ""}
                      </div>
                      {Array.isArray(pub.authors) && pub.authors.length > 0 && (
                        <div className="text-xs text-rl-ink-secondary leading-relaxed">
                          Authors:{" "}
                          {pub.authors
                            .map((a) => `${a.author_position}. ${a.author_name}`)
                            .join(", ")}
                        </div>
                      )}
                      {pub.abstract && (
                        <p className="text-xs text-rl-ink-secondary leading-relaxed line-clamp-3 pt-0.5">
                          <span className="font-semibold text-rl-navy">Abstract:</span>{" "}
                          {pub.abstract}
                        </p>
                      )}
                    </div>

                    {!assoc.is_removed ? (
                      <p className="text-xs text-rl-ink-muted pt-1">
                        Hide keeps your author position assigned to you while removing it from your public profile.
                      </p>
                    ) : (
                      <p className="text-xs text-rl-ink-muted pt-1">
                        This publication will no longer appear on your public profile. Your author position remains assigned to you.
                      </p>
                    )}
                  </div>

                  <div className="shrink-0 w-full lg:w-60 pt-3 lg:pt-0 lg:pl-6 border-t lg:border-t-0 lg:border-l border-rl-border grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:flex lg:flex-col lg:justify-center gap-2">
                    {(assoc.approval_status === "PENDING" ||
                      assoc.approval_status === "REJECTED") &&
                      !assoc.is_removed && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() =>
                          handleAction(pub.id, publicationsApi.approveAssociation, "approved")
                        }
                        className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-semibold text-center bg-rl-sage-ink text-white hover:bg-emerald-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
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
                        className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-semibold text-center bg-rl-crimson text-white hover:bg-rose-800 focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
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
                        className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-medium text-center border border-rl-border-strong bg-rl-surface text-rl-ink hover:bg-rl-surface-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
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
                        className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-medium text-center border border-rl-teal-border bg-rl-surface text-rl-teal-ink hover:bg-rl-teal-soft focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
                      >
                        Restore to Profile
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => {
                        setEditingPubId(null);
                        setCorrectingPubId(null);
                        setConfirmUnclaimPubId(confirmUnclaimPubId === pub.id ? null : pub.id);
                      }}
                      className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-medium text-center border border-rl-crimson-border bg-rl-surface text-rl-crimson hover:bg-rl-crimson-soft focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
                    >
                      Unclaim — This is not my paper
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEditingPubId(null);
                        setConfirmUnclaimPubId(null);
                        setCorrectingPubId(correctingPubId === pub.id ? null : pub.id);
                      }}
                      className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-medium text-center border border-rl-border-strong bg-rl-surface text-rl-ink hover:bg-rl-surface-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 transition-colors"
                    >
                      {correctingPubId === pub.id ? "Close Position" : "Correct Position"}
                    </button>
                    <button
                      type="button"
                      disabled={isBusy || isEnriching}
                      onClick={() => handleFindMissingMetadata(pub)}
                      className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-semibold text-center border border-rl-teal-border bg-rl-teal-soft text-rl-teal-ink hover:bg-indigo-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 disabled:opacity-50 transition-colors"
                    >
                      {isEnriching ? "Finding Metadata..." : "Find Missing Metadata"}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setCorrectingPubId(null);
                        setConfirmUnclaimPubId(null);
                        if (isEditing) setEditingPubId(null);
                        else openEditor(pub);
                      }}
                      className="w-full min-h-[34px] px-3 py-1.5 rounded-md text-xs font-medium text-center border border-rl-border-strong bg-rl-surface text-rl-ink hover:bg-rl-surface-muted focus-visible:outline focus-visible:outline-2 focus-visible:outline-rl-teal focus-visible:outline-offset-2 transition-colors"
                    >
                      {isEditing ? "Cancel Edit" : "Edit Metadata"}
                    </button>
                  </div>
                </div>

                {enrichResult && (
                  <EnrichmentSummaryPanel
                    result={enrichResult}
                    approving={isEnriching}
                    onApproveFields={(approvedFields, provider) =>
                      handleApproveEnrichmentFields(pub, approvedFields, provider)
                    }
                    onDismiss={() =>
                      setEnrichResultByPubId((prev) => {
                        const next = { ...prev };
                        delete next[pub.id];
                        return next;
                      })
                    }
                  />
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

                {isEditing && (
                  <form
                    onSubmit={(e) => handleSaveMetadata(e, pub.id)}
                    className="border-t border-slate-200 pt-4 grid grid-cols-1 md:grid-cols-2 gap-3 text-sm"
                  >
                    <p className="md:col-span-2 text-xs text-slate-500">
                      Changes update the shared canonical publication record for all co-authors. Search embeddings sync automatically after saving.
                    </p>
                    <div className="md:col-span-2">
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Title *
                      </label>
                      <input
                        type="text"
                        required
                        disabled={savingEdit}
                        value={editForm.title}
                        onChange={(e) => setEditForm((f) => ({ ...f, title: e.target.value }))}
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        DOI
                      </label>
                      <input
                        type="text"
                        disabled={savingEdit}
                        value={editForm.doi}
                        onChange={(e) => setEditForm((f) => ({ ...f, doi: e.target.value }))}
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Publication Year *
                      </label>
                      <input
                        type="number"
                        min="1"
                        required
                        disabled={savingEdit}
                        value={editForm.publication_year}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, publication_year: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Venue Name
                      </label>
                      <input
                        type="text"
                        disabled={savingEdit}
                        value={editForm.venue_name}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, venue_name: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Venue Type
                      </label>
                      <select
                        disabled={savingEdit}
                        value={editForm.venue_type}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, venue_type: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white"
                      >
                        {VENUE_TYPES.map((vt) => (
                          <option key={vt || "none"} value={vt}>
                            {vt || "Unspecified"}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Publisher
                      </label>
                      <input
                        type="text"
                        disabled={savingEdit}
                        value={editForm.publisher}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, publisher: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Publication Date (YYYY-MM-DD)
                      </label>
                      <input
                        type="date"
                        disabled={savingEdit}
                        value={editForm.publication_date}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, publication_date: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Paper URL
                      </label>
                      <input
                        type="url"
                        disabled={savingEdit}
                        value={editForm.paper_url}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, paper_url: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Source URL
                      </label>
                      <input
                        type="text"
                        disabled={savingEdit}
                        value={editForm.source_url}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, source_url: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div className="md:col-span-2">
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Keywords (comma-separated)
                      </label>
                      <input
                        type="text"
                        disabled={savingEdit}
                        value={editForm.keywords}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, keywords: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div className="md:col-span-2">
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Abstract
                      </label>
                      <textarea
                        rows={3}
                        disabled={savingEdit}
                        value={editForm.abstract}
                        onChange={(e) =>
                          setEditForm((f) => ({ ...f, abstract: e.target.value }))
                        }
                        className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
                      />
                    </div>
                    <div className="md:col-span-2 flex justify-end gap-2">
                      <button
                        type="button"
                        disabled={savingEdit}
                        onClick={() => setEditingPubId(null)}
                        className="px-3 py-1.5 rounded-lg border border-slate-300 text-slate-700 disabled:opacity-50"
                      >
                        Cancel
                      </button>
                      <button
                        type="submit"
                        disabled={savingEdit}
                        className="px-4 py-1.5 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {savingEdit ? "Saving..." : "Save Shared Metadata"}
                      </button>
                    </div>
                  </form>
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
