import { useCallback, useEffect, useState } from "react";
import { adminFacultyApi, publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";
import PaginationControls from "../PaginationControls.jsx";
import EnrichmentSummaryPanel from "../publications/EnrichmentSummaryPanel.jsx";

const VENUE_TYPES = ["", "JOURNAL", "CONFERENCE", "BOOK_CHAPTER", "PATENT", "OTHER"];
const VISIBILITY_OPTIONS = [
  { value: "", label: "All Visibility" },
  { value: "PUBLIC", label: "Public" },
  { value: "NON_PUBLIC", label: "Non-public" },
];
const APPROVAL_OPTIONS = [
  { value: "", label: "All Author States" },
  { value: "PENDING", label: "Pending" },
  { value: "APPROVED", label: "Approved" },
  { value: "REJECTED", label: "Rejected" },
  { value: "UNCLAIMED", label: "Unclaimed" },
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

function buildMetadataForm(pub) {
  return {
    title: pub?.title || "",
    doi: pub?.doi || "",
    publication_year: pub?.publication_year ?? "",
    publication_date: pub?.publication_date || "",
    venue_name: pub?.venue_name || "",
    venue_type: pub?.venue_type || "",
    publisher: pub?.publisher || "",
    paper_url: pub?.paper_url || "",
    source_url: pub?.source_url || "",
    keywords: Array.isArray(pub?.keywords) ? pub.keywords.join(", ") : "",
    abstract: pub?.abstract || "",
  };
}

function AssociationBadge({ author }) {
  if (!author.faculty_id) {
    return (
      <span className="px-2 py-0.5 rounded border text-xs font-medium bg-slate-100 text-slate-600 border-slate-200">
        UNCLAIMED
      </span>
    );
  }
  const styles = {
    APPROVED: "bg-emerald-50 text-emerald-700 border-emerald-200",
    PENDING: "bg-amber-50 text-amber-700 border-amber-200",
    REJECTED: "bg-rose-50 text-rose-700 border-rose-200",
  };
  return (
    <span className="inline-flex items-center gap-1.5 flex-wrap">
      <span
        className={`px-2 py-0.5 rounded border text-xs font-semibold ${styles[author.approval_status] || "bg-slate-100 text-slate-700 border-slate-200"
          }`}
      >
        {author.approval_status}
      </span>
      {author.is_removed && (
        <span className="px-2 py-0.5 rounded border text-xs font-semibold bg-slate-100 text-slate-600 border-slate-300">
          HIDDEN
        </span>
      )}
    </span>
  );
}

export default function AdminPublicationManagementPanel({ isSuperAdmin }) {
  const [filters, setFilters] = useState({
    q: "",
    year: "",
    venue_type: "",
    visibility: "",
    approval_status: "",
  });
  const [appliedFilters, setAppliedFilters] = useState({
    q: "",
    year: "",
    venue_type: "",
    visibility: "",
    approval_status: "",
  });
  const [page, setPage] = useState(1);
  const [pubData, setPubData] = useState(EMPTY_PAGE);
  const [loadingList, setLoadingList] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const [selectedPub, setSelectedPub] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [busy, setBusy] = useState(false);

  // Metadata edit form
  const [metaForm, setMetaForm] = useState(buildMetadataForm(null));
  const [enriching, setEnriching] = useState(false);
  const [enrichResult, setEnrichResult] = useState(null);

  // Author list local order & inline actions
  const [orderedAuthors, setOrderedAuthors] = useState([]);
  const [orderDirty, setOrderDirty] = useState(false);
  const [newAuthorName, setNewAuthorName] = useState("");
  const [editingAuthorId, setEditingAuthorId] = useState(null);
  const [editingAuthorName, setEditingAuthorName] = useState("");

  // Assign faculty state
  const [assigningAuthorId, setAssigningAuthorId] = useState(null);
  const [facultyQuery, setFacultyQuery] = useState("");
  const [facultyOptions, setFacultyOptions] = useState([]);
  const [selectedFacultyId, setSelectedFacultyId] = useState("");
  const [loadingFaculty, setLoadingFaculty] = useState(false);

  // Reassign & Swap & Confirmations
  const [reassignSourceId, setReassignSourceId] = useState(null);
  const [reassignTargetId, setReassignTargetId] = useState("");
  const [swapAuthorA, setSwapAuthorA] = useState("");
  const [swapAuthorB, setSwapAuthorB] = useState("");
  const [confirmSwap, setConfirmSwap] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [confirmReleaseId, setConfirmReleaseId] = useState(null);

  const loadList = useCallback(async () => {
    setLoadingList(true);
    setError("");
    try {
      const params = { page };
      if (appliedFilters.q.trim()) params.q = appliedFilters.q.trim();
      if (appliedFilters.year.trim()) params.year = appliedFilters.year.trim();
      if (appliedFilters.venue_type) params.venue_type = appliedFilters.venue_type;
      if (appliedFilters.visibility) params.visibility = appliedFilters.visibility;
      if (appliedFilters.approval_status) params.approval_status = appliedFilters.approval_status;
      const res = await publicationsApi.listAdmin(params);
      setPubData(normalizePage(res));
    } catch (err) {
      setError(err.message || "Failed to load admin publications.");
    } finally {
      setLoadingList(false);
    }
  }, [page, appliedFilters]);

  useEffect(() => {
    loadList();
  }, [loadList]);

  const syncSelectedPub = (pub, { preserveEnrichResult = false } = {}) => {
    setSelectedPub(pub);
    setMetaForm(buildMetadataForm(pub));
    setOrderedAuthors(Array.isArray(pub?.authors) ? pub.authors : []);
    setOrderDirty(false);
    setEditingAuthorId(null);
    setAssigningAuthorId(null);
    setReassignSourceId(null);
    setConfirmDeleteId(null);
    setConfirmReleaseId(null);
    setConfirmSwap(false);
    setSwapAuthorA("");
    setSwapAuthorB("");
    if (!preserveEnrichResult) {
      setEnrichResult(null);
    }
  };

  const openPublication = async (pubId) => {
    setLoadingDetail(true);
    setError("");
    setSuccess("");
    try {
      const detail = await publicationsApi.getAdminDetail(pubId);
      syncSelectedPub(detail);
    } catch (err) {
      setError(err.message || "Failed to load publication detail.");
    } finally {
      setLoadingDetail(false);
    }
  };

  const runMutation = async (fn, successMsg) => {
    setBusy(true);
    setError("");
    setSuccess("");
    try {
      const updated = await fn();
      syncSelectedPub(updated);
      setSuccess(successMsg);
      await loadList();
    } catch (err) {
      setError(err.message || "Operation failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveMetadata = (e) => {
    e.preventDefault();
    if (!selectedPub) return;
    const payload = {
      title: metaForm.title,
      doi: metaForm.doi.trim() || null,
      publication_year: Number(metaForm.publication_year),
      publication_date: metaForm.publication_date.trim() || null,
      venue_name: metaForm.venue_name.trim() || null,
      venue_type: metaForm.venue_type || null,
      publisher: metaForm.publisher.trim() || null,
      paper_url: metaForm.paper_url.trim() || null,
      source_url: metaForm.source_url.trim(),
      keywords: metaForm.keywords
        .split(",")
        .map((k) => k.trim())
        .filter(Boolean),
      abstract: metaForm.abstract.trim() || null,
    };
    runMutation(
      () => publicationsApi.updateAdminMetadata(selectedPub.id, payload),
      "Canonical publication metadata updated."
    );
  };

  const handleFindMissingMetadata = async () => {
    if (!selectedPub) return;
    setEnriching(true);
    setError("");
    setSuccess("");
    try {
      const res = await publicationsApi.enrichMissingMetadata(selectedPub.id);
      setEnrichResult(res);
      if (Array.isArray(res?.updated_fields) && res.updated_fields.length > 0 && res.publication) {
        syncSelectedPub(res.publication, { preserveEnrichResult: true });
        setSuccess(
          `Discovered and updated ${res.updated_fields.length} missing metadata field(s).`
        );
        await loadList();
      }
    } catch (err) {
      setError(err.message || "Failed to discover missing metadata.");
    } finally {
      setEnriching(false);
    }
  };

  const handleApproveEnrichmentFields = async (approvedFields, provider) => {
    if (!selectedPub) return;
    setEnriching(true);
    setError("");
    setSuccess("");
    try {
      const res = await publicationsApi.enrichMissingMetadata(selectedPub.id, {
        approved_fields: approvedFields,
        provider,
      });
      setEnrichResult(res);
      if (Array.isArray(res?.updated_fields) && res.updated_fields.length > 0 && res.publication) {
        syncSelectedPub(res.publication, { preserveEnrichResult: true });
        setSuccess(
          `Applied ${res.updated_fields.length} approved metadata field(s).`
        );
        await loadList();
      }
    } catch (err) {
      setError(err.message || "Failed to apply approved metadata.");
    } finally {
      setEnriching(false);
    }
  };

  const handleSearchFaculty = async (qValue) => {
    setFacultyQuery(qValue);
    setLoadingFaculty(true);
    try {
      const res = await adminFacultyApi.list({ q: qValue.trim(), is_active: "true" });
      setFacultyOptions(Array.isArray(res?.results) ? res.results : []);
    } catch {
      setFacultyOptions([]);
    } finally {
      setLoadingFaculty(false);
    }
  };

  const openAssignPanel = async (authorId) => {
    setAssigningAuthorId(authorId);
    setSelectedFacultyId("");
    setFacultyQuery("");
    await handleSearchFaculty("");
  };

  const moveAuthor = (index, delta) => {
    const targetIdx = index + delta;
    if (targetIdx < 0 || targetIdx >= orderedAuthors.length) return;
    const next = [...orderedAuthors];
    const [moved] = next.splice(index, 1);
    next.splice(targetIdx, 0, moved);
    setOrderedAuthors(next);
    setOrderDirty(true);
  };

  const claimedAuthors = orderedAuthors.filter((a) => Boolean(a.faculty_id));
  const unclaimedAuthors = orderedAuthors.filter((a) => !a.faculty_id);
  const canEdit = Boolean(selectedPub?.is_manageable);

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Publication Management</h2>
          <p className="text-xs text-slate-500">
            {isSuperAdmin
              ? "Institution-wide canonical metadata, author-list ordering, faculty associations, and conflict resolution."
              : "Manage publications belonging exclusively to your department. Cross-department or unlinked records are read-only."}
          </p>
        </div>
      </div>

      <AlertBanner message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      <form
        onSubmit={(e) => {
          e.preventDefault();
          setPage(1);
          setAppliedFilters({ ...filters });
        }}
        className="grid grid-cols-1 md:grid-cols-6 gap-2 text-sm"
      >
        <input
          type="text"
          value={filters.q}
          onChange={(e) => setFilters((f) => ({ ...f, q: e.target.value }))}
          placeholder="Search title, DOI, venue, author..."
          className="md:col-span-2 rounded-lg border border-slate-300 px-3 py-1.5"
        />
        <input
          type="number"
          min="1"
          value={filters.year}
          onChange={(e) => setFilters((f) => ({ ...f, year: e.target.value }))}
          placeholder="Year"
          className="rounded-lg border border-slate-300 px-3 py-1.5"
        />
        <select
          value={filters.venue_type}
          onChange={(e) => setFilters((f) => ({ ...f, venue_type: e.target.value }))}
          className="rounded-lg border border-slate-300 px-3 py-1.5 bg-white"
        >
          {VENUE_TYPES.map((vt) => (
            <option key={vt || "all"} value={vt}>
              {vt || "All Venues"}
            </option>
          ))}
        </select>
        <select
          value={filters.visibility}
          onChange={(e) => setFilters((f) => ({ ...f, visibility: e.target.value }))}
          className="rounded-lg border border-slate-300 px-3 py-1.5 bg-white"
        >
          {VISIBILITY_OPTIONS.map((opt) => (
            <option key={opt.value || "all"} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        <div className="flex gap-2">
          <select
            value={filters.approval_status}
            onChange={(e) => setFilters((f) => ({ ...f, approval_status: e.target.value }))}
            className="flex-1 rounded-lg border border-slate-300 px-2 py-1.5 bg-white"
          >
            {APPROVAL_OPTIONS.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          <button
            type="submit"
            className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700"
          >
            Filter
          </button>
        </div>
      </form>

      {loadingList ? (
        <p className="text-sm text-slate-500">Loading publications...</p>
      ) : pubData.results.length === 0 ? (
        <p className="text-sm text-slate-500">No publications match the current filters.</p>
      ) : (
        <div className="divide-y divide-slate-200 border border-slate-200 rounded-lg">
          {pubData.results.map((pub) => {
            const isSelected = selectedPub?.id === pub.id;
            return (
              <div
                key={pub.id}
                className={`p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${isSelected ? "bg-indigo-50/50" : "bg-white"
                  }`}
              >
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="font-medium text-sm text-slate-900">{pub.title}</span>
                    {pub.is_cross_department && (
                      <span className="px-2 py-0.5 rounded bg-amber-50 border border-amber-200 text-amber-800 text-xs font-medium">
                        Cross-Department
                      </span>
                    )}
                    {!pub.is_manageable && (
                      <span className="px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-600 text-xs font-medium">
                        Read-Only
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-slate-500">
                    {pub.publication_year}
                    {pub.venue_name ? ` • ${pub.venue_name}` : ""}
                    {pub.doi ? ` • DOI: ${pub.doi}` : ""}
                    {Array.isArray(pub.departments) && pub.departments.length > 0
                      ? ` • Depts: ${pub.departments.map((d) => d.code).join(", ")}`
                      : ""}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => openPublication(pub.id)}
                  className="self-start sm:self-center px-3 py-1.5 rounded-md text-xs font-medium border border-indigo-300 text-indigo-700 hover:bg-indigo-50"
                >
                  {isSelected ? "Reload" : pub.is_manageable ? "Manage" : "Inspect"}
                </button>
              </div>
            );
          })}
        </div>
      )}

      <PaginationControls
        count={pubData.count}
        page={page}
        pageSize={10}
        hasNext={Boolean(pubData.next)}
        hasPrevious={Boolean(pubData.previous)}
        onPageChange={setPage}
      />

      {loadingDetail && <p className="text-sm text-slate-500">Loading publication detail...</p>}

      {selectedPub && (
        <div className="border-t border-slate-200 pt-5 space-y-6">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Managing: {selectedPub.title}
              </h3>
              <p className="text-xs text-slate-500">
                ID: {selectedPub.id}
                {!canEdit &&
                  " • Read-only for Department Admin (requires Super Admin for cross-department or unlinked publications)."}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setSelectedPub(null)}
              className="px-3 py-1 rounded border border-slate-300 text-xs text-slate-700 hover:bg-slate-50"
            >
              Close
            </button>
          </div>

          <form
            onSubmit={handleSaveMetadata}
            className="bg-slate-50 rounded-lg border border-slate-200 p-4 grid grid-cols-1 md:grid-cols-2 gap-3 text-sm"
          >
            <div className="md:col-span-2 font-semibold text-slate-800">
              Canonical Metadata
            </div>
            <div className="md:col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">Title *</label>
              <input
                type="text"
                required
                disabled={!canEdit || busy}
                value={metaForm.title}
                onChange={(e) => setMetaForm((f) => ({ ...f, title: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">DOI</label>
              <input
                type="text"
                disabled={!canEdit || busy}
                value={metaForm.doi}
                onChange={(e) => setMetaForm((f) => ({ ...f, doi: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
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
                disabled={!canEdit || busy}
                value={metaForm.publication_year}
                onChange={(e) =>
                  setMetaForm((f) => ({ ...f, publication_year: e.target.value }))
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Venue Name</label>
              <input
                type="text"
                disabled={!canEdit || busy}
                value={metaForm.venue_name}
                onChange={(e) => setMetaForm((f) => ({ ...f, venue_name: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Venue Type</label>
              <select
                disabled={!canEdit || busy}
                value={metaForm.venue_type}
                onChange={(e) => setMetaForm((f) => ({ ...f, venue_type: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              >
                {VENUE_TYPES.map((vt) => (
                  <option key={vt || "none"} value={vt}>
                    {vt || "Unspecified"}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Publisher</label>
              <input
                type="text"
                disabled={!canEdit || busy}
                value={metaForm.publisher}
                onChange={(e) => setMetaForm((f) => ({ ...f, publisher: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Publication Date
              </label>
              <input
                type="date"
                disabled={!canEdit || busy}
                value={metaForm.publication_date}
                onChange={(e) =>
                  setMetaForm((f) => ({ ...f, publication_date: e.target.value }))
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Paper URL</label>
              <input
                type="url"
                disabled={!canEdit || busy}
                value={metaForm.paper_url}
                onChange={(e) => setMetaForm((f) => ({ ...f, paper_url: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Source URL</label>
              <input
                type="url"
                disabled={!canEdit || busy}
                value={metaForm.source_url}
                onChange={(e) => setMetaForm((f) => ({ ...f, source_url: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">
                Keywords (comma-separated)
              </label>
              <input
                type="text"
                disabled={!canEdit || busy}
                value={metaForm.keywords}
                onChange={(e) => setMetaForm((f) => ({ ...f, keywords: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            <div className="md:col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">Abstract</label>
              <textarea
                rows={3}
                disabled={!canEdit || busy}
                value={metaForm.abstract}
                onChange={(e) => setMetaForm((f) => ({ ...f, abstract: e.target.value }))}
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:bg-slate-100"
              />
            </div>
            {canEdit && (
              <div className="md:col-span-2 flex flex-wrap items-center justify-end gap-2">
                <button
                  type="button"
                  disabled={busy || enriching}
                  onClick={handleFindMissingMetadata}
                  className="px-4 py-1.5 rounded-lg border border-indigo-300 bg-indigo-50 text-indigo-700 font-medium hover:bg-indigo-100 disabled:opacity-50"
                >
                  {enriching ? "Finding Metadata..." : "Find Missing Metadata"}
                </button>
                <button
                  type="submit"
                  disabled={busy || enriching}
                  className="px-4 py-1.5 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700 disabled:opacity-50"
                >
                  {busy ? "Saving..." : "Save Canonical Metadata"}
                </button>
              </div>
            )}
            {enrichResult && (
              <div className="md:col-span-2">
                <EnrichmentSummaryPanel
                  result={enrichResult}
                  approving={enriching}
                  onApproveFields={handleApproveEnrichmentFields}
                  onDismiss={() => setEnrichResult(null)}
                />
              </div>
            )}
          </form>

          {/* Authors & Associations */}
          <div className="space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <h4 className="text-sm font-semibold text-slate-900">
                Canonical Authors &amp; Faculty Associations
              </h4>
              {canEdit && orderDirty && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      setOrderedAuthors(selectedPub.authors || []);
                      setOrderDirty(false);
                    }}
                    className="px-3 py-1 rounded border border-slate-300 text-xs text-slate-700"
                  >
                    Reset Order
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      runMutation(
                        () =>
                          publicationsApi.adminReorderAuthors(selectedPub.id, {
                            author_ids: orderedAuthors.map((a) => a.id),
                          }),
                        "Author order saved."
                      )
                    }
                    className="px-3 py-1 rounded bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50"
                  >
                    Save Author Order
                  </button>
                </div>
              )}
            </div>

            <div className="space-y-2">
              {orderedAuthors.map((author, idx) => (
                <div
                  key={author.id}
                  className="rounded-lg border border-slate-200 p-3 space-y-2 bg-white"
                >
                  <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2">
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="text-xs font-mono font-semibold text-slate-500">
                          #{author.author_position} (preview #{idx + 1})
                        </span>
                        {editingAuthorId === author.id ? (
                          <span className="inline-flex items-center gap-1.5">
                            <input
                              type="text"
                              value={editingAuthorName}
                              onChange={(e) => setEditingAuthorName(e.target.value)}
                              className="rounded border border-slate-300 px-2 py-0.5 text-sm"
                            />
                            <button
                              type="button"
                              disabled={busy || !editingAuthorName.trim()}
                              onClick={() =>
                                runMutation(
                                  () =>
                                    publicationsApi.adminEditAuthorName(
                                      selectedPub.id,
                                      author.id,
                                      { author_name: editingAuthorName.trim() }
                                    ),
                                  "Author name updated."
                                )
                              }
                              className="px-2 py-0.5 rounded bg-indigo-600 text-white text-xs"
                            >
                              Save
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingAuthorId(null)}
                              className="px-2 py-0.5 rounded border border-slate-300 text-xs"
                            >
                              Cancel
                            </button>
                          </span>
                        ) : (
                          <span className="font-medium text-sm text-slate-900">
                            {author.author_name}
                          </span>
                        )}
                        <AssociationBadge author={author} />
                      </div>
                      {author.faculty_id && (
                        <div className="text-xs text-slate-600">
                          Linked Faculty: {author.faculty_name}
                          {author.department_code ? ` (${author.department_code})` : ""}
                        </div>
                      )}
                    </div>

                    {canEdit && (
                      <div className="flex items-center gap-1.5 flex-wrap text-xs">
                        <button
                          type="button"
                          disabled={busy || idx === 0}
                          onClick={() => moveAuthor(idx, -1)}
                          className="px-2 py-1 rounded border border-slate-300 text-slate-700 disabled:opacity-40"
                        >
                          ↑
                        </button>
                        <button
                          type="button"
                          disabled={busy || idx === orderedAuthors.length - 1}
                          onClick={() => moveAuthor(idx, 1)}
                          className="px-2 py-1 rounded border border-slate-300 text-slate-700 disabled:opacity-40"
                        >
                          ↓
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => {
                            setEditingAuthorId(author.id);
                            setEditingAuthorName(author.author_name);
                          }}
                          className="px-2.5 py-1 rounded border border-slate-300 text-slate-700 hover:bg-slate-50"
                        >
                          Edit Name
                        </button>

                        {!author.faculty_id ? (
                          <>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => openAssignPanel(author.id)}
                              className="px-2.5 py-1 rounded border border-indigo-300 text-indigo-700 hover:bg-indigo-50"
                            >
                              Assign Faculty
                            </button>
                            <button
                              type="button"
                              disabled={busy || orderedAuthors.length <= 1}
                              onClick={() =>
                                setConfirmDeleteId(confirmDeleteId === author.id ? null : author.id)
                              }
                              className="px-2.5 py-1 rounded border border-rose-300 text-rose-700 hover:bg-rose-50 disabled:opacity-40"
                            >
                              Delete
                            </button>
                          </>
                        ) : (
                          <>
                            {author.approval_status !== "APPROVED" && !author.is_removed && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() =>
                                  runMutation(
                                    () =>
                                      publicationsApi.adminUpdateAuthorStatus(
                                        selectedPub.id,
                                        author.id,
                                        { action: "APPROVE" }
                                      ),
                                    "Association approved."
                                  )
                                }
                                className="px-2.5 py-1 rounded bg-emerald-600 text-white hover:bg-emerald-700"
                              >
                                Approve
                              </button>
                            )}
                            {author.approval_status === "PENDING" && !author.is_removed && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() =>
                                  runMutation(
                                    () =>
                                      publicationsApi.adminUpdateAuthorStatus(
                                        selectedPub.id,
                                        author.id,
                                        { action: "REJECT" }
                                      ),
                                    "Association rejected."
                                  )
                                }
                                className="px-2.5 py-1 rounded border border-rose-300 text-rose-700 hover:bg-rose-50"
                              >
                                Reject
                              </button>
                            )}
                            {!author.is_removed ? (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() =>
                                  runMutation(
                                    () =>
                                      publicationsApi.adminUpdateAuthorStatus(
                                        selectedPub.id,
                                        author.id,
                                        { action: "HIDE" }
                                      ),
                                    "Association hidden."
                                  )
                                }
                                className="px-2.5 py-1 rounded border border-slate-300 text-slate-700 hover:bg-slate-50"
                              >
                                Hide
                              </button>
                            ) : (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() =>
                                  runMutation(
                                    () =>
                                      publicationsApi.adminUpdateAuthorStatus(
                                        selectedPub.id,
                                        author.id,
                                        { action: "RESTORE" }
                                      ),
                                    "Association restored."
                                  )
                                }
                                className="px-2.5 py-1 rounded border border-indigo-300 text-indigo-700 hover:bg-indigo-50"
                              >
                                Restore
                              </button>
                            )}
                            {unclaimedAuthors.length > 0 && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => {
                                  setReassignSourceId(
                                    reassignSourceId === author.id ? null : author.id
                                  );
                                  setReassignTargetId(unclaimedAuthors[0]?.id || "");
                                }}
                                className="px-2.5 py-1 rounded border border-amber-300 text-amber-800 hover:bg-amber-50"
                              >
                                Reassign Slot
                              </button>
                            )}
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() =>
                                setConfirmReleaseId(confirmReleaseId === author.id ? null : author.id)
                              }
                              className="px-2.5 py-1 rounded border border-rose-300 text-rose-700 hover:bg-rose-50"
                            >
                              Release
                            </button>
                          </>
                        )}
                      </div>
                    )}
                  </div>

                  {confirmDeleteId === author.id && (
                    <div className="bg-rose-50 border border-rose-200 rounded p-2.5 flex items-center justify-between gap-2 text-xs">
                      <span className="text-rose-900">
                        Delete unclaimed author #{author.author_position} ({author.author_name})?
                      </span>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            runMutation(
                              () => publicationsApi.adminDeleteAuthor(selectedPub.id, author.id),
                              "Unclaimed author deleted."
                            )
                          }
                          className="px-2.5 py-1 rounded bg-rose-600 text-white font-medium"
                        >
                          Confirm Delete
                        </button>
                      </div>
                    </div>
                  )}

                  {confirmReleaseId === author.id && (
                    <div className="bg-rose-50 border border-rose-200 rounded p-2.5 flex items-center justify-between gap-2 text-xs">
                      <span className="text-rose-900">
                        Release {author.faculty_name} from position #{author.author_position}?
                      </span>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => setConfirmReleaseId(null)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            runMutation(
                              () => publicationsApi.adminReleaseAuthor(selectedPub.id, author.id),
                              "Faculty association released."
                            )
                          }
                          className="px-2.5 py-1 rounded bg-rose-600 text-white font-medium"
                        >
                          Confirm Release
                        </button>
                      </div>
                    </div>
                  )}

                  {assigningAuthorId === author.id && (
                    <div className="bg-indigo-50 border border-indigo-200 rounded p-3 space-y-2 text-xs">
                      <div className="font-medium text-indigo-900">
                        Assign Faculty to Position #{author.author_position} ({author.author_name})
                      </div>
                      <div className="flex gap-2">
                        <input
                          type="text"
                          value={facultyQuery}
                          onChange={(e) => handleSearchFaculty(e.target.value)}
                          placeholder="Search active faculty by name/email..."
                          className="flex-1 rounded border border-slate-300 px-2.5 py-1 bg-white"
                        />
                      </div>
                      <div className="flex gap-2 items-center">
                        <select
                          value={selectedFacultyId}
                          onChange={(e) => setSelectedFacultyId(e.target.value)}
                          className="flex-1 rounded border border-slate-300 px-2.5 py-1 bg-white"
                        >
                          <option value="">
                            {loadingFaculty ? "Loading faculty..." : "Select faculty member..."}
                          </option>
                          {facultyOptions.map((fac) => (
                            <option key={fac.id} value={fac.id}>
                              {fac.full_name} ({fac.department_code || "—"})
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          disabled={busy || !selectedFacultyId}
                          onClick={() =>
                            runMutation(
                              () =>
                                publicationsApi.adminAssignAuthor(selectedPub.id, author.id, {
                                  faculty_profile_id: selectedFacultyId,
                                }),
                              "Faculty assigned to author slot."
                            )
                          }
                          className="px-3 py-1 rounded bg-indigo-600 text-white font-medium disabled:opacity-50"
                        >
                          Confirm Assign
                        </button>
                        <button
                          type="button"
                          onClick={() => setAssigningAuthorId(null)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}

                  {reassignSourceId === author.id && (
                    <div className="bg-amber-50 border border-amber-200 rounded p-3 space-y-2 text-xs">
                      <div className="font-medium text-amber-900">
                        Reassign {author.faculty_name} from #{author.author_position} to an
                        unclaimed slot:
                      </div>
                      <div className="flex gap-2 items-center">
                        <select
                          value={reassignTargetId}
                          onChange={(e) => setReassignTargetId(e.target.value)}
                          className="flex-1 rounded border border-slate-300 px-2.5 py-1 bg-white"
                        >
                          {unclaimedAuthors.map((u) => (
                            <option key={u.id} value={u.id}>
                              #{u.author_position} — {u.author_name}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          disabled={busy || !reassignTargetId}
                          onClick={() =>
                            runMutation(
                              () =>
                                publicationsApi.adminReassignAuthor(selectedPub.id, author.id, {
                                  target_author_id: reassignTargetId,
                                }),
                              "Faculty association reassigned."
                            )
                          }
                          className="px-3 py-1 rounded bg-amber-600 text-white font-medium disabled:opacity-50"
                        >
                          Confirm Reassign
                        </button>
                        <button
                          type="button"
                          onClick={() => setReassignSourceId(null)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>

            {canEdit && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!newAuthorName.trim()) return;
                  const name = newAuthorName.trim();
                  setNewAuthorName("");
                  runMutation(
                    () =>
                      publicationsApi.adminAddAuthor(selectedPub.id, {
                        author_name: name,
                      }),
                    "Canonical author added."
                  );
                }}
                className="flex gap-2 text-sm"
              >
                <input
                  type="text"
                  value={newAuthorName}
                  onChange={(e) => setNewAuthorName(e.target.value)}
                  placeholder="New co-author name..."
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-1.5"
                />
                <button
                  type="submit"
                  disabled={busy || !newAuthorName.trim()}
                  className="px-4 py-1.5 rounded-lg border border-indigo-300 text-indigo-700 font-medium hover:bg-indigo-50 disabled:opacity-50"
                >
                  Add Author
                </button>
              </form>
            )}

            {canEdit && claimedAuthors.length >= 2 && (
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 space-y-2 text-xs">
                <div className="font-semibold text-slate-800">
                  Atomic Conflict Swap (Two Claimed Positions)
                </div>
                <div className="flex flex-col sm:flex-row gap-2 items-stretch sm:items-center">
                  <select
                    value={swapAuthorA}
                    onChange={(e) => {
                      setSwapAuthorA(e.target.value);
                      setConfirmSwap(false);
                    }}
                    className="flex-1 rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="">Select first claimed position...</option>
                    {claimedAuthors.map((a) => (
                      <option key={a.id} value={a.id}>
                        #{a.author_position} {a.author_name} ({a.faculty_name})
                      </option>
                    ))}
                  </select>
                  <span className="text-center text-slate-500 font-medium">⇄</span>
                  <select
                    value={swapAuthorB}
                    onChange={(e) => {
                      setSwapAuthorB(e.target.value);
                      setConfirmSwap(false);
                    }}
                    className="flex-1 rounded border border-slate-300 px-2.5 py-1.5 bg-white"
                  >
                    <option value="">Select second claimed position...</option>
                    {claimedAuthors.map((a) => (
                      <option key={a.id} value={a.id}>
                        #{a.author_position} {a.author_name} ({a.faculty_name})
                      </option>
                    ))}
                  </select>
                  {!confirmSwap ? (
                    <button
                      type="button"
                      disabled={busy || !swapAuthorA || !swapAuthorB || swapAuthorA === swapAuthorB}
                      onClick={() => setConfirmSwap(true)}
                      className="px-3 py-1.5 rounded border border-amber-300 text-amber-800 font-medium hover:bg-amber-50 disabled:opacity-40"
                    >
                      Review Swap
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        runMutation(
                          () =>
                            publicationsApi.adminSwapAuthors(selectedPub.id, {
                              author_id_a: swapAuthorA,
                              author_id_b: swapAuthorB,
                            }),
                          "Faculty associations swapped atomically."
                        )
                      }
                      className="px-3 py-1.5 rounded bg-amber-600 text-white font-medium hover:bg-amber-700"
                    >
                      Confirm Atomic Swap
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
