import { useCallback, useEffect, useRef, useState } from "react";
import { facultyApi, publicationsApi } from "../../api/client.js";
import { useAuth } from "../../context/AuthContext.jsx";
import { formatDiscoveryError } from "../../utils/discoveryErrors.js";
import AlertBanner from "../AlertBanner.jsx";

const VENUE_TYPES = ["", "JOURNAL", "CONFERENCE", "BOOK_CHAPTER", "PATENT", "OTHER"];
const METADATA_SOURCES = ["MANUAL", "CROSSREF", "OPENALEX", "GOOGLE_SCHOLAR"];

function canOfferLinkExisting(dupCheck) {
  if (!dupCheck || !dupCheck.safe_to_reuse || dupCheck.requires_review) return false;
  return (
    dupCheck.classification === "EXACT_DOI_MATCH" ||
    dupCheck.classification === "STRONG_BIBLIOGRAPHIC_MATCH"
  );
}

export default function ManualSubmitTab({ onSubmitted }) {
  const { user } = useAuth();
  const [mode, setMode] = useState("create"); // "create" | "reuse"

  // Searchable DDU faculty lookup (supports results beyond page 1)
  const [facultyQuery, setFacultyQuery] = useState("");
  const [facultyResults, setFacultyResults] = useState({ count: 0, results: [], next: null, previous: null });
  const [facultyPage, setFacultyPage] = useState(1);
  const [searchingFaculty, setSearchingFaculty] = useState(false);
  const [knownFacultyById, setKnownFacultyById] = useState({});

  // Enrichment search state
  const [enrichDoi, setEnrichDoi] = useState("");
  const [enrichQuery, setEnrichQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [candidates, setCandidates] = useState([]);
  const [warnings, setWarnings] = useState([]);
  const [dupPreview, setDupPreview] = useState(null);
  const [checkingDuplicates, setCheckingDuplicates] = useState(false);
  const dupRequestIdRef = useRef(0);

  const invalidateDupPreview = () => {
    dupRequestIdRef.current += 1;
    setDupPreview(null);
    setCheckingDuplicates(false);
  };

  // Workflow B (create) state
  const [form, setForm] = useState({
    title: "",
    doi: "",
    abstract: "",
    publication_year: "",
    publication_date: "",
    venue_name: "",
    venue_type: "",
    publisher: "",
    keywords: "",
    paper_url: "",
    source_url: "",
    metadata_source: "MANUAL",
  });
  const [authors, setAuthors] = useState([
    {
      author_name: "",
      faculty_profile_id: user?.faculty_profile_id || "",
    },
  ]);

  // Workflow A (reuse) repository search + selection state
  const [repoQuery, setRepoQuery] = useState("");
  const [repoResults, setRepoResults] = useState({ count: 0, results: [], next: null, previous: null });
  const [repoPage, setRepoPage] = useState(1);
  const [searchingRepo, setSearchingRepo] = useState(false);
  const [selectedExistingPub, setSelectedExistingPub] = useState(null);
  const [reuseForm, setReuseForm] = useState({
    existing_publication_id: "",
    author_position: "",
    author_name: "",
  });

  const [submitting, setSubmitting] = useState(false);
  const [suggestingKeywords, setSuggestingKeywords] = useState(false);
  const [keywordWarning, setKeywordWarning] = useState("");
  const [error, setError] = useState("");
  const [errorAlert, setErrorAlert] = useState(null);
  const [success, setSuccess] = useState("");

  const fetchFacultyDirectory = useCallback(async (qVal, pageNum) => {
    setSearchingFaculty(true);
    try {
      const res = await facultyApi.listPublic({ q: qVal, page: pageNum });
      setFacultyResults(res || { count: 0, results: [] });
      setKnownFacultyById((prev) => {
        const next = { ...prev };
        for (const f of res?.results || []) {
          next[f.id] = f;
        }
        return next;
      });
    } catch {
      setFacultyResults({ count: 0, results: [], next: null, previous: null });
    } finally {
      setSearchingFaculty(false);
    }
  }, []);

  useEffect(() => {
    fetchFacultyDirectory("", 1);
  }, [fetchFacultyDirectory]);

  const handleFacultySearch = (e) => {
    e.preventDefault();
    setFacultyPage(1);
    fetchFacultyDirectory(facultyQuery.trim(), 1);
  };

  const handleFacultyPage = (nextPage) => {
    setFacultyPage(nextPage);
    fetchFacultyDirectory(facultyQuery.trim(), nextPage);
  };

  const fetchRepoPublications = useCallback(async (qVal, pageNum) => {
    setSearchingRepo(true);
    try {
      const res = await publicationsApi.listPublic({ q: qVal, page: pageNum });
      setRepoResults(res || { count: 0, results: [] });
    } catch (err) {
      setError(err.message || "Failed to search canonical repository.");
    } finally {
      setSearchingRepo(false);
    }
  }, []);

  const handleRepoSearch = (e) => {
    e.preventDefault();
    setRepoPage(1);
    fetchRepoPublications(repoQuery.trim(), 1);
  };

  const handleRepoPage = (nextPage) => {
    setRepoPage(nextPage);
    fetchRepoPublications(repoQuery.trim(), nextPage);
  };

  const selectExistingPublication = (pub) => {
    setSelectedExistingPub(pub);
    setReuseForm((r) => ({
      ...r,
      existing_publication_id: pub.id,
    }));
    setError("");
    setSuccess(`Selected "${pub.title}". Review its authors and enter your position if needed.`);
  };

  const handleEnrichmentSearch = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    setSearching(true);
    try {
      const res = await publicationsApi.enrichmentSearch({
        doi: enrichDoi.trim() || null,
        query: enrichQuery.trim() || null,
      });
      setCandidates(res.candidates || []);
      setWarnings(res.warnings || []);
    } catch (err) {
      setError(err.message || "Metadata enrichment search failed.");
    } finally {
      setSearching(false);
    }
  };

  const handleCheckDuplicates = async () => {
    const trimmedTitle = form.title.trim();
    const trimmedDoi = form.doi.trim();
    if (!trimmedTitle && !trimmedDoi) {
      setError("Enter a title or DOI before checking for duplicates.");
      return;
    }
    const requestId = ++dupRequestIdRef.current;
    setError("");
    setSuccess("");
    setCheckingDuplicates(true);
    try {
      const res = await publicationsApi.previewDuplicates({
        title: trimmedTitle,
        doi: trimmedDoi || null,
        publication_year: form.publication_year ? Number(form.publication_year) : null,
        venue_name: form.venue_name.trim() || null,
        authors: authors
          .map((a) => ({ author_name: a.author_name.trim() }))
          .filter((a) => a.author_name),
      });
      if (dupRequestIdRef.current !== requestId) return;
      setDupPreview(res);
    } catch (err) {
      if (dupRequestIdRef.current !== requestId) return;
      setError(err.message || "Duplicate check failed.");
    } finally {
      if (dupRequestIdRef.current === requestId) {
        setCheckingDuplicates(false);
      }
    }
  };

  const switchToExistingCandidate = (pub) => {
    setMode("reuse");
    setSelectedExistingPub(pub);
    setReuseForm((r) => ({
      ...r,
      existing_publication_id: pub.id,
    }));
    setError("");
    setSuccess(`Selected existing publication "${pub.title}". Confirm your author position to link.`);
  };

  const applyCandidate = (candidate) => {
    setMode("create");
    invalidateDupPreview();
    setForm({
      title: candidate.title || "",
      doi: candidate.doi || "",
      abstract: candidate.abstract || "",
      publication_year: candidate.publication_year ? String(candidate.publication_year) : "",
      publication_date: candidate.publication_date || "",
      venue_name: candidate.venue_name || "",
      venue_type: candidate.venue_type || "",
      publisher: candidate.publisher || "",
      keywords: Array.isArray(candidate.keywords) ? candidate.keywords.join(", ") : "",
      paper_url: candidate.paper_url || "",
      source_url: candidate.source_url || "",
      metadata_source: candidate.metadata_source || "MANUAL",
    });
    if (Array.isArray(candidate.authors) && candidate.authors.length > 0) {
      setAuthors(
        candidate.authors.map((a) => ({
          author_name: a.author_name || "",
          faculty_profile_id: "",
        }))
      );
    }
    setSuccess("Candidate metadata loaded into form. Confirm which author entry represents you before submitting.");
  };

  const handleSuggestKeywords = async () => {
    const trimmedTitle = (form.title || "").trim();
    if (!trimmedTitle || suggestingKeywords) return;
    setSuggestingKeywords(true);
    setKeywordWarning("");
    try {
      const res = await publicationsApi.extractTopics({
        title: trimmedTitle,
        abstract: form.abstract || "",
      });
      if (res?.available === false) {
        setKeywordWarning(
          res.warning || "Keyword suggestion service is currently unavailable. You can still enter keywords manually."
        );
        return;
      }
      const suggested = Array.isArray(res?.topics) ? res.topics : [];
      if (suggested.length === 0) {
        setKeywordWarning("No additional keywords suggested for this title/abstract.");
        return;
      }
      setForm((prev) => {
        const existing = prev.keywords
          .split(",")
          .map((k) => k.trim())
          .filter(Boolean);
        const seen = new Set(existing.map((k) => k.toLowerCase()));
        const merged = [...existing];
        for (const topic of suggested) {
          const clean = String(topic || "").trim();
          if (clean && !seen.has(clean.toLowerCase())) {
            seen.add(clean.toLowerCase());
            merged.push(clean);
          }
        }
        return { ...prev, keywords: merged.join(", ") };
      });
    } catch (err) {
      setKeywordWarning(
        err.message || "Could not fetch keyword suggestions. You can still submit manually."
      );
    } finally {
      setSuggestingKeywords(false);
    }
  };

  const handleCreateSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    setSubmitting(true);
    try {
      const payload = {
        title: form.title.trim(),
        doi: form.doi.trim() || null,
        abstract: form.abstract.trim() || null,
        publication_year: Number(form.publication_year),
        publication_date: form.publication_date.trim() || null,
        venue_name: form.venue_name.trim() || null,
        venue_type: form.venue_type || null,
        publisher: form.publisher.trim() || null,
        keywords: form.keywords
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        paper_url: form.paper_url.trim() || null,
        source_url: form.source_url.trim(),
        metadata_source: form.metadata_source,
        authors: authors.map((a, idx) => ({
          author_name: a.author_name.trim(),
          author_position: idx + 1,
          faculty_profile_id: a.faculty_profile_id.trim() || null,
        })),
      };
      const res = await publicationsApi.manualSubmit(payload);
      setSuccess(`Publication submitted (ID: ${res.publication?.id}).`);
      if (onSubmitted) onSubmitted();
    } catch (err) {
      if (err.data?.existing_publication_id) {
        const dupId = err.data.existing_publication_id;
        setReuseForm((r) => ({
          ...r,
          existing_publication_id: dupId,
        }));
      }
      if (err.data?.classification && err.data.classification !== "EXACT_DOI_MATCH") {
        setDupPreview({
          classification: err.data.classification,
          safe_to_reuse: Boolean(err.data.safe_to_reuse),
          requires_review: Boolean(err.data.requires_review),
          reason: err.data.doi || err.data.title || err.message || "Duplicate detected.",
          evidence: err.data.evidence || null,
          candidates: Array.isArray(err.data.candidates) ? err.data.candidates : [],
        });
      }
      setErrorAlert(formatDiscoveryError(err, "Unable to submit publication. Please try again."));
      setError("");
    } finally {
      setSubmitting(false);
    }
  };

  const handleReuseSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    setSubmitting(true);
    try {
      const payload = {
        existing_publication_id: reuseForm.existing_publication_id.trim(),
        author_position: reuseForm.author_position
          ? Number(reuseForm.author_position)
          : null,
        author_name: reuseForm.author_name.trim() || null,
      };
      const res = await publicationsApi.manualSubmit(payload);
      setSuccess(
        `Association processed for "${res.publication?.title || res.publication?.id}" (status: ${res.approval_status}, removed: ${res.is_removed}).`
      );
      if (onSubmitted) onSubmitted();
    } catch (err) {
      setErrorAlert(formatDiscoveryError(err, "Unable to link publication. Please try again."));
      setError("");
    } finally {
      setSubmitting(false);
    }
  };

  const knownFacultyList = Object.values(knownFacultyById).filter(
    (f) => f.id !== user?.faculty_profile_id
  );

  return (
    <div className="space-y-6">
      <AlertBanner
        type={errorAlert?.type || "error"}
        title={errorAlert?.title || ""}
        message={errorAlert?.message || error}
        onDismiss={() => {
          setError("");
          setErrorAlert(null);
        }}
      />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            1. Search Crossref &amp; OpenAlex (Optional Enrichment)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Search external metadata providers by DOI or bibliographic query before filling the form.
          </p>
        </div>
        <form onSubmit={handleEnrichmentSearch} className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">DOI</label>
            <input
              type="text"
              value={enrichDoi}
              onChange={(e) => setEnrichDoi(e.target.value)}
              placeholder="10.1145/..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Query</label>
            <input
              type="text"
              value={enrichQuery}
              onChange={(e) => setEnrichQuery(e.target.value)}
              placeholder="Title or keywords..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <button
            type="submit"
            disabled={searching}
            className="rounded-lg bg-slate-900 text-white px-4 py-2 text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
          >
            {searching ? "Searching..." : "Search Providers"}
          </button>
        </form>

        {warnings.length > 0 && (
          <div className="space-y-1">
            {warnings.map((w, i) => (
              <AlertBanner
                key={i}
                type="warning"
                message={`${w.provider}: ${w.message}`}
              />
            ))}
          </div>
        )}

        {candidates.length > 0 && (
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Candidates ({candidates.length})
            </div>
            {candidates.map((cand, idx) => {
              const dc = cand.duplicate_check;
              const matchedPub = dc?.candidates?.[0];
              return (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-200 p-3 flex flex-col gap-2 text-sm"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="space-y-0.5">
                      <div className="font-medium text-slate-900">{cand.title}</div>
                      <div className="text-xs text-slate-500">
                        {cand.metadata_source} • {cand.publication_year || "Year N/A"}
                        {cand.venue_name ? ` • ${cand.venue_name}` : ""}
                        {cand.doi ? ` • DOI: ${cand.doi}` : ""}
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {matchedPub && canOfferLinkExisting(dc) && (
                        <button
                          type="button"
                          onClick={() => switchToExistingCandidate(matchedPub)}
                          className="px-3 py-1.5 rounded-md bg-emerald-50 text-emerald-700 text-xs font-semibold hover:bg-emerald-100"
                        >
                          Link Existing
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => applyCandidate(cand)}
                        className="px-3 py-1.5 rounded-md bg-indigo-50 text-indigo-700 text-xs font-semibold hover:bg-indigo-100"
                      >
                        Use Metadata
                      </button>
                    </div>
                  </div>
                  {dc && dc.classification !== "NEW" && (
                    <div
                      className={`text-xs rounded px-2.5 py-1.5 border ${
                        dc.requires_review
                          ? "bg-amber-50 border-amber-200 text-amber-900"
                          : "bg-emerald-50 border-emerald-200 text-emerald-800"
                      }`}
                    >
                      <strong>{dc.classification}</strong>
                      {dc.classification === "FUZZY_DUPLICATE_CANDIDATE"
                        ? " (Possible duplicate — verification required, not a confirmed duplicate)"
                        : dc.requires_review
                        ? " (Metadata discrepancy — review required before linking)"
                        : " (Existing match)"}
                      : {dc.reason}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-slate-900">
            2. Manual Publication Submission
          </h2>
          <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
            <button
              type="button"
              onClick={() => setMode("create")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                mode === "create" ? "bg-white shadow-sm text-indigo-700" : "text-slate-600"
              }`}
            >
              Create New Publication
            </button>
            <button
              type="button"
              onClick={() => setMode("reuse")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                mode === "reuse" ? "bg-white shadow-sm text-indigo-700" : "text-slate-600"
              }`}
            >
              Link Existing Publication
            </button>
          </div>
        </div>

        {mode === "reuse" ? (
          <div className="space-y-5 text-sm">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-3">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                Search Existing Canonical Publications
              </div>
              <form onSubmit={handleRepoSearch} className="flex flex-col sm:flex-row gap-2">
                <input
                  type="text"
                  value={repoQuery}
                  onChange={(e) => setRepoQuery(e.target.value)}
                  placeholder="Search by title, DOI, or author name..."
                  className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
                />
                <button
                  type="submit"
                  disabled={searchingRepo}
                  className="rounded-lg bg-slate-900 text-white px-4 py-2 text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
                >
                  {searchingRepo ? "Searching..." : "Search Repository"}
                </button>
              </form>

              {repoResults.results.length > 0 && (
                <div className="space-y-2">
                  {repoResults.results.map((pub) => (
                    <div
                      key={pub.id}
                      className={`rounded-lg border p-3 bg-white flex flex-col sm:flex-row sm:items-center justify-between gap-2 ${
                        reuseForm.existing_publication_id === pub.id
                          ? "border-indigo-500 ring-1 ring-indigo-500"
                          : "border-slate-200"
                      }`}
                    >
                      <div className="space-y-0.5">
                        <div className="font-medium text-slate-900">{pub.title}</div>
                        <div className="text-xs text-slate-500">
                          {pub.publication_year}
                          {pub.venue_name ? ` • ${pub.venue_name}` : ""}
                          {pub.doi ? ` • DOI: ${pub.doi}` : ""}
                        </div>
                        <div className="text-xs text-slate-600">
                          Authors:{" "}
                          {(pub.authors || [])
                            .map((a) => `#${a.author_position} ${a.author_name}`)
                            .join(", ") || "None"}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => selectExistingPublication(pub)}
                        className="px-3 py-1.5 rounded-md bg-indigo-50 text-indigo-700 text-xs font-semibold hover:bg-indigo-100 shrink-0"
                      >
                        Select
                      </button>
                    </div>
                  ))}
                  {(repoResults.previous || repoResults.next) && (
                    <div className="flex justify-between items-center text-xs pt-1">
                      <span className="text-slate-500">
                        Page {repoPage} ({repoResults.count} matches)
                      </span>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          disabled={!repoResults.previous}
                          onClick={() => handleRepoPage(repoPage - 1)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white disabled:opacity-50"
                        >
                          Prev
                        </button>
                        <button
                          type="button"
                          disabled={!repoResults.next}
                          onClick={() => handleRepoPage(repoPage + 1)}
                          className="px-2.5 py-1 rounded border border-slate-300 bg-white disabled:opacity-50"
                        >
                          Next
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            {selectedExistingPub && (
              <div className="rounded-lg border border-indigo-200 bg-indigo-50 p-3 text-xs text-indigo-900 space-y-1">
                <div className="font-semibold">
                  Selected: {selectedExistingPub.title} ({selectedExistingPub.publication_year})
                </div>
                <div>
                  Existing author slots:{" "}
                  {(selectedExistingPub.authors || [])
                    .map((a) => `#${a.author_position} ${a.author_name}`)
                    .join(", ")}
                </div>
              </div>
            )}

            <form onSubmit={handleReuseSubmit} className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">
                    Existing Publication UUID *
                  </label>
                  <input
                    type="text"
                    required
                    value={reuseForm.existing_publication_id}
                    onChange={(e) =>
                      setReuseForm((r) => ({ ...r, existing_publication_id: e.target.value }))
                    }
                    placeholder="Select above or paste UUID"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">
                    Author Position (1-based)
                  </label>
                  <input
                    type="number"
                    min="1"
                    value={reuseForm.author_position}
                    onChange={(e) =>
                      setReuseForm((r) => ({ ...r, author_position: e.target.value }))
                    }
                    placeholder="Optional if already linked"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-600 mb-1">
                    Author Name (required if appending)
                  </label>
                  <input
                    type="text"
                    maxLength={200}
                    value={reuseForm.author_name}
                    onChange={(e) =>
                      setReuseForm((r) => ({ ...r, author_name: e.target.value }))
                    }
                    className="w-full rounded-lg border border-slate-300 px-3 py-2"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={submitting}
                className="rounded-lg bg-indigo-600 text-white px-5 py-2 font-medium hover:bg-indigo-700 disabled:opacity-50"
              >
                {submitting ? "Linking..." : "Link to Existing Publication"}
              </button>
            </form>
          </div>
        ) : (
          <form onSubmit={handleCreateSubmit} className="space-y-4 text-sm">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="md:col-span-2">
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Title *
                </label>
                <input
                  type="text"
                  required
                  value={form.title}
                  onChange={(e) => {
                    invalidateDupPreview();
                    setForm((f) => ({ ...f, title: e.target.value }));
                  }}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">DOI</label>
                <input
                  type="text"
                  value={form.doi}
                  onChange={(e) => {
                    invalidateDupPreview();
                    setForm((f) => ({ ...f, doi: e.target.value }));
                  }}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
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
                  value={form.publication_year}
                  onChange={(e) => {
                    invalidateDupPreview();
                    setForm((f) => ({ ...f, publication_year: e.target.value }));
                  }}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Venue Name
                </label>
                <input
                  type="text"
                  maxLength={350}
                  value={form.venue_name}
                  onChange={(e) => {
                    invalidateDupPreview();
                    setForm((f) => ({ ...f, venue_name: e.target.value }));
                  }}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Venue Type
                </label>
                <select
                  value={form.venue_type}
                  onChange={(e) => setForm((f) => ({ ...f, venue_type: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 bg-white"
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
                  maxLength={200}
                  value={form.publisher}
                  onChange={(e) => setForm((f) => ({ ...f, publisher: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Metadata Source
                </label>
                <select
                  value={form.metadata_source}
                  onChange={(e) =>
                    setForm((f) => ({ ...f, metadata_source: e.target.value }))
                  }
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 bg-white"
                >
                  {METADATA_SOURCES.map((ms) => (
                    <option key={ms} value={ms}>
                      {ms}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Paper URL
                </label>
                <input
                  type="url"
                  value={form.paper_url}
                  onChange={(e) => setForm((f) => ({ ...f, paper_url: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Source URL
                </label>
                <input
                  type="url"
                  value={form.source_url}
                  onChange={(e) => setForm((f) => ({ ...f, source_url: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
              <div className="md:col-span-2">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <label className="block text-xs font-medium text-slate-600">
                    Keywords (comma-separated)
                  </label>
                  <button
                    type="button"
                    disabled={!form.title.trim() || suggestingKeywords}
                    onClick={handleSuggestKeywords}
                    className="px-2.5 py-1 rounded border border-indigo-300 bg-indigo-50 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                  >
                    {suggestingKeywords ? "Suggesting..." : "Suggest Keywords"}
                  </button>
                </div>
                <input
                  type="text"
                  value={form.keywords}
                  onChange={(e) => setForm((f) => ({ ...f, keywords: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
                {keywordWarning && (
                  <p className="mt-1 text-xs text-amber-700">{keywordWarning}</p>
                )}
              </div>
              <div className="md:col-span-2">
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Abstract
                </label>
                <textarea
                  rows={3}
                  value={form.abstract}
                  onChange={(e) => setForm((f) => ({ ...f, abstract: e.target.value }))}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2"
                />
              </div>
            </div>

            <div className="border-t border-slate-200 pt-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Ordered Authors *
                  </h3>
                  <p className="text-xs text-slate-500">
                    Exactly one author must link to your faculty profile ({user?.faculty_profile_id}).
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    invalidateDupPreview();
                    setAuthors((list) => [
                      ...list,
                      { author_name: "", faculty_profile_id: "" },
                    ]);
                  }}
                  className="px-3 py-1 rounded-md border border-slate-300 text-xs font-medium hover:bg-slate-50"
                >
                  + Add Author
                </button>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2">
                <div className="text-xs font-medium text-slate-700">
                  Search DDU Co-Authors (loads matching faculty into author dropdowns)
                </div>
                <div className="flex flex-col sm:flex-row gap-2">
                  <input
                    type="text"
                    value={facultyQuery}
                    onChange={(e) => setFacultyQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        handleFacultySearch(e);
                      }
                    }}
                    placeholder="Search faculty by name, designation, or interest..."
                    className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    disabled={searchingFaculty}
                    onClick={handleFacultySearch}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 text-white text-xs font-medium hover:bg-slate-700 disabled:opacity-50"
                  >
                    {searchingFaculty ? "Searching..." : "Search Faculty"}
                  </button>
                </div>
                {(facultyResults.previous || facultyResults.next) && (
                  <div className="flex items-center justify-between text-xs text-slate-600">
                    <span>
                      Page {facultyPage} ({facultyResults.count} matching DDU faculty)
                    </span>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        disabled={!facultyResults.previous}
                        onClick={() => handleFacultyPage(facultyPage - 1)}
                        className="px-2 py-0.5 rounded border border-slate-300 bg-white disabled:opacity-50"
                      >
                        Prev
                      </button>
                      <button
                        type="button"
                        disabled={!facultyResults.next}
                        onClick={() => handleFacultyPage(facultyPage + 1)}
                        className="px-2 py-0.5 rounded border border-slate-300 bg-white disabled:opacity-50"
                      >
                        Next
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {authors.map((author, idx) => (
                <div key={idx} className="grid grid-cols-1 md:grid-cols-12 gap-2 items-center">
                  <div className="md:col-span-1 text-xs font-semibold text-slate-500">
                    #{idx + 1}
                  </div>
                  <div className="md:col-span-5">
                    <input
                      type="text"
                      required
                      maxLength={200}
                      value={author.author_name}
                      onChange={(e) => {
                        const val = e.target.value;
                        invalidateDupPreview();
                        setAuthors((list) =>
                          list.map((a, i) => (i === idx ? { ...a, author_name: val } : a))
                        );
                      }}
                      placeholder="Author full name"
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm"
                    />
                  </div>
                  <div className="md:col-span-4">
                    <select
                      value={author.faculty_profile_id}
                      onChange={(e) => {
                        const val = e.target.value;
                        setAuthors((list) =>
                          list.map((a, i) =>
                            i === idx ? { ...a, faculty_profile_id: val } : a
                          )
                        );
                      }}
                      className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm bg-white"
                    >
                      <option value="">External Author (No DDU Profile)</option>
                      {user?.faculty_profile_id && (
                        <option value={user.faculty_profile_id}>
                          Me ({user.email})
                        </option>
                      )}
                      {knownFacultyList.map((f) => (
                        <option key={f.id} value={f.id}>
                          {f.full_name} ({f.department?.code})
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="md:col-span-2 flex justify-end">
                    {authors.length > 1 && (
                      <button
                        type="button"
                        onClick={() => {
                          invalidateDupPreview();
                          setAuthors((list) => list.filter((_, i) => i !== idx));
                        }}
                        className="text-xs text-rose-600 hover:underline"
                      >
                        Remove
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>

            {dupPreview && (
              <div
                className={`rounded-lg border p-3 space-y-2 text-xs ${
                  dupPreview.classification === "NEW"
                    ? "bg-emerald-50 border-emerald-200 text-emerald-900"
                    : dupPreview.requires_review
                    ? "bg-amber-50 border-amber-200 text-amber-900"
                    : "bg-indigo-50 border-indigo-200 text-indigo-900"
                }`}
              >
                <div className="font-semibold">
                  Duplicate Check: {dupPreview.classification}
                  {dupPreview.classification === "NEW"
                    ? " — No matching publication found in ResearchLens."
                    : dupPreview.classification === "EXACT_DOI_MATCH"
                    ? " — Submission is blocked because a publication with this normalized DOI already exists."
                    : dupPreview.classification === "STRONG_BIBLIOGRAPHIC_MATCH"
                    ? " — Possible strong match found. You may link to the existing record or still submit as a new publication for Super Admin duplicate review."
                    : " — Possible duplicate found. You may still submit as a new publication for Super Admin duplicate review."}
                </div>
                {dupPreview.reason && <div>{dupPreview.reason}</div>}
                {(dupPreview.candidates || []).map((c) => (
                  <div
                    key={c.id}
                    className="rounded border border-slate-200 bg-white p-2 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-slate-800"
                  >
                    <div className="space-y-0.5">
                      <div className="font-medium">{c.title}</div>
                      <div className="text-slate-500">
                        {c.metadata_source} • {c.publication_year || "Year N/A"}
                        {c.venue_name ? ` • ${c.venue_name}` : ""}
                        {c.doi ? ` • DOI: ${c.doi}` : ""}
                      </div>
                      {c.evidence?.summary && (
                        <div className="text-slate-600">{c.evidence.summary}</div>
                      )}
                    </div>
                    {canOfferLinkExisting(dupPreview) && (
                      <button
                        type="button"
                        onClick={() => switchToExistingCandidate(c)}
                        className="px-2.5 py-1 rounded bg-emerald-600 text-white font-medium hover:bg-emerald-700 shrink-0"
                      >
                        Link Existing
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={checkingDuplicates || submitting}
                onClick={handleCheckDuplicates}
                className="rounded-lg border border-slate-300 bg-white text-slate-800 px-4 py-2 font-medium hover:bg-slate-50 disabled:opacity-50"
              >
                {checkingDuplicates ? "Checking..." : "Check for Duplicates"}
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="rounded-lg bg-indigo-600 text-white px-5 py-2 font-medium hover:bg-indigo-700 disabled:opacity-50"
              >
                {submitting ? "Submitting..." : "Submit Publication"}
              </button>
            </div>
          </form>
        )}
      </section>
    </div>
  );
}
