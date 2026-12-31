import { useEffect, useMemo, useState } from "react";
import { discoveryApi } from "../../api/client.js";
import { formatDiscoveryError } from "../../utils/discoveryErrors.js";
import AlertBanner from "../AlertBanner.jsx";

const DISCOVERY_PAGE_SIZE = 10;
const MAX_PROVIDER_RETRY_ATTEMPTS = 5;

function getSuggestionKey(itemIndex, sug) {
  const prov = sug?.provider || "";
  const doi = String(sug?.candidate?.doi || "").trim().toLowerCase();
  const title = String(sug?.candidate?.title || "").trim().toLowerCase();
  const year = sug?.candidate?.publication_year ?? "";
  return `${itemIndex}:${prov}:${doi}:${title}:${year}`;
}

function computeMergedEnrichStatus(suggestions, providerResults) {
  if (suggestions.length === 0) {
    const failedCount = (providerResults || []).filter(
      (pr) => pr && pr.outcome && pr.outcome !== "SUCCESS" && pr.outcome !== "EMPTY"
    ).length;
    if (failedCount >= 2) return "PROVIDER_ERROR";
    if (failedCount === 1) return "PARTIAL_ERROR";
    return "NO_MATCH";
  }
  if (suggestions.length === 1) return "SUGGESTIONS_FOUND";
  const distinctKeys = new Set(
    suggestions.map(
      (s) =>
        `${String(s?.candidate?.doi || "").trim().toLowerCase()}|${String(
          s?.candidate?.title || ""
        )
          .trim()
          .toLowerCase()}|${s?.candidate?.publication_year ?? ""}`
    )
  );
  if (
    distinctKeys.size > 1 ||
    suggestions.every((s) => s?.match_tier === "FUZZY_DUPLICATE_CANDIDATE")
  ) {
    return "AMBIGUOUS";
  }
  return "SUGGESTIONS_FOUND";
}

const ENRICHABLE_FIELD_LABELS = {
  abstract: "Abstract",
  doi: "DOI",
  publication_year: "Year",
  publication_date: "Publication Date",
  venue_name: "Venue",
  venue_type: "Venue Type",
  publisher: "Publisher",
  keywords: "Keywords",
  paper_url: "Paper URL",
  source_url: "Source URL",
};

function getMissingEnrichFields(record) {
  if (!record || typeof record !== "object") return [];
  const missing = [];
  if (!record.doi || !String(record.doi).trim()) missing.push("doi");
  if (!parseValidYear(record.publication_year)) missing.push("publication_year");
  if (!record.venue_name || !String(record.venue_name).trim()) missing.push("venue_name");
  if (!record.publisher || !String(record.publisher).trim()) missing.push("publisher");
  if (!record.paper_url || !String(record.paper_url).trim()) missing.push("paper_url");
  if (!record.source_url || !String(record.source_url).trim()) missing.push("source_url");
  return missing;
}

const CLASSIFICATION_PRIORITY = {
  NEW: 0,
  FUZZY_DUPLICATE_CANDIDATE: 1,
  STRONG_BIBLIOGRAPHIC_MATCH: 2,
  EXACT_DOI_MATCH: 3,
};

function parseValidYear(rawYear) {
  if (
    rawYear === null ||
    rawYear === undefined ||
    rawYear === "" ||
    typeof rawYear === "boolean"
  ) {
    return null;
  }
  const num = typeof rawYear === "number" ? rawYear : Number(String(rawYear).trim());
  if (!Number.isInteger(num) || num < 1) return null;
  return num;
}

function getClassificationRank(classification) {
  if (
    classification &&
    Object.prototype.hasOwnProperty.call(CLASSIFICATION_PRIORITY, classification)
  ) {
    return CLASSIFICATION_PRIORITY[classification];
  }
  return Object.keys(CLASSIFICATION_PRIORITY).length;
}

function sortDiscoveryEntries(entries, getFields) {
  if (!Array.isArray(entries) || entries.length === 0) return [];
  return [...entries].sort((a, b) => {
    const fa = getFields(a);
    const fb = getFields(b);
    const yearA = parseValidYear(fa.year);
    const yearB = parseValidYear(fb.year);
    if (yearA !== yearB) {
      if (yearA === null) return 1;
      if (yearB === null) return -1;
      return yearB - yearA;
    }
    const classA = getClassificationRank(fa.classification);
    const classB = getClassificationRank(fb.classification);
    if (classA !== classB) return classA - classB;
    const titleA = String(fa.title || "").trim().toLowerCase();
    const titleB = String(fb.title || "").trim().toLowerCase();
    return titleA.localeCompare(titleB);
  });
}

function LocalPaginationBar({ totalCount, page, pageSize = DISCOVERY_PAGE_SIZE, onPageChange }) {
  if (!totalCount || totalCount <= 0) return null;
  const totalPages = Math.max(1, Math.ceil(totalCount / pageSize));
  const safePage = Math.min(Math.max(1, page), totalPages);
  const start = (safePage - 1) * pageSize + 1;
  const end = Math.min(totalCount, safePage * pageSize);

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200 pt-3 mt-3 text-xs text-slate-600">
      <div>
        Showing <span className="font-semibold text-slate-900">{start}–{end}</span> of{" "}
        <span className="font-semibold text-slate-900">{totalCount}</span> • Page{" "}
        <span className="font-semibold text-slate-900">{safePage}</span> of{" "}
        <span className="font-semibold text-slate-900">{totalPages}</span>
      </div>
      <div className="flex items-center gap-2">
        <button
          type="button"
          disabled={safePage <= 1}
          onClick={() => onPageChange(safePage - 1)}
          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700 font-medium hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          Previous
        </button>
        <button
          type="button"
          disabled={safePage >= totalPages}
          onClick={() => onPageChange(safePage + 1)}
          className="px-2.5 py-1 rounded border border-slate-300 bg-white text-slate-700 font-medium hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          Next
        </button>
      </div>
    </div>
  );
}

function canSafelyReuseAutoCandidate(dedup) {
  if (!dedup || !dedup.safe_to_reuse || dedup.requires_review) return false;
  return (
    dedup.classification === "EXACT_DOI_MATCH" ||
    dedup.classification === "STRONG_BIBLIOGRAPHIC_MATCH"
  );
}

function isDiscrepantDoiCandidate(dedup) {
  return dedup?.classification === "EXACT_DOI_MATCH" && Boolean(dedup?.requires_review);
}

function getAutoClassificationBadge(dedup) {
  if (!dedup?.classification) return null;
  if (dedup.classification === "NEW") {
    return {
      label: "New publication",
      className: "bg-indigo-50 text-indigo-800 border-indigo-200",
    };
  }
  if (canSafelyReuseAutoCandidate(dedup)) {
    return {
      label:
        dedup.classification === "EXACT_DOI_MATCH"
          ? "Existing DOI match (safe to reuse)"
          : "Strong match (safe to reuse)",
      className: "bg-emerald-50 text-emerald-800 border-emerald-200",
    };
  }
  if (isDiscrepantDoiCandidate(dedup)) {
    return {
      label: "DOI match — conflicting metadata (review required)",
      className: "bg-amber-50 text-amber-900 border-amber-300",
    };
  }
  if (dedup.classification === "FUZZY_DUPLICATE_CANDIDATE") {
    return {
      label: "Possible duplicate — verification required",
      className: "bg-amber-50 text-amber-900 border-amber-300",
    };
  }
  return {
    label: dedup.classification,
    className: "bg-slate-100 text-slate-700 border-slate-200",
  };
}

export default function DiscoveryImportTab({ onImported }) {
  const [format, setFormat] = useState("bibtex"); // "bibtex" | "records"
  const [rawInput, setRawInput] = useState("");
  const [previewData, setPreviewData] = useState(null);
  const [previewedSignature, setPreviewedSignature] = useState("");
  const [confirmedMatches, setConfirmedMatches] = useState({});
  const [authorPositions, setAuthorPositions] = useState({});
  const [importResult, setImportResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Faculty-initiated metadata enrichment state for Scholar preview
  const [enrichedRecords, setEnrichedRecords] = useState(null);
  const [enrichByIdx, setEnrichByIdx] = useState({});
  const [enrichSelectedChoice, setEnrichSelectedChoice] = useState({});
  const [enrichStatusMsg, setEnrichStatusMsg] = useState("");
  const [enrichLoading, setEnrichLoading] = useState(false);
  const [enrichError, setEnrichError] = useState("");
  const [enrichRetryLoading, setEnrichRetryLoading] = useState({});
  const [enrichRetryAttempts, setEnrichRetryAttempts] = useState({});
  const [enrichRetryErrors, setEnrichRetryErrors] = useState({});
  const [enrichRejectedKeys, setEnrichRejectedKeys] = useState({});
  const [enrichAcceptedIndices, setEnrichAcceptedIndices] = useState({});
  const [manualYearDrafts, setManualYearDrafts] = useState({});
  const [manualYearErrors, setManualYearErrors] = useState({});
  const [manualYearByIdx, setManualYearByIdx] = useState({});
  const [cooldownNowMs, setCooldownNowMs] = useState(() => Date.now());

  // Tick every second only while at least one retryable failed provider has an active cooldown.
  const hasActiveCooldown = useMemo(() => {
    const now = cooldownNowMs;
    return Object.values(enrichByIdx).some((info) =>
      (info?.provider_results || []).some((pr) => {
        if (!pr?.retryable || pr.outcome === "SUCCESS" || pr.outcome === "EMPTY") {
          return false;
        }
        if (!pr?.next_retry_at) return false;
        const targetMs = Date.parse(pr.next_retry_at);
        return Number.isFinite(targetMs) && targetMs > now;
      })
    );
  }, [enrichByIdx, cooldownNowMs]);

  useEffect(() => {
    if (!hasActiveCooldown) return undefined;
    const id = setInterval(() => setCooldownNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, [hasActiveCooldown]);

  // Phase 2B unified coverage comparison (Scholar export vs OpenAlex vs ResearchLens)
  const [coverageData, setCoverageData] = useState(null);
  const [coverageFilter, setCoverageFilter] = useState("ALL");
  const [coverageLoading, setCoverageLoading] = useState(false);
  const [coverageError, setCoverageError] = useState("");

  // Phase 9 automatic OpenAlex + Crossref historical works discovery
  const [autoData, setAutoData] = useState(null);
  const [autoSelected, setAutoSelected] = useState({});
  const [autoConfirmedMatches, setAutoConfirmedMatches] = useState({});
  const [autoPositions, setAutoPositions] = useState({});
  const [autoImportRes, setAutoImportRes] = useState(null);
  const [autoLoading, setAutoLoading] = useState(false);
  const [autoMode, setAutoMode] = useState("all"); // "all" | "current_year"
  const [autoError, setAutoError] = useState(null);
  const [errorAlert, setErrorAlert] = useState(null);

  const showError = (err, fallback) => {
    setErrorAlert(formatDiscoveryError(err, fallback));
    setError("");
  };

  const showAutoError = (err, fallback) => {
    setAutoError(formatDiscoveryError(err, fallback));
  };

  // Independent client-side pagination states (10 records per page)
  const [autoPage, setAutoPage] = useState(1);
  const [previewPage, setPreviewPage] = useState(1);
  const [coveragePage, setCoveragePage] = useState(1);

  const handleAutoDiscover = async ({ currentYearOnly = false } = {}) => {
    setAutoError(null);
    setAutoImportRes(null);
    setAutoMode(currentYearOnly ? "current_year" : "all");
    setAutoLoading(true);
    try {
      const payload = currentYearOnly ? { current_year_only: true } : {};
      const res = await discoveryApi.facultyWorksPreview(payload);
      setAutoData(res);
      setAutoSelected({});
      setAutoConfirmedMatches({});
      setAutoPositions({});
      setAutoPage(1);
    } catch (err) {
      showAutoError(err, "Unable to complete discovery. Please try again.");
    } finally {
      setAutoLoading(false);
    }
  };

  const handleAutoImportSelected = async () => {
    if (!autoData?.candidates?.length) return;
    const selectedIndices = Object.entries(autoSelected)
      .filter(([, checked]) => checked)
      .map(([idx]) => Number(idx));
    if (selectedIndices.length === 0) {
      setAutoError({ type: "error", title: "", message: "Select at least one discovered publication to import." });
      return;
    }

    const confirmedMatchesMap = {};
    const confirmedNewIndices = [];
    const posMap = {};
    for (let newIdx = 0; newIdx < selectedIndices.length; newIdx += 1) {
      const origIdx = selectedIndices[newIdx];
      const item = autoData.candidates[origIdx];
      if (isDiscrepantDoiCandidate(item?.deduplication)) {
        setAutoError({
          type: "error",
          title: "",
          message: `Review required: "${item.candidate?.title || `Candidate #${origIdx + 1}`}" matches an existing DOI with conflicting metadata and cannot be imported directly.`,
        });
        return;
      }
      if (item?.deduplication?.classification === "FUZZY_DUPLICATE_CANDIDATE") {
        const choice = autoConfirmedMatches[origIdx];
        if (!choice) {
          setAutoError({
            type: "error",
            title: "",
            message: `Select a matching publication or "Import as new publication" for "${item.candidate?.title || `Candidate #${origIdx + 1}`}".`,
          });
          return;
        }
        if (choice === "__NEW__") {
          confirmedNewIndices.push(newIdx);
        } else {
          confirmedMatchesMap[String(newIdx)] = choice;
        }
      }
      if (autoPositions[origIdx]) {
        posMap[String(newIdx)] = Number(autoPositions[origIdx]);
      }
    }

    setAutoError(null);
    setAutoLoading(true);
    try {
      const selectedCandidates = selectedIndices.map((i) => autoData.candidates[i].candidate);
      const res = await discoveryApi.facultyWorksImport({
        candidates: selectedCandidates,
        confirmed_matches: confirmedMatchesMap,
        confirmed_new_indices: confirmedNewIndices,
        author_positions: posMap,
      });
      setAutoImportRes(res);
      if (onImported) onImported();
    } catch (err) {
      showAutoError(err, "Failed to import selected works. Please try again.");
    } finally {
      setAutoLoading(false);
    }
  };

  const currentSignature = JSON.stringify({ format, rawInput });
  const isPreviewCurrent = Boolean(previewData) && previewedSignature === currentSignature;

  const clearPreviewState = () => {
    setPreviewData(null);
    setPreviewedSignature("");
    setConfirmedMatches({});
    setAuthorPositions({});
    setImportResult(null);
    setCoverageData(null);
    setCoverageFilter("ALL");
    setCoverageError("");
    setEnrichedRecords(null);
    setEnrichByIdx({});
    setEnrichSelectedChoice({});
    setEnrichStatusMsg("");
    setEnrichError("");
    setEnrichRetryLoading({});
    setEnrichRetryAttempts({});
    setEnrichRetryErrors({});
    setEnrichRejectedKeys({});
    setEnrichAcceptedIndices({});
    setManualYearDrafts({});
    setManualYearErrors({});
    setManualYearByIdx({});
    setPreviewPage(1);
    setCoveragePage(1);
  };

  const handleFormatChange = (nextFormat) => {
    if (nextFormat === format) return;
    setFormat(nextFormat);
    clearPreviewState();
  };

  const handleInputChange = (nextValue) => {
    setRawInput(nextValue);
    clearPreviewState();
  };

  const handleFileRead = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const nextText = String(reader.result || "");
      setRawInput(nextText);
      if (file.name.toLowerCase().endsWith(".json")) {
        setFormat("records");
      } else if (file.name.toLowerCase().endsWith(".bib")) {
        setFormat("bibtex");
      }
      clearPreviewState();
    };
    reader.readAsText(file);
  };

  const buildPayload = () => {
    if (format === "bibtex") {
      return { bibtex: rawInput };
    }
    const parsed = JSON.parse(rawInput);
    const records = Array.isArray(parsed) ? parsed : parsed?.records;
    if (!Array.isArray(records)) {
      throw new Error("Structured JSON must be an array of records or { \"records\": [...] }.");
    }
    return { records };
  };

  const handlePreview = async (e) => {
    e.preventDefault();
    setError("");
    setImportResult(null);
    setLoading(true);
    try {
      const payload = buildPayload();
      const res = await discoveryApi.preview(payload);
      setPreviewData(res);
      setPreviewedSignature(currentSignature);
      setConfirmedMatches({});
      setAuthorPositions({});
      setEnrichedRecords(null);
      setEnrichByIdx({});
      setEnrichSelectedChoice({});
      setEnrichStatusMsg("");
      setEnrichError("");
      setEnrichRetryLoading({});
      setEnrichRetryAttempts({});
      setEnrichRetryErrors({});
      setEnrichRejectedKeys({});
      setEnrichAcceptedIndices({});
      setManualYearDrafts({});
      setManualYearErrors({});
      setManualYearByIdx({});
      setPreviewPage(1);
    } catch (err) {
      setError(err.message || "Preview failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleCompareCoverage = async () => {
    setCoverageError("");
    setError("");
    setImportResult(null);
    setAutoImportRes(null);
    setCoverageLoading(true);
    try {
      const payload = buildPayload();
      const res = await discoveryApi.coverage(payload);
      setCoverageData(res);
      setCoverageFilter("ALL");
      setCoveragePage(1);
      // Populate existing preview panels so faculty reuse existing import workflows.
      if (res.scholar_preview) {
        setPreviewData(res.scholar_preview);
        setPreviewedSignature(currentSignature);
        setConfirmedMatches({});
        setAuthorPositions({});
        setPreviewPage(1);
      }
      if (res.openalex_preview) {
        setAutoData(res.openalex_preview);
        setAutoSelected({});
        setAutoConfirmedMatches({});
        setAutoPositions({});
        setAutoPage(1);
      }
    } catch (err) {
      setCoverageError(err.message || "Coverage comparison failed.");
    } finally {
      setCoverageLoading(false);
    }
  };

  const handleEnrichMissing = async () => {
    if (!previewData?.items?.length) return;
    const baseRecords =
      enrichedRecords || previewData.items.map((item) => item.record || {});
    const missingIndices = previewData.items
      .filter((item) => item.record && getMissingEnrichFields(item.record).length > 0)
      .map((item) => item.index);
    if (missingIndices.length === 0) {
      setEnrichStatusMsg("No previewed records have missing metadata fields.");
      return;
    }

    setEnrichLoading(true);
    setEnrichError("");
    setEnrichStatusMsg("");
    try {
      const res = await discoveryApi.enrich({
        records: baseRecords,
        indices: missingIndices,
      });
      const nextMap = {};
      for (const item of res?.items || []) {
        nextMap[item.index] = item;
      }
      setEnrichByIdx(nextMap);
      setEnrichSelectedChoice({});
      const s = res?.summary || {};
      setEnrichStatusMsg(
        `Enrichment checked ${s.total_requested ?? missingIndices.length} record(s): ` +
          `${s.suggestions_found ?? 0} with suggestions, ${s.ambiguous ?? 0} ambiguous, ` +
          `${s.match_no_fillable_fields ?? 0} matched with no new fields, ` +
          `${s.no_match ?? 0} no match, ${s.partial_error ?? 0} partial error(s), ` +
          `${s.provider_error ?? 0} provider error(s).`
      );
    } catch (err) {
      setEnrichError(err.message || "Metadata enrichment failed.");
    } finally {
      setEnrichLoading(false);
    }
  };

  const handleAcceptEnrichment = async (itemIndex, suggestion) => {
    if (!previewData?.items?.length || !suggestion?.fillable_fields) return;
    const currentRecords =
      enrichedRecords || previewData.items.map((item) => ({ ...(item.record || {}) }));
    let providerYearApplied = false;
    const nextRecords = currentRecords.map((rec, i) => {
      if (i !== itemIndex) return rec;
      const updated = { ...rec };
      // Fill ONLY missing fields; never overwrite valid values or GOOGLE_SCHOLAR provenance
      for (const [field, val] of Object.entries(suggestion.fillable_fields)) {
        const cur = updated[field];
        const isMissing =
          field === "publication_year"
            ? !parseValidYear(cur)
            : field === "keywords"
            ? !Array.isArray(cur) || cur.length === 0
            : cur === null || cur === undefined || !String(cur).trim();
        const hasValidIncoming =
          field === "keywords"
            ? Array.isArray(val) && val.length > 0
            : val !== null && val !== undefined && String(val).trim() !== "";
        if (isMissing && hasValidIncoming) {
          if (field === "publication_year") {
            if (!parseValidYear(val)) continue;
            providerYearApplied = true;
          }
          updated[field] = val;
        }
      }
      updated.metadata_source = rec.metadata_source || "GOOGLE_SCHOLAR";
      return updated;
    });

    setEnrichLoading(true);
    setEnrichError("");
    try {
      const rePreview = await discoveryApi.preview({ records: nextRecords });
      setEnrichedRecords(nextRecords);
      setPreviewData(rePreview);
      // Clear stale match/position decisions for the enriched record
      const idxKey = String(itemIndex);
      setConfirmedMatches((m) => {
        const next = { ...m };
        delete next[idxKey];
        return next;
      });
      setAuthorPositions((p) => {
        const next = { ...p };
        delete next[idxKey];
        return next;
      });
      setEnrichByIdx((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      setEnrichAcceptedIndices((prev) => ({ ...prev, [itemIndex]: true }));
      if (providerYearApplied) {
        setManualYearDrafts((prev) => {
          const next = { ...prev };
          delete next[itemIndex];
          return next;
        });
        setManualYearErrors((prev) => {
          const next = { ...prev };
          delete next[itemIndex];
          return next;
        });
        setManualYearByIdx((prev) => {
          const next = { ...prev };
          delete next[itemIndex];
          return next;
        });
      }
      setEnrichStatusMsg(
        `Applied accepted metadata to Item #${itemIndex + 1} (provenance preserved as GOOGLE_SCHOLAR) and re-checked duplicates.`
      );
    } catch (err) {
      setEnrichError(err.message || "Failed to re-preview record after applying enrichment.");
    } finally {
      setEnrichLoading(false);
    }
  };

  const handleRejectEnrichment = (itemIndex) => {
    const info = enrichByIdx[itemIndex];
    if (info?.suggestions?.length) {
      setEnrichRejectedKeys((prev) => {
        const next = { ...prev };
        for (const sug of info.suggestions) {
          next[getSuggestionKey(itemIndex, sug)] = true;
        }
        return next;
      });
    }
    setEnrichByIdx((prev) => {
      const next = { ...prev };
      delete next[itemIndex];
      return next;
    });
    setEnrichSelectedChoice((prev) => {
      const next = { ...prev };
      delete next[itemIndex];
      return next;
    });
  };

  const handleRetryProvider = async (itemIndex, provider) => {
    const retryKey = `${itemIndex}:${provider}`;
    if (enrichRetryLoading[retryKey]) return;

    const currentInfo = enrichByIdx[itemIndex];
    const targetPr = currentInfo?.provider_results?.find(
      (pr) => pr?.provider === provider
    );
    const serverAttempts = targetPr?.retry_count ?? 0;
    const prevAttempts = Math.max(serverAttempts, enrichRetryAttempts[retryKey] || 0);
    if (prevAttempts >= MAX_PROVIDER_RETRY_ATTEMPTS) return;
    if (targetPr?.in_progress) return;
    if (targetPr?.next_retry_at && Date.parse(targetPr.next_retry_at) > Date.now()) {
      return;
    }

    const baseRecord =
      (enrichedRecords && enrichedRecords[itemIndex]) ||
      currentInfo?.original ||
      previewData?.items?.find((it) => it.index === itemIndex)?.record;
    if (!baseRecord) return;

    const retryToken = targetPr?.retry_token;
    if (!retryToken) return;

    const nextAttempt = prevAttempts + 1;
    setEnrichRetryLoading((prev) => ({ ...prev, [retryKey]: true }));
    setEnrichRetryErrors((prev) => {
      const next = { ...prev };
      delete next[retryKey];
      return next;
    });

    try {
      const res = await discoveryApi.enrichRetry({
        record: baseRecord,
        providers: [provider],
        index: itemIndex,
        attempt: nextAttempt,
        retry_token: retryToken,
      });
      setCooldownNowMs(Date.now());
      const updatedPr = (res?.provider_results || []).find(
        (pr) => pr?.provider === provider
      );
      setEnrichRetryAttempts((prev) => ({
        ...prev,
        [retryKey]: updatedPr?.retry_count ?? nextAttempt,
      }));

      // Do not overwrite already-accepted faculty choices for this item
      if (enrichAcceptedIndices[itemIndex]) return;

      setEnrichByIdx((prev) => {
        const existing = prev[itemIndex];
        if (!existing) return prev;

        // Keep other providers' results, warnings, and suggestions untouched
        const otherResults = (existing.provider_results || []).filter(
          (pr) => pr?.provider !== provider
        );
        const mergedResults = [...otherResults, ...(res?.provider_results || [])];

        const otherWarnings = (existing.warnings || []).filter(
          (w) => w?.provider !== provider
        );
        const mergedWarnings = [...otherWarnings, ...(res?.warnings || [])];

        const otherSuggestions = (existing.suggestions || []).filter(
          (s) => s?.provider !== provider
        );
        // Keep rejected suggestions rejected
        const newSuggestions = (res?.suggestions || []).filter(
          (s) => !enrichRejectedKeys[getSuggestionKey(itemIndex, s)]
        );
        const mergedSuggestions = [...otherSuggestions, ...newSuggestions];

        return {
          ...prev,
          [itemIndex]: {
            ...existing,
            provider_results: mergedResults,
            warnings: mergedWarnings,
            suggestions: mergedSuggestions,
            status: computeMergedEnrichStatus(mergedSuggestions, mergedResults),
          },
        };
      });
    } catch (err) {
      setCooldownNowMs(Date.now());
      const errData = err?.data;
      if (errData && typeof errData === "object" && (errData.next_retry_at || errData.retry_count !== undefined)) {
        if (typeof errData.retry_count === "number") {
          setEnrichRetryAttempts((prev) => ({
            ...prev,
            [retryKey]: errData.retry_count,
          }));
        }
        setEnrichByIdx((prev) => {
          const existing = prev[itemIndex];
          if (!existing) return prev;
          return {
            ...prev,
            [itemIndex]: {
              ...existing,
              provider_results: (existing.provider_results || []).map((pr) =>
                pr?.provider === provider
                  ? {
                      ...pr,
                      retry_count:
                        typeof errData.retry_count === "number"
                          ? errData.retry_count
                          : pr.retry_count,
                      next_retry_at: errData.next_retry_at ?? pr.next_retry_at,
                      cooldown_reason: errData.cooldown_reason ?? pr.cooldown_reason,
                      in_progress: Boolean(errData.in_progress),
                    }
                  : pr
              ),
            },
          };
        });
      }
      setEnrichRetryErrors((prev) => ({
        ...prev,
        [retryKey]: err.message || `Retry failed for ${provider}.`,
      }));
    } finally {
      setEnrichRetryLoading((prev) => ({ ...prev, [retryKey]: false }));
    }
  };

  const parseStrictManualYear = (raw) => {
    const trimmed = String(raw ?? "").trim();
    if (!trimmed) return { valid: false, value: null, error: "Enter a publication year." };
    if (!/^\d+$/.test(trimmed)) {
      return {
        valid: false,
        value: null,
        error: "Publication year must be a positive integer (>= 1).",
      };
    }
    const parsed = Number(trimmed);
    if (!Number.isInteger(parsed) || parsed < 1) {
      return {
        valid: false,
        value: null,
        error: "Publication year must be a positive integer (>= 1).",
      };
    }
    return { valid: true, value: parsed, error: "" };
  };

  const handleManualYearInputChange = (itemIndex, rawValue) => {
    setManualYearDrafts((prev) => ({ ...prev, [itemIndex]: rawValue }));
    const trimmed = String(rawValue ?? "").trim();
    if (!trimmed) {
      setManualYearErrors((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      return;
    }
    const check = parseStrictManualYear(rawValue);
    setManualYearErrors((prev) => {
      const next = { ...prev };
      if (check.valid) delete next[itemIndex];
      else next[itemIndex] = check.error;
      return next;
    });
  };

  const getAppliedYearString = (itemIndex) => {
    const rec =
      (enrichedRecords && enrichedRecords[itemIndex]) ||
      previewData?.items?.find((it) => it.index === itemIndex)?.record;
    const yr = parseValidYear(rec?.publication_year);
    return yr !== null ? String(yr) : "";
  };

  const isManualYearDirty = (itemIndex) => {
    if (!Object.prototype.hasOwnProperty.call(manualYearDrafts, itemIndex)) {
      return false;
    }
    const draftTrimmed = String(manualYearDrafts[itemIndex] ?? "").trim();
    return draftTrimmed !== getAppliedYearString(itemIndex);
  };

  const handleApplyManualYear = async (itemIndex) => {
    if (!previewData?.items?.length) return;
    const raw = manualYearDrafts[itemIndex];
    const check = parseStrictManualYear(raw);
    if (!check.valid) {
      setManualYearErrors((prev) => ({ ...prev, [itemIndex]: check.error }));
      return;
    }
    const currentRecords =
      enrichedRecords || previewData.items.map((item) => ({ ...(item.record || {}) }));
    const nextRecords = currentRecords.map((rec, i) => {
      if (i !== itemIndex) return rec;
      return {
        ...rec,
        publication_year: check.value,
        metadata_source: rec.metadata_source || "GOOGLE_SCHOLAR",
      };
    });

    setEnrichLoading(true);
    setEnrichError("");
    try {
      const rePreview = await discoveryApi.preview({ records: nextRecords });
      setEnrichedRecords(nextRecords);
      setPreviewData(rePreview);
      setManualYearByIdx((prev) => ({ ...prev, [itemIndex]: true }));
      setManualYearDrafts((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      setManualYearErrors((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      const idxKey = String(itemIndex);
      setConfirmedMatches((m) => {
        const next = { ...m };
        delete next[idxKey];
        return next;
      });
      setAuthorPositions((p) => {
        const next = { ...p };
        delete next[idxKey];
        return next;
      });
      setEnrichStatusMsg(
        `Applied manually entered year (${check.value}) to Item #${itemIndex + 1} (provenance preserved as GOOGLE_SCHOLAR) and re-validated.`
      );
    } catch (err) {
      setEnrichError(err.message || "Failed to re-preview record after setting publication year.");
    } finally {
      setEnrichLoading(false);
    }
  };

  const handleClearManualYear = async (itemIndex) => {
    if (!previewData?.items?.length) return;
    const currentRecords =
      enrichedRecords || previewData.items.map((item) => ({ ...(item.record || {}) }));
    const nextRecords = currentRecords.map((rec, i) => {
      if (i !== itemIndex) return rec;
      return {
        ...rec,
        publication_year: null,
        metadata_source: rec.metadata_source || "GOOGLE_SCHOLAR",
      };
    });

    setEnrichLoading(true);
    setEnrichError("");
    try {
      const rePreview = await discoveryApi.preview({ records: nextRecords });
      setEnrichedRecords(nextRecords);
      setPreviewData(rePreview);
      setManualYearDrafts((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      setManualYearErrors((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      setManualYearByIdx((prev) => {
        const next = { ...prev };
        delete next[itemIndex];
        return next;
      });
      setEnrichStatusMsg(
        `Cleared manual publication year on Item #${itemIndex + 1}; missing-year validation restored.`
      );
    } catch (err) {
      setEnrichError(err.message || "Failed to re-preview record after clearing publication year.");
    } finally {
      setEnrichLoading(false);
    }
  };

  const handleImport = async () => {
    setError("");
    const invalidYearEntries = Object.entries(manualYearErrors).filter(([, msg]) => Boolean(msg));
    if (invalidYearEntries.length > 0) {
      const [badIdx, badMsg] = invalidYearEntries[0];
      setError(`Item #${Number(badIdx) + 1}: ${badMsg}`);
      return;
    }
    const dirtyYearIndex = Object.keys(manualYearDrafts)
      .map(Number)
      .find((idx) => isManualYearDirty(idx));
    if (dirtyYearIndex !== undefined) {
      setError(
        `Item #${dirtyYearIndex + 1}: You have an unapplied publication year change. Click Apply Year before importing.`
      );
      return;
    }
    setLoading(true);
    try {
      const payload = enrichedRecords ? { records: enrichedRecords } : buildPayload();
      const cleanMatches = {};
      const confirmedNewIndices = [];
      for (const [k, v] of Object.entries(confirmedMatches)) {
        if (v === "__NEW__") {
          confirmedNewIndices.push(Number(k));
        } else if (v) {
          cleanMatches[k] = v;
        }
      }
      const cleanPositions = {};
      for (const [k, v] of Object.entries(authorPositions)) {
        if (v) cleanPositions[k] = Number(v);
      }

      const res = await discoveryApi.importRecords({
        ...payload,
        confirmed_matches: cleanMatches,
        confirmed_new_indices: confirmedNewIndices,
        author_positions: cleanPositions,
      });
      setErrorAlert(null);
      setImportResult(res);
      if (onImported) onImported();
    } catch (err) {
      showError(err, "Import failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  // Sorted (non-mutating) derived views preserving original indices for selection & import
  const sortedAutoCandidates = useMemo(() => {
    const raw = autoData?.candidates || [];
    const wrapped = raw.map((item, origIdx) => ({ item, origIdx }));
    return sortDiscoveryEntries(wrapped, ({ item }) => ({
      title: item?.candidate?.title,
      year: item?.candidate?.publication_year,
      classification: item?.deduplication?.classification,
    }));
  }, [autoData]);

  const safeAutoPage = Math.min(
    autoPage,
    Math.max(1, Math.ceil(sortedAutoCandidates.length / DISCOVERY_PAGE_SIZE))
  );
  const paginatedAutoCandidates = useMemo(() => {
    const start = (safeAutoPage - 1) * DISCOVERY_PAGE_SIZE;
    return sortedAutoCandidates.slice(start, start + DISCOVERY_PAGE_SIZE);
  }, [safeAutoPage, sortedAutoCandidates]);

  const sortedFilteredCoverageItems = useMemo(() => {
    const raw = coverageData?.items || [];
    const filtered = raw.filter((entry) => {
      if (coverageFilter === "ALL") return true;
      if (coverageFilter === "AMBIGUOUS") return Boolean(entry.is_ambiguous);
      if (coverageFilter === "MISSING_RL") return entry.researchlens_status === "MISSING";
      if (coverageFilter === "PRESENT_RL") return entry.researchlens_status === "PRESENT";
      if (coverageFilter === "NEEDS_REVIEW") return Boolean(entry.needs_review);
      return entry.coverage === coverageFilter;
    });
    return sortDiscoveryEntries(filtered, (entry) => ({
      title: entry.scholar_item?.record?.title || entry.openalex_item?.candidate?.title,
      year:
        entry.scholar_item?.record?.publication_year ??
        entry.openalex_item?.candidate?.publication_year,
      classification: entry.match_classification,
    }));
  }, [coverageData, coverageFilter]);

  const safeCoveragePage = Math.min(
    coveragePage,
    Math.max(1, Math.ceil(sortedFilteredCoverageItems.length / DISCOVERY_PAGE_SIZE))
  );
  const paginatedCoverageItems = useMemo(() => {
    const start = (safeCoveragePage - 1) * DISCOVERY_PAGE_SIZE;
    return sortedFilteredCoverageItems.slice(start, start + DISCOVERY_PAGE_SIZE);
  }, [safeCoveragePage, sortedFilteredCoverageItems]);

  // Preserve original BibTeX/JSON input order (item.index) so numbering matches position
  // and accepting enriched metadata never moves records across positions or pages.
  const sortedPreviewItems = useMemo(
    () =>
      [...(previewData?.items || [])].sort(
        (a, b) => (a?.index ?? 0) - (b?.index ?? 0)
      ),
    [previewData]
  );

  const safePreviewPage = Math.min(
    previewPage,
    Math.max(1, Math.ceil(sortedPreviewItems.length / DISCOVERY_PAGE_SIZE))
  );
  const paginatedPreviewItems = useMemo(() => {
    const start = (safePreviewPage - 1) * DISCOVERY_PAGE_SIZE;
    return sortedPreviewItems.slice(start, start + DISCOVERY_PAGE_SIZE);
  }, [safePreviewPage, sortedPreviewItems]);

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

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Automatic Historical Works Discovery (OpenAlex & Crossref)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Discover publications using your verified OpenAlex ID or ORCID, review matches, and select works to import.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={autoLoading}
              onClick={() => handleAutoDiscover({ currentYearOnly: false })}
              className="rounded-lg bg-indigo-600 text-white px-4 py-2 text-xs font-medium hover:bg-indigo-700 disabled:opacity-50"
            >
              {autoLoading && autoMode === "all"
                ? "Discovering..."
                : autoData && autoMode === "all"
                ? "Retry Discovery"
                : "Discover My Works"}
            </button>
            <button
              type="button"
              disabled={autoLoading}
              onClick={() => handleAutoDiscover({ currentYearOnly: true })}
              className="rounded-lg border border-indigo-600 bg-white text-indigo-700 px-4 py-2 text-xs font-medium hover:bg-indigo-50 disabled:opacity-50"
            >
              {autoLoading && autoMode === "current_year"
                ? "Discovering Current Year..."
                : "Discover Current Year's Works"}
            </button>
          </div>
        </div>

        <AlertBanner
          type={autoError?.type || "error"}
          title={autoError?.title || ""}
          message={autoError?.message || ""}
          onDismiss={() => setAutoError(null)}
        />

        {autoData && (
          <div className="space-y-3 text-xs">
            {autoData.message && (
              <div className="p-3 rounded-lg border border-amber-200 bg-amber-50 text-amber-800">
                {autoData.message}
              </div>
            )}
            {(autoData.warnings || []).map((w, i) => (
              <div key={i} className="p-2.5 rounded border border-amber-200 bg-amber-50 text-amber-800">
                <strong>{w.provider}:</strong> {w.message}
              </div>
            ))}
            {!autoData.message && (autoData.candidates || []).length === 0 && (
              <div className="p-3 rounded-lg border border-slate-200 bg-slate-50 text-slate-600">
                {autoData.publication_year_filter
                  ? `No publications were found for ${autoData.publication_year_filter}.`
                  : "No matching publications were found."}
              </div>
            )}
            {(autoData.candidates || []).length > 0 && (
              <>
                <div className="flex items-center justify-between">
                  <span className="text-slate-600">
                    Found <strong>{autoData.candidates.length}</strong> candidate(s). Select the works you authored:
                  </span>
                  <button
                    type="button"
                    disabled={autoLoading}
                    onClick={handleAutoImportSelected}
                    className="rounded-lg bg-emerald-600 text-white px-3 py-1.5 font-medium hover:bg-emerald-700 disabled:opacity-50"
                  >
                    Import Selected
                  </button>
                </div>
                <div className="space-y-2">
                  {paginatedAutoCandidates.map(({ item, origIdx: idx }) => {
                    const c = item.candidate;
                    const dedup = item.deduplication;
                    const badge = getAutoClassificationBadge(dedup);
                    const isDiscrepantDoi = isDiscrepantDoiCandidate(dedup);
                    const isFuzzy = dedup?.classification === "FUZZY_DUPLICATE_CANDIDATE";
                    const hasFuzzyDecision = Boolean(autoConfirmedMatches[idx]);
                    const checkboxDisabled = isDiscrepantDoi || (isFuzzy && !hasFuzzyDecision);
                    const discrepancies = dedup?.evidence?.metadata_discrepancies || [];
                    return (
                      <div key={idx} className="rounded-lg border border-slate-200 p-3 space-y-1.5">
                        <label
                          className={`flex items-start gap-2 ${
                            checkboxDisabled ? "cursor-not-allowed opacity-80" : "cursor-pointer"
                          }`}
                        >
                          <input
                            type="checkbox"
                            disabled={checkboxDisabled}
                            checked={Boolean(autoSelected[idx]) && !checkboxDisabled}
                            onChange={(e) =>
                              setAutoSelected((s) => ({ ...s, [idx]: e.target.checked }))
                            }
                          />
                          <div className="flex-1 space-y-0.5">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-semibold text-slate-900">
                                {c.title} ({c.publication_year || "Year missing"})
                              </span>
                              {badge && (
                                <span
                                  className={`px-2 py-0.5 rounded border text-[11px] font-semibold ${badge.className}`}
                                >
                                  {badge.label}
                                </span>
                              )}
                            </div>
                            <div className="text-slate-600">
                              {c.venue_name || "No venue"}
                              {c.doi ? ` • DOI: ${c.doi}` : ""}
                            </div>
                            <div className="text-slate-500">
                              Classification: <strong>{dedup?.classification}</strong>
                              {item.requires_confirmation ? " (Review required)" : ""}
                            </div>
                            {dedup?.evidence?.summary && !isDiscrepantDoi && !isFuzzy && (
                              <div className="text-slate-500">{dedup.evidence.summary}</div>
                            )}
                          </div>
                        </label>
                        {isDiscrepantDoi && (
                          <div className="ml-6 rounded bg-amber-50 border border-amber-200 p-2.5 space-y-1.5 text-amber-900">
                            <div className="font-medium">
                              Metadata discrepancy — review required before reusing. Direct import is disabled.
                            </div>
                            {dedup?.reason && <div>{dedup.reason}</div>}
                            {discrepancies.length > 0 && (
                              <div className="flex flex-wrap gap-1">
                                {discrepancies.map((code) => (
                                  <span
                                    key={code}
                                    className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-[10px] font-semibold"
                                  >
                                    {code}
                                  </span>
                                ))}
                              </div>
                            )}
                            {(dedup.candidates || []).map((cand) => (
                              <div
                                key={cand.id}
                                className="rounded border border-amber-200 bg-white p-2 text-slate-800"
                              >
                                <div className="font-medium">
                                  Existing record: {cand.title} ({cand.publication_year || "Year missing"})
                                </div>
                                <div className="text-slate-600">
                                  {cand.venue_name || "No venue"}
                                  {cand.doi ? ` • DOI: ${cand.doi}` : ""}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                        {isFuzzy && (
                          <div className="ml-6 rounded bg-amber-50 border border-amber-200 p-2.5 space-y-1.5">
                            <div className="font-medium text-amber-900">
                              Possible duplicate — verification required (not a confirmed duplicate). Choose an option to enable import:
                            </div>
                            {dedup?.evidence?.summary && (
                              <div className="text-amber-800">{dedup.evidence.summary}</div>
                            )}
                            {(dedup.candidates || []).map((cand) => (
                              <label key={cand.id} className="flex items-start gap-2 cursor-pointer text-slate-800">
                                <input
                                  type="radio"
                                  name={`auto-match-${idx}`}
                                  checked={autoConfirmedMatches[idx] === cand.id}
                                  onChange={() =>
                                    setAutoConfirmedMatches((m) => ({ ...m, [idx]: cand.id }))
                                  }
                                />
                                <span>
                                  Reuse: <strong>{cand.title}</strong> ({cand.publication_year})
                                  {cand.venue_name ? ` — ${cand.venue_name}` : ""}
                                  {cand.doi ? ` — DOI: ${cand.doi}` : ""}
                                </span>
                              </label>
                            ))}
                            <label className="flex items-start gap-2 cursor-pointer text-slate-800">
                              <input
                                type="radio"
                                name={`auto-match-${idx}`}
                                checked={autoConfirmedMatches[idx] === "__NEW__"}
                                onChange={() =>
                                  setAutoConfirmedMatches((m) => ({ ...m, [idx]: "__NEW__" }))
                                }
                              />
                              <span>Import as new publication (distinct work)</span>
                            </label>
                          </div>
                        )}
                        {Array.isArray(c.authors) && c.authors.length > 0 && !isDiscrepantDoi && (
                          <div className="pl-6 flex flex-wrap items-center gap-2">
                            <span className="text-slate-500">Your position:</span>
                            <select
                              value={autoPositions[idx] || ""}
                              onChange={(e) =>
                                setAutoPositions((p) => ({ ...p, [idx]: e.target.value }))
                              }
                              className="rounded border border-slate-300 px-2 py-1 bg-white"
                            >
                              <option value="">-- Auto / Unspecified --</option>
                              {c.authors.map((a) => (
                                <option key={a.author_position} value={a.author_position}>
                                  #{a.author_position}: {a.author_name}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
                <LocalPaginationBar
                  totalCount={sortedAutoCandidates.length}
                  page={safeAutoPage}
                  onPageChange={setAutoPage}
                />
              </>
            )}
            {autoImportRes && (
              <div className="space-y-2">
                <div className="p-3 rounded-lg border border-emerald-200 bg-emerald-50 text-emerald-800">
                  Imported: Created {autoImportRes.summary?.created_publications ?? 0}, Reused{" "}
                  {autoImportRes.summary?.reused_publications ?? 0}, Review Required{" "}
                  {autoImportRes.summary?.confirmation_required ?? 0}, Associations Created{" "}
                  {autoImportRes.summary?.created_associations ?? 0}, Preserved{" "}
                  {autoImportRes.summary?.preserved_existing_associations ?? 0}, Errors{" "}
                  {autoImportRes.summary?.errors ?? 0}.
                </div>
                {(autoImportRes.results || []).map((it) => (
                  <div
                    key={it.index}
                    className={`p-2 rounded border ${
                      it.action === "ERROR"
                        ? "border-rose-200 bg-rose-50 text-rose-800"
                        : it.action === "CONFIRMATION_REQUIRED"
                        ? "border-amber-200 bg-amber-50 text-amber-900"
                        : "border-slate-200 bg-slate-50 text-slate-700"
                    }`}
                  >
                    Item #{it.index + 1}: <strong>{it.action}</strong>
                    {it.classification ? ` (${it.classification})` : ""}
                    {it.errors?.length ? ` — ${it.errors.join(", ")}` : ""}
                    {it.warnings?.length ? ` — ${it.warnings.join(", ")}` : ""}
                    {it.evidence?.summary ? ` — ${it.evidence.summary}` : ""}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Google Scholar BibTeX / Structured JSON Discovery
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Paste your exported BibTeX or JSON records (or load a local .bib/.json file), preview matches, and confirm your author position.
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
            <button
              type="button"
              onClick={() => handleFormatChange("bibtex")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                format === "bibtex" ? "bg-white shadow-sm text-indigo-700" : "text-slate-600"
              }`}
            >
              BibTeX
            </button>
            <button
              type="button"
              onClick={() => handleFormatChange("records")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                format === "records" ? "bg-white shadow-sm text-indigo-700" : "text-slate-600"
              }`}
            >
              Structured JSON
            </button>
          </div>
        </div>

        <form onSubmit={handlePreview} className="space-y-3">
          <div className="flex items-center gap-3 text-xs">
            <label className="font-medium text-slate-700">Load local file (.bib / .json):</label>
            <input type="file" accept=".bib,.json,.txt" onChange={handleFileRead} />
          </div>

          <textarea
            rows={8}
            required
            value={rawInput}
            onChange={(e) => handleInputChange(e.target.value)}
            placeholder={
              format === "bibtex"
                ? "@article{key, title={Paper Title}, author={Author One and Author Two}, year={2024}, journal={IEEE TSE}}"
                : '[{"title": "Paper Title", "publication_year": 2024, "authors": ["Author One", "Author Two"]}]'
            }
            className="w-full rounded-lg border border-slate-300 p-3 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />

          <div className="flex flex-wrap gap-2">
            <button
              type="submit"
              disabled={loading || coverageLoading}
              className="rounded-lg bg-slate-900 text-white px-4 py-2 text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
            >
              {loading ? "Processing..." : "Preview Matches"}
            </button>
            <button
              type="button"
              disabled={loading || coverageLoading || !rawInput.trim()}
              onClick={handleCompareCoverage}
              className="rounded-lg bg-emerald-700 text-white px-4 py-2 text-sm font-medium hover:bg-emerald-800 disabled:opacity-50"
            >
              {coverageLoading ? "Comparing..." : "Compare Coverage (Scholar vs OpenAlex)"}
            </button>
            {isPreviewCurrent && (
              <button
                type="button"
                disabled={loading || coverageLoading}
                onClick={handleImport}
                className="rounded-lg bg-indigo-600 text-white px-4 py-2 text-sm font-medium hover:bg-indigo-700 disabled:opacity-50"
              >
                Confirm &amp; Import
              </button>
            )}
          </div>
        </form>
      </section>

      <AlertBanner message={coverageError} onDismiss={() => setCoverageError("")} />

      {coverageData && (
        <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-slate-900">
              Unified Publication Coverage Comparison
            </h2>
            <p className="text-xs text-slate-500">
              Compares your uploaded Scholar export, the current OpenAlex retrieval (up to 200 works),
              and ResearchLens. Source coverage and ResearchLens status are tracked independently.
              Use the existing Scholar Import and OpenAlex Import Selected sections below to import missing works.
            </p>
          </div>

          {coverageData.openalex_message && (
            <div className="p-3 rounded-lg border border-amber-200 bg-amber-50 text-xs text-amber-900">
              {coverageData.openalex_message}
            </div>
          )}
          {(coverageData.warnings || []).map((w, i) => (
            <div key={i} className="p-2.5 rounded border border-amber-200 bg-amber-50 text-xs text-amber-800">
              <strong>{w.provider}:</strong> {w.message}
            </div>
          ))}

          <div className="flex flex-wrap gap-2 text-xs font-semibold">
            {coverageData.openalex_available !== false ? (
              <>
                <span className="px-2.5 py-1 rounded bg-emerald-50 text-emerald-800">
                  Both Sources: {coverageData.summary?.in_both ?? 0}
                </span>
                {(coverageData.summary?.possible_matches ?? 0) > 0 && (
                  <span className="px-2.5 py-1 rounded bg-amber-50 text-amber-900 border border-amber-200">
                    Possible Matches: {coverageData.summary.possible_matches}
                  </span>
                )}
                {(coverageData.summary?.ambiguous ?? 0) > 0 && (
                  <span className="px-2.5 py-1 rounded bg-amber-100 text-amber-900 border border-amber-300">
                    Ambiguous: {coverageData.summary.ambiguous}
                  </span>
                )}
                <span className="px-2.5 py-1 rounded bg-indigo-50 text-indigo-800">
                  Scholar Only: {coverageData.summary?.scholar_only ?? 0}
                </span>
                <span className="px-2.5 py-1 rounded bg-rl-info-soft border border-rl-info-border text-rl-info">
                  OpenAlex Only: {coverageData.summary?.openalex_only ?? 0}
                </span>
              </>
            ) : (
              <span className="px-2.5 py-1 rounded bg-amber-100 text-amber-900">
                OpenAlex Coverage Unavailable: {coverageData.summary?.openalex_unavailable ?? 0}
              </span>
            )}
            <span className="px-2.5 py-1 rounded bg-slate-100 text-slate-800">
              Present in ResearchLens: {coverageData.summary?.present_in_researchlens ?? 0}
            </span>
            <span className="px-2.5 py-1 rounded bg-rose-50 text-rose-800">
              Missing from ResearchLens: {coverageData.summary?.missing_from_researchlens ?? 0}
            </span>
            <span className="px-2.5 py-1 rounded bg-amber-50 text-amber-800">
              Needs Review: {coverageData.summary?.needs_review ?? 0}
            </span>
            {(coverageData.summary?.missing_year ?? 0) > 0 && (
              <span className="px-2.5 py-1 rounded bg-amber-50 text-amber-900 border border-amber-200">
                Missing Year: {coverageData.summary.missing_year}
              </span>
            )}
            {(coverageData.summary?.scholar_invalid ?? 0) > 0 && (
              <span className="px-2.5 py-1 rounded bg-rl-crimson-soft border border-rl-crimson-border text-rl-crimson">
                Invalid Scholar Entries: {coverageData.summary.scholar_invalid}
              </span>
            )}
          </div>

          <div className="flex flex-wrap gap-1.5 text-xs">
            {[
              { key: "ALL", label: "All" },
              ...(coverageData.openalex_available !== false
                ? [
                    { key: "IN_BOTH", label: "Both Sources" },
                    { key: "POSSIBLE_MATCH", label: "Possible Match" },
                    { key: "AMBIGUOUS", label: "Ambiguous" },
                    { key: "SCHOLAR_ONLY", label: "Scholar Only" },
                    { key: "OPENALEX_ONLY", label: "OpenAlex Only" },
                  ]
                : [{ key: "OPENALEX_UNAVAILABLE", label: "OpenAlex Unavailable" }]),
              { key: "MISSING_RL", label: "Missing from ResearchLens" },
              { key: "PRESENT_RL", label: "Present in ResearchLens" },
              { key: "NEEDS_REVIEW", label: "Needs Review" },
              { key: "INVALID", label: "Invalid" },
            ].map((f) => (
              <button
                key={f.key}
                type="button"
                onClick={() => {
                  setCoverageFilter(f.key);
                  setCoveragePage(1);
                }}
                className={`px-2.5 py-1 rounded border font-medium ${
                  coverageFilter === f.key
                    ? "bg-slate-900 text-white border-slate-900"
                    : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div className="space-y-2">
            {paginatedCoverageItems.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 py-5 text-center text-xs text-slate-500">
                No coverage items match the selected filter.
              </div>
            ) : (
              paginatedCoverageItems.map((entry, idx) => {
                const sRec = entry.scholar_item?.record;
                const oaCand = entry.openalex_item?.candidate;
                const title = sRec?.title || oaCand?.title || "Untitled / Invalid Entry";
                const year = sRec?.publication_year ?? oaCand?.publication_year ?? "Year missing";
                const doi = sRec?.doi || oaCand?.doi || null;
                const venue = sRec?.venue_name || oaCand?.venue_name || null;
                const discrepancies = entry.match_evidence?.metadata_discrepancies || [];

                const coverageLabel =
                  entry.coverage === "IN_BOTH"
                    ? "Both Sources (Confirmed)"
                    : entry.coverage === "POSSIBLE_MATCH"
                    ? "Possible Match (Review Required)"
                    : entry.coverage === "SCHOLAR_ONLY"
                    ? "Not found in current OpenAlex retrieval"
                    : entry.coverage === "OPENALEX_ONLY"
                    ? "Not found in uploaded Scholar export"
                    : entry.coverage === "OPENALEX_UNAVAILABLE"
                    ? "OpenAlex coverage unavailable"
                    : "Invalid Scholar Entry";

                return (
                  <div
                    key={idx}
                    className={`rounded-lg border p-3 space-y-1 text-xs ${
                      entry.coverage === "POSSIBLE_MATCH" || entry.is_ambiguous
                        ? "border-amber-200 bg-amber-50/40"
                        : "border-slate-200"
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold text-slate-900">
                        {title} ({year})
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <span
                          className={`px-2 py-0.5 rounded border font-medium ${
                            entry.coverage === "IN_BOTH"
                              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                              : entry.coverage === "POSSIBLE_MATCH"
                              ? "border-amber-300 bg-amber-50 text-amber-900"
                              : "border-slate-200 bg-slate-50 text-slate-700"
                          }`}
                        >
                          {coverageLabel}
                        </span>
                        {entry.match_classification && entry.coverage !== "INVALID" && (
                          <span className="px-2 py-0.5 rounded border border-slate-200 bg-white text-slate-700 font-medium">
                            {entry.match_classification}
                          </span>
                        )}
                        {entry.missing_year && (
                          <span className="px-2 py-0.5 rounded border border-amber-300 bg-amber-50 text-amber-900 font-medium">
                            {entry.year_required_for_import
                              ? "Missing Year (required to import)"
                              : "Missing Year in one source"}
                          </span>
                        )}
                        {entry.researchlens_status && (
                          <span
                            className={`px-2 py-0.5 rounded border font-semibold ${
                              entry.researchlens_status === "PRESENT"
                                ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                                : entry.researchlens_status === "NEEDS_REVIEW"
                                ? "bg-amber-50 text-amber-800 border-amber-200"
                                : "bg-rose-50 text-rose-700 border-rose-200"
                            }`}
                          >
                            ResearchLens: {entry.researchlens_status}
                          </span>
                        )}
                        {entry.is_ambiguous && (
                          <span className="px-2 py-0.5 rounded border border-amber-300 bg-amber-100 text-amber-900 font-medium">
                            Ambiguous ({entry.match_basis})
                          </span>
                        )}
                      </div>
                    </div>
                    <div className="text-slate-600">
                      {venue || "No venue"}
                      {doi ? ` • DOI: ${doi}` : ""}
                      {entry.match_basis && entry.match_basis !== "NONE"
                        ? ` • Match: ${entry.match_basis}`
                        : ""}
                    </div>
                    {entry.match_evidence?.summary && (
                      <div className="text-slate-600">{entry.match_evidence.summary}</div>
                    )}
                    {discrepancies.length > 0 && (
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        {discrepancies.map((code) => (
                          <span
                            key={code}
                            className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-[10px] font-semibold text-amber-900"
                          >
                            {code}
                          </span>
                        ))}
                      </div>
                    )}
                    {entry.coverage === "INVALID" && (entry.scholar_item?.errors || []).length > 0 && (
                      <div className="text-rose-700">
                        Errors: {entry.scholar_item.errors.join("; ")}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
          <LocalPaginationBar
            totalCount={sortedFilteredCoverageItems.length}
            page={safeCoveragePage}
            onPageChange={setCoveragePage}
          />
        </section>
      )}

      {previewData && (
        <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
          <div className="flex flex-wrap gap-2 text-xs font-semibold">
            <span className="px-2.5 py-1 rounded bg-slate-100 text-slate-700">
              Total: {previewData.summary?.total}
            </span>
            <span className="px-2.5 py-1 rounded bg-indigo-50 text-indigo-700">
              NEW: {previewData.summary?.NEW}
            </span>
            <span className="px-2.5 py-1 rounded bg-emerald-50 text-emerald-700">
              EXACT_DOI_MATCH: {previewData.summary?.EXACT_DOI_MATCH}
            </span>
            <span className="px-2.5 py-1 rounded bg-emerald-50 text-emerald-700">
              STRONG_BIBLIOGRAPHIC_MATCH: {previewData.summary?.STRONG_BIBLIOGRAPHIC_MATCH ?? 0}
            </span>
            <span className="px-2.5 py-1 rounded bg-amber-50 text-amber-700">
              FUZZY_DUPLICATE_CANDIDATE: {previewData.summary?.FUZZY_DUPLICATE_CANDIDATE ?? 0}
            </span>
            <span className="px-2.5 py-1 rounded bg-rose-50 text-rose-700">
              INVALID: {previewData.summary?.INVALID}
            </span>
            <button
              type="button"
              disabled={enrichLoading || loading}
              onClick={handleEnrichMissing}
              className="ml-auto rounded-lg bg-slate-900 text-white px-3 py-1.5 font-medium hover:bg-slate-800 disabled:opacity-50"
            >
              {enrichLoading ? "Enriching..." : "Enrich Missing Metadata"}
            </button>
          </div>

          <AlertBanner message={enrichError} onDismiss={() => setEnrichError("")} />
          <AlertBanner
            type="success"
            message={enrichStatusMsg}
            onDismiss={() => setEnrichStatusMsg("")}
          />

          {(() => {
            const preCounts = { ready: 0, requiresReview: 0, invalid: 0 };
            for (const item of previewData.items || []) {
              const idxKey = String(item.index);
              const decision = confirmedMatches[idxKey];
              const hasPos = Boolean(authorPositions[idxKey]);
              if (item.classification === "INVALID") {
                preCounts.invalid += 1;
              } else if (isDiscrepantDoiCandidate(item)) {
                preCounts.requiresReview += 1;
              } else if (item.classification === "FUZZY_DUPLICATE_CANDIDATE") {
                if (decision && hasPos) preCounts.ready += 1;
                else preCounts.requiresReview += 1;
              } else if (
                item.classification === "NEW" ||
                canSafelyReuseAutoCandidate(item)
              ) {
                if (hasPos) preCounts.ready += 1;
                else preCounts.requiresReview += 1;
              }
            }
            return (
              <div className="flex flex-wrap items-center gap-2 text-xs bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
                <span className="font-semibold text-slate-700">Pre-Import Summary:</span>
                <span className="text-emerald-700 font-medium">Ready: {preCounts.ready}</span>
                <span className="text-amber-800 font-medium">
                  Requires Review: {preCounts.requiresReview}
                </span>
                <span className="text-rose-700 font-medium">Invalid: {preCounts.invalid}</span>
                {preCounts.requiresReview > 0 && (
                  <span className="text-slate-500">
                    (Existing associations on matched publications are preserved automatically without selecting a position.)
                  </span>
                )}
              </div>
            );
          })()}

          <div className="space-y-3">
            {paginatedPreviewItems.map((item) => {
              const idxKey = String(item.index);
              const candidateList = item.candidates || [];
              const parsedAuthors = item.record?.authors || [];
              const decision = confirmedMatches[idxKey] || "";
              const isConfirmedNew = decision === "__NEW__";
              const isDiscrepantDoi = isDiscrepantDoiCandidate(item);
              const isFuzzy = item.classification === "FUZZY_DUPLICATE_CANDIDATE";
              const isSafeReuse = canSafelyReuseAutoCandidate(item);
              const badge = getAutoClassificationBadge(item);
              const discrepancies = item.evidence?.metadata_discrepancies || [];
              const selectedCandidate = !isConfirmedNew
                ? candidateList.find((c) => c.id === decision)
                : null;
              const positionChoices =
                isSafeReuse && candidateList[0]
                  ? candidateList[0].authors || []
                  : isFuzzy
                  ? isConfirmedNew
                    ? parsedAuthors
                    : selectedCandidate
                    ? selectedCandidate.authors || []
                    : []
                  : parsedAuthors;
              const showPositionSelector =
                item.classification !== "INVALID" &&
                !isDiscrepantDoi &&
                (!isFuzzy || Boolean(decision)) &&
                positionChoices.length > 0;

              const selectDecision = (nextValue) => {
                setConfirmedMatches((m) => ({ ...m, [idxKey]: nextValue }));
                setAuthorPositions((p) => {
                  const next = { ...p };
                  delete next[idxKey];
                  return next;
                });
              };

              const missingMetaFields = item.record ? getMissingEnrichFields(item.record) : [];
              const missingYear = item.record && !parseValidYear(item.record.publication_year);
              const enrichInfo = enrichByIdx[item.index] || null;
              const enrichSuggestions = enrichInfo?.suggestions || [];
              const chosenIdx = enrichSelectedChoice[item.index];
              const activeSuggestion =
                enrichInfo?.status === "AMBIGUOUS"
                  ? typeof chosenIdx === "number"
                    ? enrichSuggestions[chosenIdx] || null
                    : null
                  : enrichSuggestions.length === 1
                  ? enrichSuggestions[0]
                  : typeof chosenIdx === "number"
                  ? enrichSuggestions[chosenIdx] || null
                  : enrichSuggestions[0] || null;

              return (
                <div
                  key={item.index}
                  className="rounded-lg border border-slate-200 p-4 space-y-2 text-sm"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">
                      Item #{item.index + 1}: {item.record?.title || "(Invalid Record)"}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {badge && (
                        <span
                          className={`px-2 py-0.5 rounded border text-xs font-semibold ${badge.className}`}
                        >
                          {badge.label}
                        </span>
                      )}
                      <span className="px-2 py-0.5 rounded text-xs font-semibold bg-slate-100 text-slate-700">
                        {item.classification}
                      </span>
                    </div>
                  </div>

                  {missingMetaFields.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <span className="text-slate-500 font-medium">Missing metadata:</span>
                      {missingMetaFields.map((field) => (
                        <span
                          key={field}
                          className={`px-1.5 py-0.5 rounded border font-medium ${
                            field === "publication_year"
                              ? "border-rose-300 bg-rose-50 text-rose-800"
                              : "border-amber-200 bg-amber-50 text-amber-800"
                          }`}
                        >
                          {ENRICHABLE_FIELD_LABELS[field] || field}
                          {field === "publication_year" ? " (required to import)" : ""}
                        </span>
                      ))}
                    </div>
                  )}

                  {(missingYear || manualYearByIdx[item.index]) && (
                    <div
                      className={`text-xs rounded px-2.5 py-2 space-y-1.5 border ${
                        missingYear
                          ? "text-rose-800 bg-rose-50 border-rose-200"
                          : "text-emerald-900 bg-emerald-50 border-emerald-200"
                      }`}
                    >
                      <div>
                        {missingYear
                          ? "Missing required publication year — recover it via enrichment or enter a verified year manually to import."
                          : `Publication year set manually (${item.record?.publication_year}) — provenance preserved as GOOGLE_SCHOLAR.`}
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <label
                          htmlFor={`manual-year-${item.index}`}
                          className="font-medium text-slate-800"
                        >
                          Publication Year
                        </label>
                        <input
                          id={`manual-year-${item.index}`}
                          type="text"
                          inputMode="numeric"
                          placeholder="e.g. 2024"
                          disabled={enrichLoading}
                          value={
                            manualYearDrafts[item.index] !== undefined
                              ? manualYearDrafts[item.index]
                              : item.record?.publication_year ?? ""
                          }
                          onChange={(e) =>
                            handleManualYearInputChange(item.index, e.target.value)
                          }
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              e.preventDefault();
                              handleApplyManualYear(item.index);
                            }
                          }}
                          className="w-28 rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-900"
                        />
                        <button
                          type="button"
                          disabled={enrichLoading || Boolean(manualYearErrors[item.index])}
                          onClick={() => handleApplyManualYear(item.index)}
                          className="rounded bg-slate-800 text-white px-2.5 py-1 text-[11px] font-medium hover:bg-slate-900 disabled:opacity-50"
                        >
                          Apply Year
                        </button>
                        {manualYearByIdx[item.index] && (
                          <button
                            type="button"
                            disabled={enrichLoading}
                            onClick={() => handleClearManualYear(item.index)}
                            className="rounded border border-slate-300 bg-white text-slate-700 px-2.5 py-1 text-[11px] font-medium hover:bg-slate-50 disabled:opacity-50"
                          >
                            Clear
                          </button>
                        )}
                      </div>
                      {manualYearErrors[item.index] ? (
                        <div className="text-rose-700 font-medium">
                          {manualYearErrors[item.index]}
                        </div>
                      ) : isManualYearDirty(item.index) ? (
                        <div className="text-amber-900 font-medium">
                          You have an unapplied publication year change. Click Apply Year before importing
                          {manualYearByIdx[item.index] &&
                          !String(manualYearDrafts[item.index] ?? "").trim()
                            ? " (or click Clear to remove it)."
                            : "."}
                        </div>
                      ) : null}
                    </div>
                  )}

                  {enrichInfo && (
                    <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-3 space-y-2 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-indigo-900">
                          Metadata Enrichment ({enrichInfo.status})
                        </span>
                        <button
                          type="button"
                          onClick={() => handleRejectEnrichment(item.index)}
                          className="text-slate-600 underline hover:text-slate-900"
                        >
                          Reject / Dismiss
                        </button>
                      </div>

                      {(enrichInfo.provider_results || []).length > 0 ? (
                        <div className="space-y-1.5">
                          {(enrichInfo.provider_results || []).map((pr) => {
                            const retryKey = `${item.index}:${pr.provider}`;
                            const isRetrying = Boolean(enrichRetryLoading[retryKey]) || Boolean(pr.in_progress);
                            const maxRetries = pr.max_retries || MAX_PROVIDER_RETRY_ATTEMPTS;
                            const attemptsUsed = Math.max(
                              pr.retry_count ?? 0,
                              enrichRetryAttempts[retryKey] || 0
                            );
                            const limitReached = attemptsUsed >= maxRetries;
                            const cooldownTargetMs = pr.next_retry_at
                              ? Date.parse(pr.next_retry_at)
                              : NaN;
                            const cooldownRemainingSec = Number.isFinite(cooldownTargetMs)
                              ? Math.max(0, Math.ceil((cooldownTargetMs - cooldownNowMs) / 1000))
                              : 0;
                            const isCooldownActive = cooldownRemainingSec > 0;
                            const retryErr = enrichRetryErrors[retryKey];
                            const isFailed =
                              pr.outcome && pr.outcome !== "SUCCESS" && pr.outcome !== "EMPTY";
                            return (
                              <div
                                key={pr.provider}
                                className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-200 bg-white px-2.5 py-1.5"
                              >
                                <div className="space-y-0.5 text-[11px]">
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    <span className="font-semibold text-slate-800">
                                      {pr.provider}
                                    </span>
                                    <span
                                      className={`px-1.5 py-0.5 rounded font-medium ${
                                        pr.outcome === "SUCCESS"
                                          ? "bg-emerald-50 text-emerald-800"
                                          : pr.outcome === "EMPTY"
                                          ? "bg-slate-100 text-slate-600"
                                          : pr.outcome === "RATE_LIMITED"
                                          ? "bg-amber-100 text-amber-900"
                                          : "bg-rose-50 text-rose-800"
                                      }`}
                                    >
                                      {pr.outcome}
                                    </span>
                                    {(attemptsUsed > 0 || pr.retryable) && (
                                      <span className="text-slate-500">
                                        Retries: {attemptsUsed}/{maxRetries}
                                      </span>
                                    )}
                                    {isCooldownActive && !limitReached && isFailed && pr.retryable && (
                                      <span className="text-amber-800 font-medium">
                                        Cooldown: {cooldownRemainingSec}s
                                      </span>
                                    )}
                                  </div>
                                  {isFailed && pr.message && (
                                    <div className="text-amber-900">{pr.message}</div>
                                  )}
                                  {pr.cooldown_reason === "DAILY_BUDGET_EXHAUSTED" && (
                                    <div className="text-rose-800">
                                      Daily API budget exhausted. Retry will be available after the provider reset.
                                    </div>
                                  )}
                                  {pr.cooldown_reason === "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET" && (
                                    <div className="text-rose-800">
                                      Daily API budget exhausted and the provider did not supply a reset time. Retry is disabled until a future enrichment run confirms budget reset.
                                    </div>
                                  )}
                                  {pr.outcome === "RATE_LIMITED" &&
                                    pr.cooldown_reason !== "DAILY_BUDGET_EXHAUSTED" &&
                                    pr.cooldown_reason !== "DAILY_BUDGET_EXHAUSTED_UNKNOWN_RESET" && (
                                    <div className="text-amber-800">
                                      Provider is rate-limiting requests (HTTP 429). Please wait before retrying
                                      {pr.retry_after_seconds
                                        ? ` (~${Math.ceil(pr.retry_after_seconds)}s suggested)`
                                        : ""}
                                      .
                                    </div>
                                  )}
                                  {retryErr && (
                                    <div className="text-rose-700">{retryErr}</div>
                                  )}
                                </div>
                                {((pr.retryable && pr.retry_token) || (limitReached && isFailed)) && (
                                  <button
                                    type="button"
                                    disabled={isRetrying || limitReached || isCooldownActive}
                                    onClick={() => handleRetryProvider(item.index, pr.provider)}
                                    className="px-2.5 py-1 rounded border border-indigo-300 bg-indigo-50 text-indigo-800 font-medium hover:bg-indigo-100 disabled:opacity-50 disabled:cursor-not-allowed text-[11px]"
                                  >
                                    {isRetrying
                                      ? "Retrying..."
                                      : limitReached
                                      ? `Limit reached (${maxRetries}/${maxRetries})`
                                      : isCooldownActive && isFailed && pr.retryable
                                      ? `Wait ${cooldownRemainingSec}s`
                                      : `Retry ${pr.provider}`}
                                  </button>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      ) : (
                        (enrichInfo.warnings || []).map((w, wi) => (
                          <div key={wi} className="text-amber-800">
                            <strong>{w.provider}:</strong> {w.message}
                          </div>
                        ))
                      )}

                      {enrichSuggestions.length === 0 && (
                        <div
                          className={
                            enrichInfo.status === "PROVIDER_ERROR"
                              ? "text-rose-800 font-medium"
                              : enrichInfo.status === "PARTIAL_ERROR"
                              ? "text-amber-900 font-medium"
                              : enrichInfo.status === "MATCH_NO_FILLABLE_FIELDS"
                              ? "text-indigo-900 font-medium"
                              : "text-slate-600"
                          }
                        >
                          {enrichInfo.status === "PROVIDER_ERROR"
                            ? "Both Crossref and OpenAlex failed for this record. Original metadata is unchanged."
                            : enrichInfo.status === "PARTIAL_ERROR"
                            ? "Incomplete check: one provider failed while the other returned no matching metadata. Original metadata is unchanged."
                            : enrichInfo.status === "MATCH_NO_FILLABLE_FIELDS"
                            ? "A matching publication was found, but it did not contain any additional missing metadata to fill."
                            : "No matching provider metadata found to fill missing fields."}
                        </div>
                      )}

                      {enrichInfo.status === "AMBIGUOUS" && enrichSuggestions.length > 0 && (
                        <div className="text-amber-900 font-medium">
                          Multiple plausible candidates found — select one manually or reject.
                        </div>
                      )}

                      {enrichSuggestions.length > 0 && (
                        <div className="space-y-2">
                          {enrichSuggestions.map((sug, sIdx) => (
                            <label
                              key={`${sug.provider}-${sIdx}`}
                              className="flex items-start gap-2 rounded border border-indigo-100 bg-white p-2 cursor-pointer"
                            >
                              {enrichSuggestions.length > 1 && (
                                <input
                                  type="radio"
                                  name={`enrich-${item.index}`}
                                  checked={chosenIdx === sIdx}
                                  onChange={() =>
                                    setEnrichSelectedChoice((prev) => ({
                                      ...prev,
                                      [item.index]: sIdx,
                                    }))
                                  }
                                />
                              )}
                              <div className="space-y-0.5 flex-1">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800 font-semibold text-[10px]">
                                    {sug.provider}
                                  </span>
                                  <span className="text-slate-500">{sug.match_tier}</span>
                                  {sug.search_stage === "fallback" && (
                                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 text-[10px]">
                                      Title fallback
                                    </span>
                                  )}
                                  {sug.has_year_discrepancy && (
                                    <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-900 border border-amber-300 font-medium text-[10px]">
                                      Year differs: Scholar {sug.scholar_year} vs Provider {sug.candidate_year}
                                    </span>
                                  )}
                                  {sug.has_venue_conflict && (
                                    <span className="px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-medium text-[10px]">
                                      Venue differs — verify version
                                    </span>
                                  )}
                                </div>
                                <div className="text-slate-900 font-medium">
                                  {sug.candidate?.title}
                                </div>
                                <div className="text-slate-600">
                                  Will fill:{" "}
                                  <strong>
                                    {sug.fields_to_fill
                                      .map((f) => {
                                        const rawVal = sug.fillable_fields[f];
                                        const formatted = Array.isArray(rawVal)
                                          ? rawVal.join(", ")
                                          : typeof rawVal === "string" && f === "abstract" && rawVal.length > 160
                                          ? `${rawVal.slice(0, 160)}...`
                                          : rawVal;
                                        return `${ENRICHABLE_FIELD_LABELS[f] || f}: ${formatted}`;
                                      })
                                      .join(" • ")}
                                  </strong>
                                </div>
                              </div>
                            </label>
                          ))}
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              disabled={enrichLoading || !activeSuggestion}
                              onClick={() => handleAcceptEnrichment(item.index, activeSuggestion)}
                              className="rounded bg-indigo-600 text-white px-3 py-1 font-medium hover:bg-indigo-700 disabled:opacity-50"
                            >
                              Accept Suggestion
                            </button>
                            <button
                              type="button"
                              disabled={enrichLoading}
                              onClick={() => handleRejectEnrichment(item.index)}
                              className="rounded border border-slate-300 bg-white text-slate-700 px-3 py-1 font-medium hover:bg-slate-50"
                            >
                              Reject
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {item.evidence?.summary && !isDiscrepantDoi && !isFuzzy && (
                    <div className="text-xs text-slate-500">{item.evidence.summary}</div>
                  )}

                  {item.errors?.length > 0 && (
                    <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2">
                      {item.errors.join(" | ")}
                    </div>
                  )}

                  {isDiscrepantDoi && (
                    <div className="bg-amber-50 border border-amber-200 rounded p-3 space-y-1.5 text-xs text-amber-900">
                      <div className="font-semibold">
                        Metadata discrepancy — review required before reusing. Direct reuse is disabled.
                      </div>
                      {item.reason && <div>{item.reason}</div>}
                      {discrepancies.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {discrepancies.map((code) => (
                            <span
                              key={code}
                              className="px-1.5 py-0.5 rounded bg-amber-100 border border-amber-300 text-[10px] font-semibold"
                            >
                              {code}
                            </span>
                          ))}
                        </div>
                      )}
                      {candidateList.map((cand) => (
                        <div
                          key={cand.id}
                          className="rounded border border-amber-200 bg-white p-2 text-slate-800"
                        >
                          <div className="font-medium">
                            Existing record: {cand.title} ({cand.publication_year || "Year missing"})
                          </div>
                          <div className="text-slate-600">
                            {cand.venue_name || "No venue"}
                            {cand.doi ? ` • DOI: ${cand.doi}` : ""}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {isFuzzy && (
                    <div className="bg-amber-50 border border-amber-200 rounded p-3 space-y-2 text-xs">
                      <div className="font-semibold text-amber-900">
                        Possible duplicate — verification required (not a confirmed duplicate). Select a matching publication, import as new, or leave unselected to skip:
                      </div>
                      {item.evidence?.summary && (
                        <div className="text-amber-800">{item.evidence.summary}</div>
                      )}
                      {candidateList.map((cand) => (
                        <label key={cand.id} className="flex items-start gap-2 cursor-pointer">
                          <input
                            type="radio"
                            name={`match-${idxKey}`}
                            checked={decision === cand.id}
                            onChange={() => selectDecision(cand.id)}
                          />
                          <span>
                            Reuse: <strong>{cand.title}</strong> ({cand.publication_year})
                            {cand.venue_name ? ` — ${cand.venue_name}` : ""}
                            {cand.doi ? ` — DOI: ${cand.doi}` : ""}
                          </span>
                        </label>
                      ))}
                      <label className="flex items-start gap-2 cursor-pointer pt-1 border-t border-amber-200">
                        <input
                          type="radio"
                          name={`match-${idxKey}`}
                          checked={isConfirmedNew}
                          onChange={() => selectDecision("__NEW__")}
                        />
                        <span>
                          <strong>Import as new publication</strong> (different from the candidate(s) above)
                        </span>
                      </label>
                    </div>
                  )}

                  {showPositionSelector && (
                    <div className="pt-1 flex flex-wrap items-center gap-2 text-xs">
                      <label className="font-medium text-slate-700">
                        Confirm your author position (
                        {isSafeReuse || selectedCandidate
                          ? "canonical author list"
                          : "parsed Scholar author list"}
                        ):
                      </label>
                      <select
                        value={authorPositions[idxKey] || ""}
                        onChange={(e) =>
                          setAuthorPositions((p) => ({ ...p, [idxKey]: e.target.value }))
                        }
                        className="rounded border border-slate-300 px-2 py-1 bg-white"
                      >
                        <option value="">-- Not confirmed (will skip if needed) --</option>
                        {positionChoices.map((a) => (
                          <option key={a.author_position} value={a.author_position}>
                            #{a.author_position}: {a.author_name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <LocalPaginationBar
            totalCount={sortedPreviewItems.length}
            page={safePreviewPage}
            onPageChange={setPreviewPage}
          />
        </section>
      )}

      {importResult && (
        <section className="bg-white rounded-xl border border-emerald-200 p-5 space-y-3">
          <h3 className="text-base font-semibold text-slate-900">Import Summary</h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2 text-xs">
            <div className="p-2 rounded bg-slate-50 border">
              Created Pubs: <strong>{importResult.created_publications}</strong>
            </div>
            <div className="p-2 rounded bg-slate-50 border">
              Reused Pubs: <strong>{importResult.reused_publications}</strong>
            </div>
            <div className="p-2 rounded bg-slate-50 border">
              New Pending: <strong>{importResult.created_pending_associations}</strong>
            </div>
            <div className="p-2 rounded bg-slate-50 border">
              Preserved: <strong>{importResult.preserved_existing_associations}</strong>
            </div>
            <div className="p-2 rounded bg-slate-50 border">
              Skipped: <strong>{importResult.skipped_unconfirmed_candidates}</strong>
            </div>
            <div className="p-2 rounded bg-slate-50 border">
              Errors: <strong>{importResult.errors}</strong>
            </div>
          </div>

          <div className="space-y-1.5 text-xs">
            {(importResult.items || []).map((it) => (
              <div
                key={it.index}
                className={`flex items-center justify-between gap-2 p-2 rounded border ${
                  it.action === "ERROR"
                    ? "border-rose-200 bg-rose-50 text-rose-800"
                    : it.action === "CONFIRMATION_REQUIRED"
                    ? "border-amber-200 bg-amber-50 text-amber-900"
                    : "border-slate-200"
                }`}
              >
                <span>
                  Item #{it.index + 1} ({it.classification}) —{" "}
                  <strong>{it.action}</strong>
                  {it.reason ? `: ${it.reason}` : ""}
                  {it.warnings?.length && it.warnings[0] !== it.reason
                    ? ` — ${it.warnings.join(", ")}`
                    : ""}
                  {it.errors?.length ? `: ${it.errors.join(", ")}` : ""}
                  {it.evidence?.summary ? ` — ${it.evidence.summary}` : ""}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
