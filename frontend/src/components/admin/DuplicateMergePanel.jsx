import { useEffect, useRef, useState } from "react";
import { publicationsApi } from "../../api/client.js";
import AlertBanner from "../AlertBanner.jsx";

function normalizeDoiClient(doi) {
  if (!doi || typeof doi !== "string") return "";
  return doi
    .trim()
    .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
    .replace(/^doi:\s*/i, "")
    .trim()
    .toLowerCase();
}

export default function DuplicateMergePanel({ onMerged }) {
  const [searchQ, setSearchQ] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [searching, setSearching] = useState(false);

  const [sourcePub, setSourcePub] = useState(null);
  const [targetPub, setTargetPub] = useState(null);
  const [sourceIdInput, setSourceIdInput] = useState("");
  const [targetIdInput, setTargetIdInput] = useState("");
  const [loadingSource, setLoadingSource] = useState(false);
  const [loadingTarget, setLoadingTarget] = useState(false);
  const [confirmMerge, setConfirmMerge] = useState(false);

  const sourceReqIdRef = useRef(0);
  const targetReqIdRef = useRef(0);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const [merging, setMerging] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const handleSearch = async (e) => {
    e.preventDefault();
    setSearching(true);
    setError("");
    try {
      const res = await publicationsApi.listAdmin({ q: searchQ.trim() });
      setSearchResults(Array.isArray(res?.results) ? res.results : []);
    } catch (err) {
      setError(err.message || "Failed to search canonical publications.");
    } finally {
      setSearching(false);
    }
  };

  const loadById = async (pubId, slot) => {
    const trimmed = pubId.trim();
    if (!trimmed) return;

    const isSource = slot === "source";
    const reqIdRef = isSource ? sourceReqIdRef : targetReqIdRef;
    const setLoading = isSource ? setLoadingSource : setLoadingTarget;
    const setPub = isSource ? setSourcePub : setTargetPub;
    const setIdInput = isSource ? setSourceIdInput : setTargetIdInput;

    const reqId = ++reqIdRef.current;
    setLoading(true);
    setError("");
    setSuccess("");
    setConfirmMerge(false);
    try {
      const pub = await publicationsApi.getAdminDetail(trimmed);
      if (!isMountedRef.current || reqIdRef.current !== reqId) return;
      setPub(pub);
      setIdInput(pub.id);
    } catch (err) {
      if (!isMountedRef.current || reqIdRef.current !== reqId) return;
      setPub(null);
      setError(err.message || `Could not load ${slot} publication (${trimmed}).`);
    } finally {
      if (isMountedRef.current && reqIdRef.current === reqId) {
        setLoading(false);
      }
    }
  };

  const srcDoi = normalizeDoiClient(sourcePub?.doi);
  const tgtDoi = normalizeDoiClient(targetPub?.doi);
  const hasDoiConflict = Boolean(srcDoi && tgtDoi && srcDoi !== tgtDoi);

  const sourceMatchesInput = Boolean(sourcePub?.id && sourcePub.id === sourceIdInput.trim());
  const targetMatchesInput = Boolean(targetPub?.id && targetPub.id === targetIdInput.trim());
  const bothLoadedAndMatched = sourceMatchesInput && targetMatchesInput;
  const sameSelection = bothLoadedAndMatched && sourcePub.id === targetPub.id;

  const canSubmitMerge =
    !merging &&
    !loadingSource &&
    !loadingTarget &&
    bothLoadedAndMatched &&
    !sameSelection &&
    !hasDoiConflict &&
    confirmMerge;

  const handleMerge = async () => {
    if (!canSubmitMerge) return;

    const srcId = sourcePub.id;
    const tgtId = targetPub.id;
    setMerging(true);
    setError("");
    setSuccess("");
    try {
      const res = await publicationsApi.merge({
        source_publication_id: srcId,
        target_publication_id: tgtId,
      });
      setSuccess(
        `Merged publication ${srcId} into canonical target ${res.target_publication_id}.`
      );
      setSourcePub(null);
      setSourceIdInput("");
      setTargetPub(res.target_publication || null);
      setTargetIdInput(res.target_publication?.id || tgtId);
      setConfirmMerge(false);
      setSearchResults((prev) => prev.filter((item) => item.id !== srcId));
      if (onMerged) {
        await onMerged();
      }
    } catch (err) {
      setError(err.message || "Merge failed.");
    } finally {
      setMerging(false);
    }
  };

  const compareFields = [
    { label: "Title", key: "title" },
    { label: "Year", key: "publication_year" },
    { label: "DOI", key: "doi" },
    { label: "Venue", key: "venue_name" },
    { label: "Venue Type", key: "venue_type" },
    { label: "Publisher", key: "publisher" },
    { label: "Paper URL", key: "paper_url" },
    { label: "Metadata Source", key: "metadata_source" },
  ];

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
      <div>
        <h2 className="text-lg font-semibold text-slate-900">
          Duplicate Publication Review & Merge (Super Admin)
        </h2>
        <p className="text-xs text-slate-600 mt-1">
          Select a duplicate <strong>Source</strong> publication to merge into the canonical{" "}
          <strong>Target</strong> publication. Both records must be loaded and verified before
          merging. The target record remains canonical and preserves existing faculty associations;
          the source record is deleted after reconciliation.
        </p>
      </div>

      <AlertBanner message={error} onDismiss={() => setError("")} />
      {success && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-sm text-emerald-800">
          {success}
        </div>
      )}

      <form onSubmit={handleSearch} className="flex flex-wrap gap-2">
        <input
          type="text"
          value={searchQ}
          onChange={(e) => setSearchQ(e.target.value)}
          placeholder="Search all canonical publications by title, DOI, or author..."
          className="flex-1 min-w-[240px] px-3 py-2 rounded-lg border border-slate-300 text-sm"
        />
        <button
          type="submit"
          disabled={searching}
          className="px-4 py-2 rounded-lg bg-slate-900 text-white text-sm font-medium hover:bg-slate-800 disabled:opacity-50"
        >
          {searching ? "Searching..." : "Search"}
        </button>
      </form>

      {searchResults.length > 0 && (
        <div className="border border-slate-200 rounded-lg divide-y divide-slate-100 max-h-60 overflow-y-auto">
          {searchResults.map((pub) => (
            <div
              key={pub.id}
              className="p-3 flex flex-wrap items-center justify-between gap-2 text-xs"
            >
              <div className="min-w-0 flex-1">
                <div className="font-medium text-slate-900 truncate">{pub.title}</div>
                <div className="text-slate-500">
                  {pub.publication_year} &middot; {pub.doi || "No DOI"} &middot; ID: {pub.id}
                </div>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => {
                    sourceReqIdRef.current += 1;
                    setLoadingSource(false);
                    setSourcePub(pub);
                    setSourceIdInput(pub.id);
                    setConfirmMerge(false);
                    setError("");
                  }}
                  className="px-2.5 py-1 rounded border border-amber-300 text-amber-800 hover:bg-amber-50"
                >
                  Set as Source
                </button>
                <button
                  type="button"
                  onClick={() => {
                    targetReqIdRef.current += 1;
                    setLoadingTarget(false);
                    setTargetPub(pub);
                    setTargetIdInput(pub.id);
                    setConfirmMerge(false);
                    setError("");
                  }}
                  className="px-2.5 py-1 rounded border border-indigo-300 text-indigo-800 hover:bg-indigo-50"
                >
                  Set as Target
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="rounded-lg border border-amber-200 bg-amber-50/40 p-3 space-y-2">
          <div className="text-xs font-semibold text-amber-900">
            Source Publication (Will be merged & deleted)
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={sourceIdInput}
              onChange={(e) => {
                sourceReqIdRef.current += 1;
                setLoadingSource(false);
                setSourceIdInput(e.target.value);
                setSourcePub(null);
                setConfirmMerge(false);
                setError("");
                setSuccess("");
              }}
              placeholder="Source Publication UUID"
              className="flex-1 px-2.5 py-1.5 rounded border border-slate-300 bg-white text-xs"
            />
            <button
              type="button"
              disabled={!sourceIdInput.trim() || loadingSource}
              onClick={() => loadById(sourceIdInput, "source")}
              className="px-2.5 py-1.5 rounded border border-slate-300 bg-white text-xs font-medium hover:bg-slate-50 disabled:opacity-50"
            >
              {loadingSource ? "Loading..." : "Load"}
            </button>
          </div>
          {sourceIdInput.trim() && !sourceMatchesInput && (
            <div className="text-[11px] text-amber-800">
              Click Load to fetch and verify this source publication.
            </div>
          )}
        </div>

        <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-3 space-y-2">
          <div className="text-xs font-semibold text-indigo-900">
            Target Publication (Canonical record to keep)
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={targetIdInput}
              onChange={(e) => {
                targetReqIdRef.current += 1;
                setLoadingTarget(false);
                setTargetIdInput(e.target.value);
                setTargetPub(null);
                setConfirmMerge(false);
                setError("");
                setSuccess("");
              }}
              placeholder="Target Publication UUID"
              className="flex-1 px-2.5 py-1.5 rounded border border-slate-300 bg-white text-xs"
            />
            <button
              type="button"
              disabled={!targetIdInput.trim() || loadingTarget}
              onClick={() => loadById(targetIdInput, "target")}
              className="px-2.5 py-1.5 rounded border border-slate-300 bg-white text-xs font-medium hover:bg-slate-50 disabled:opacity-50"
            >
              {loadingTarget ? "Loading..." : "Load"}
            </button>
          </div>
          {targetIdInput.trim() && !targetMatchesInput && (
            <div className="text-[11px] text-indigo-800">
              Click Load to fetch and verify this target publication.
            </div>
          )}
        </div>
      </div>

      {(sourcePub || targetPub) && (
        <div className="overflow-x-auto border border-slate-200 rounded-lg">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="px-3 py-2 w-32">Field</th>
                <th className="px-3 py-2">Source (Merged & Deleted)</th>
                <th className="px-3 py-2">Target (Canonical Kept)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {compareFields.map(({ label, key }) => {
                const sVal = sourcePub?.[key] ?? "";
                const tVal = targetPub?.[key] ?? "";
                const differs = sourcePub && targetPub && String(sVal) !== String(tVal);
                return (
                  <tr key={key} className={differs ? "bg-amber-50/60" : ""}>
                    <td className="px-3 py-2 font-medium text-slate-700">
                      {label}
                      {differs && (
                        <span className="ml-1 text-[10px] font-semibold text-amber-700">
                          (Differs)
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-slate-800 break-all">{sVal || "—"}</td>
                    <td className="px-3 py-2 text-slate-800 break-all">{tVal || "—"}</td>
                  </tr>
                );
              })}
              <tr>
                <td className="px-3 py-2 font-medium text-slate-700">Authors</td>
                <td className="px-3 py-2 text-slate-800">
                  {(sourcePub?.authors || [])
                    .map((a) => `${a.author_position}. ${a.author_name}`)
                    .join(", ") || "—"}
                </td>
                <td className="px-3 py-2 text-slate-800">
                  {(targetPub?.authors || [])
                    .map((a) => `${a.author_position}. ${a.author_name}`)
                    .join(", ") || "—"}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      )}

      {hasDoiConflict && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 font-medium">
          Conflicting normalized DOIs detected ({srcDoi} vs {tgtDoi}). Merging conflicting DOIs is
          not permitted.
        </div>
      )}

      {sameSelection && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 font-medium">
          Source and target publications must be different.
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
        <label className="flex items-center gap-2 text-xs text-slate-700">
          <input
            type="checkbox"
            checked={confirmMerge}
            disabled={!bothLoadedAndMatched || sameSelection || hasDoiConflict}
            onChange={(e) => setConfirmMerge(e.target.checked)}
          />
          <span>
            I confirm merging the <strong>Source</strong> record into the canonical{" "}
            <strong>Target</strong> record.
          </span>
        </label>
        <button
          type="button"
          disabled={!canSubmitMerge}
          onClick={handleMerge}
          className="px-4 py-2 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700 disabled:opacity-50"
        >
          {merging ? "Merging..." : "Confirm & Merge Publications"}
        </button>
      </div>
    </section>
  );
}
