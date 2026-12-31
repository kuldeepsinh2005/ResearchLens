import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { facultyApi, publicationsApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import CorrectAuthorPositionPanel from "../components/faculty/CorrectAuthorPositionPanel.jsx";
import { useAuth } from "../context/AuthContext.jsx";

export default function PublicationDetailPage() {
  const { id } = useParams();
  const { user } = useAuth();
  const isFaculty = user?.role === "FACULTY";

  const [publication, setPublication] = useState(null);
  const [myAssociation, setMyAssociation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionBusy, setActionBusy] = useState(false);
  const [actionMsg, setActionMsg] = useState("");
  const [actionErr, setActionErr] = useState("");
  const [showCorrectPosition, setShowCorrectPosition] = useState(false);
  const [confirmUnclaim, setConfirmUnclaim] = useState(false);

  const loadDetailAndAssociation = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      if (isFaculty) {
        const [publicDetail, ownAssociation] = await Promise.all([
          publicationsApi.getPublicDetail(id).catch(() => null),
          facultyApi.getMyPublicationDetail(id).catch(() => null),
        ]);
        if (publicDetail) {
          setPublication(publicDetail);
          setMyAssociation(ownAssociation);
        } else if (ownAssociation?.publication) {
          setPublication(ownAssociation.publication);
          setMyAssociation(ownAssociation);
        } else {
          setPublication(null);
          setMyAssociation(null);
          setError("Publication not found.");
        }
      } else {
        const detail = await publicationsApi.getPublicDetail(id);
        setPublication(detail);
        setMyAssociation(null);
      }
    } catch (err) {
      setError(err.message || "Publication not found.");
    } finally {
      setLoading(false);
    }
  }, [id, isFaculty]);

  useEffect(() => {
    loadDetailAndAssociation();
  }, [loadDetailAndAssociation]);

  const handleAssociationAction = async (actionFn, label) => {
    setActionBusy(true);
    setActionMsg("");
    setActionErr("");
    try {
      await actionFn(id);
      setActionMsg(label);
      await loadDetailAndAssociation();
    } catch (err) {
      setActionErr(err.message || "Association action failed.");
    } finally {
      setActionBusy(false);
    }
  };

  if (loading) {
    return (
      <div className="py-12 text-center text-sm text-slate-500">
        Loading publication details...
      </div>
    );
  }

  if (error || !publication) {
    return (
      <div className="space-y-4">
        <AlertBanner message={error || "Publication not found."} />
        <Link to="/publications" className="text-sm font-medium text-indigo-600 hover:underline">
          &larr; Back to Publications Repository
        </Link>
      </div>
    );
  }

  const missingFields = [];
  if (!publication.doi) missingFields.push("DOI");
  if (!publication.venue_name) missingFields.push("Venue");
  if (!publication.abstract) missingFields.push("Abstract");
  if (!publication.paper_url) missingFields.push("Paper URL");

  const canApprove =
    myAssociation &&
    (myAssociation.approval_status === "PENDING" ||
      myAssociation.approval_status === "REJECTED") &&
    !myAssociation.is_removed;
  const canReject =
    myAssociation &&
    myAssociation.approval_status === "PENDING" &&
    !myAssociation.is_removed;
  const canRemove =
    myAssociation &&
    myAssociation.approval_status === "APPROVED" &&
    !myAssociation.is_removed;
  const canRestore = myAssociation && Boolean(myAssociation.is_removed);

  return (
    <div className="space-y-6">
      <Link
        to="/publications"
        className="inline-block text-sm font-medium text-indigo-600 hover:underline"
      >
        &larr; Back to Publications Repository
      </Link>

      <article className="rl-card border-t-4 border-t-rl-navy p-6 sm:p-8 space-y-5 min-w-0">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="px-2.5 py-0.5 rounded text-xs font-semibold bg-slate-100 text-slate-800">
              {publication.publication_year}
            </span>
            {publication.venue_type && (
              <span className="px-2.5 py-0.5 rounded text-xs font-semibold bg-indigo-50 text-indigo-700">
                {publication.venue_type}
              </span>
            )}
            {publication.metadata_source && (
              <span className="px-2.5 py-0.5 rounded text-xs font-semibold bg-slate-100 text-slate-700">
                {publication.metadata_source}
              </span>
            )}
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold text-rl-navy break-words leading-snug">{publication.title}</h1>
        </div>

        {missingFields.length > 0 && (
          <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
            <span className="font-semibold">Incomplete metadata:</span> Missing{" "}
            {missingFields.join(", ")}.
          </div>
        )}

        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
            Authors (Ordered)
          </h2>
          <ol className="flex flex-wrap gap-2">
            {(publication.authors || []).map((author) => (
              <li
                key={author.author_position}
                className="px-3 py-1 rounded-full bg-slate-100 text-sm text-slate-800"
              >
                {author.author_position}. {author.author_name}
              </li>
            ))}
          </ol>
        </div>

        {Array.isArray(publication.associated_faculty) && publication.associated_faculty.length > 0 && (
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
              Associated DDU Faculty
            </h2>
            <div className="flex flex-wrap gap-2">
              {publication.associated_faculty.map((fac) => (
                <Link
                  key={`${fac.faculty_profile_id}-${fac.author_position}`}
                  to={`/faculty/${fac.faculty_profile_id}`}
                  className="px-3 py-1 rounded-lg border border-indigo-200 bg-indigo-50 text-xs font-medium text-indigo-800 hover:bg-indigo-100"
                >
                  {fac.full_name} ({fac.department_code})
                </Link>
              ))}
            </div>
          </div>
        )}

        {isFaculty && myAssociation && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs">
                <span className="font-semibold uppercase tracking-wider text-slate-600">
                  Your Association:
                </span>
                <span className="px-2 py-0.5 rounded font-semibold bg-white border border-slate-200 text-slate-800">
                  {myAssociation.approval_status}
                </span>
                {myAssociation.is_removed && (
                  <span className="px-2 py-0.5 rounded font-semibold bg-rose-100 text-rose-800">
                    Hidden from your profile
                  </span>
                )}
              </div>
              <Link
                to="/faculty-workspace"
                className="text-xs font-medium text-indigo-600 hover:underline"
              >
                Manage / Edit in Faculty Workspace &rarr;
              </Link>
            </div>

            <AlertBanner message={actionErr} onDismiss={() => setActionErr("")} />
            {actionMsg && (
              <div className="text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 rounded px-3 py-1.5">
                {actionMsg}
              </div>
            )}

            <div className="flex flex-wrap gap-2">
              {canApprove && (
                <button
                  type="button"
                  disabled={actionBusy}
                  onClick={() =>
                    handleAssociationAction(publicationsApi.approveAssociation, "Association approved.")
                  }
                  className="px-3 py-1.5 rounded-lg bg-emerald-600 text-white text-xs font-medium hover:bg-emerald-700 disabled:opacity-50"
                >
                  Approve
                </button>
              )}
              {canReject && (
                <button
                  type="button"
                  disabled={actionBusy}
                  onClick={() =>
                    handleAssociationAction(publicationsApi.rejectAssociation, "Association rejected.")
                  }
                  className="px-3 py-1.5 rounded-lg bg-rose-600 text-white text-xs font-medium hover:bg-rose-700 disabled:opacity-50"
                >
                  Reject
                </button>
              )}
              {canRemove && (
                <button
                  type="button"
                  disabled={actionBusy}
                  title="This publication will no longer appear on your public profile. Your author position remains assigned to you."
                  onClick={() =>
                    handleAssociationAction(
                      publicationsApi.removeAssociation,
                      "This publication will no longer appear on your public profile. Your author position remains assigned to you."
                    )
                  }
                  className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-xs font-medium hover:bg-slate-100 disabled:opacity-50"
                >
                  Hide from Profile
                </button>
              )}
              {canRestore && (
                <button
                  type="button"
                  disabled={actionBusy}
                  onClick={() =>
                    handleAssociationAction(
                      publicationsApi.restoreAssociation,
                      "Publication restored to your profile."
                    )
                  }
                  className="px-3 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700 disabled:opacity-50"
                >
                  Restore to Profile
                </button>
              )}
              <button
                type="button"
                disabled={actionBusy}
                onClick={() => {
                  setShowCorrectPosition(false);
                  setConfirmUnclaim((v) => !v);
                }}
                className="px-3 py-1.5 rounded-lg border border-rose-300 bg-white text-rose-700 text-xs font-medium hover:bg-rose-50 disabled:opacity-50"
              >
                Unclaim — This is not my paper
              </button>
              <button
                type="button"
                disabled={actionBusy}
                onClick={() => {
                  setConfirmUnclaim(false);
                  setShowCorrectPosition((v) => !v);
                }}
                className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-slate-700 text-xs font-medium hover:bg-slate-100 disabled:opacity-50"
              >
                {showCorrectPosition ? "Close Position Editor" : "Correct Author Position"}
              </button>
            </div>

            {confirmUnclaim && (
              <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs space-y-2">
                <p className="text-rose-900">
                  This removes your association and releases this author position for the correct faculty member. You will not be automatically suggested for this position again.
                </p>
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    disabled={actionBusy}
                    onClick={() => setConfirmUnclaim(false)}
                    className="px-3 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={actionBusy}
                    onClick={async () => {
                      setConfirmUnclaim(false);
                      await handleAssociationAction(
                        publicationsApi.unclaimAssociation,
                        "Association unclaimed and author position released."
                      );
                    }}
                    className="px-3 py-1.5 rounded bg-rose-600 text-white font-medium hover:bg-rose-700 disabled:opacity-50"
                  >
                    Confirm Unclaim
                  </button>
                </div>
              </div>
            )}

            {showCorrectPosition && (
              <CorrectAuthorPositionPanel
                publicationId={id}
                association={myAssociation}
                onCancel={() => setShowCorrectPosition(false)}
                onSuccess={async () => {
                  setShowCorrectPosition(false);
                  setActionMsg("Author position updated.");
                  await loadDetailAndAssociation();
                }}
              />
            )}
          </div>
        )}

        {publication.abstract && (
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1">
              Abstract
            </h2>
            <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-line">
              {publication.abstract}
            </p>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3 border-t border-slate-100 text-sm">
          <div>
            <span className="text-slate-500">Venue:</span>{" "}
            <span className="font-medium text-slate-900">
              {publication.venue_name || "Not specified"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Publisher:</span>{" "}
            <span className="font-medium text-slate-900">
              {publication.publisher || "Not specified"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">DOI:</span>{" "}
            <span className="font-medium text-slate-900 break-all">
              {publication.doi || "Not specified"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Publication Date:</span>{" "}
            <span className="font-medium text-slate-900">
              {publication.publication_date || "Not specified"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Metadata Source:</span>{" "}
            <span className="font-medium text-slate-900">
              {publication.metadata_source || "Not specified"}
            </span>
          </div>
        </div>

        {Array.isArray(publication.keywords) && publication.keywords.length > 0 && (
          <div className="pt-2 border-t border-slate-100">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
              Keywords
            </h2>
            <div className="flex flex-wrap gap-1.5">
              {publication.keywords.map((kw, idx) => (
                <span
                  key={`${kw}-${idx}`}
                  className="px-2.5 py-0.5 rounded bg-slate-100 text-xs text-slate-700"
                >
                  {kw}
                </span>
              ))}
            </div>
          </div>
        )}

        {(publication.paper_url || publication.source_url) && (
          <div className="flex flex-wrap gap-3 pt-3 border-t border-slate-100 text-sm">
            {publication.paper_url && (
              <a
                href={publication.paper_url}
                target="_blank"
                rel="noreferrer"
                className="px-4 py-2 rounded-lg bg-indigo-600 text-white font-medium hover:bg-indigo-700"
              >
                Open Paper URL
              </a>
            )}
            {publication.source_url && (
              <a
                href={publication.source_url}
                target="_blank"
                rel="noreferrer"
                className="px-4 py-2 rounded-lg border border-slate-300 text-slate-700 font-medium hover:bg-slate-50"
              >
                Open Source URL
              </a>
            )}
          </div>
        )}
      </article>
    </div>
  );
}
