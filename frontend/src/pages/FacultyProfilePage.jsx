import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { facultyApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";

export default function FacultyProfilePage() {
  const { id } = useParams();
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    facultyApi
      .getPublicDetail(id)
      .then((res) => {
        if (active) setProfile(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Faculty profile not found.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id]);

  if (loading) {
    return <div className="py-12 text-center text-sm text-slate-500">Loading profile...</div>;
  }

  if (error || !profile) {
    return (
      <div className="space-y-4">
        <AlertBanner message={error || "Profile not available."} />
        <Link to="/" className="text-sm font-medium text-indigo-600 hover:underline">
          &larr; Back to Faculty Directory
        </Link>
      </div>
    );
  }

  const publications = profile.publications || [];

  return (
    <div className="space-y-6">
      <Link to="/" className="inline-block text-sm font-medium text-indigo-600 hover:underline">
        &larr; Back to Faculty Directory
      </Link>

      <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          <div className="space-y-1">
            <span className="inline-flex items-center px-2.5 py-0.5 rounded text-xs font-semibold bg-indigo-50 text-indigo-700">
              {profile.department?.code} — {profile.department?.name}
            </span>
            <h1 className="text-2xl font-bold text-slate-900 pt-1">{profile.full_name}</h1>
            <p className="text-base text-slate-600">{profile.designation}</p>
          </div>
          <Link
            to={`/publications?faculty=${profile.id}`}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-700 hover:bg-slate-50 shrink-0"
          >
            Filter in Repository
          </Link>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-sm">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Qualifications
            </div>
            <div className="mt-1 text-slate-800">
              {profile.qualifications || "Not specified"}
            </div>
          </div>
          <div>
            <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Research Interests
            </div>
            <div className="mt-1 text-slate-800">
              {profile.research_interests || "Not specified"}
            </div>
          </div>
        </div>

        {(profile.official_profile_url ||
          profile.scholar_profile_url ||
          profile.scholar_id ||
          profile.orcid ||
          profile.openalex_id) && (
          <div className="flex flex-wrap gap-3 pt-2 border-t border-slate-100 text-xs">
            {profile.official_profile_url && (
              <a
                href={profile.official_profile_url}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-1.5 rounded-md bg-slate-100 text-slate-700 hover:bg-slate-200 font-medium"
              >
                Official DDU Page
              </a>
            )}
            {profile.scholar_profile_url && (
              <a
                href={profile.scholar_profile_url}
                target="_blank"
                rel="noreferrer"
                className="px-3 py-1.5 rounded-md bg-slate-100 text-slate-700 hover:bg-slate-200 font-medium"
              >
                Google Scholar Profile
              </a>
            )}
            {profile.scholar_id && (
              <span className="px-3 py-1.5 rounded-md bg-slate-100 text-slate-600">
                Scholar ID: {profile.scholar_id}
              </span>
            )}
            {profile.orcid && (
              <span className="px-3 py-1.5 rounded-md bg-slate-100 text-slate-600">
                ORCID: {profile.orcid}
              </span>
            )}
            {profile.openalex_id && (
              <span className="px-3 py-1.5 rounded-md bg-slate-100 text-slate-600">
                OpenAlex ID: {profile.openalex_id}
              </span>
            )}
          </div>
        )}
      </section>

      <section className="space-y-3">
        <h2 className="text-lg font-semibold text-slate-900">
          Approved Publications ({publications.length})
        </h2>

        {publications.length === 0 ? (
          <div className="bg-white rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500">
            No approved public publications listed for this faculty member yet.
          </div>
        ) : (
          <div className="space-y-3">
            {publications.map((pub) => (
              <article
                key={pub.id}
                className="bg-white rounded-xl border border-slate-200 p-5 space-y-2"
              >
                <div className="flex items-start justify-between gap-3">
                  <Link
                    to={`/publications/${pub.id}`}
                    className="text-base font-semibold text-slate-900 hover:text-indigo-600"
                  >
                    {pub.title}
                  </Link>
                  <span className="shrink-0 px-2 py-0.5 rounded text-xs font-medium bg-slate-100 text-slate-700">
                    {pub.publication_year}
                  </span>
                </div>
                <div className="text-sm text-slate-600">
                  {(pub.authors || []).map((a) => a.author_name).join(", ")}
                </div>
                <div className="flex flex-wrap items-center gap-3 text-xs text-slate-500">
                  {pub.venue_name && <span>{pub.venue_name}</span>}
                  {pub.venue_type && (
                    <span className="px-2 py-0.5 rounded bg-indigo-50 text-indigo-700 font-medium">
                      {pub.venue_type}
                    </span>
                  )}
                  {pub.doi && <span>DOI: {pub.doi}</span>}
                  {pub.paper_url && (
                    <a
                      href={pub.paper_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-indigo-600 hover:underline font-medium"
                    >
                      External Paper Link
                    </a>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
