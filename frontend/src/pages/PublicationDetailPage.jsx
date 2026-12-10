import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { publicationsApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";

export default function PublicationDetailPage() {
  const { id } = useParams();
  const [publication, setPublication] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    publicationsApi
      .getPublicDetail(id)
      .then((res) => {
        if (active) setPublication(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Publication not found.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id]);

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

  return (
    <div className="space-y-6">
      <Link
        to="/publications"
        className="inline-block text-sm font-medium text-indigo-600 hover:underline"
      >
        &larr; Back to Publications Repository
      </Link>

      <article className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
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
          </div>
          <h1 className="text-2xl font-bold text-slate-900">{publication.title}</h1>
        </div>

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
            <span className="font-medium text-slate-900">
              {publication.doi || "Not specified"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Publication Date:</span>{" "}
            <span className="font-medium text-slate-900">
              {publication.publication_date || "Not specified"}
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
