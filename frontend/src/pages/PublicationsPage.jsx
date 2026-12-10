import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { departmentsApi, publicationsApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import PaginationControls from "../components/PaginationControls.jsx";

const VENUE_TYPES = ["JOURNAL", "CONFERENCE", "BOOK_CHAPTER", "PATENT", "OTHER"];

export default function PublicationsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [departments, setDepartments] = useState([]);
  const [pubData, setPubData] = useState({ count: 0, results: [], next: null, previous: null });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [formState, setFormState] = useState({
    q: searchParams.get("q") || "",
    year: searchParams.get("year") || "",
    year_from: searchParams.get("year_from") || "",
    year_to: searchParams.get("year_to") || "",
    venue_type: searchParams.get("venue_type") || "",
    department: searchParams.get("department") || "",
    faculty: searchParams.get("faculty") || "",
  });

  const page = Number(searchParams.get("page") || "1") || 1;

  useEffect(() => {
    let active = true;
    departmentsApi
      .listAllPublic()
      .then((list) => {
        if (active) setDepartments(list);
      })
      .catch(() => {
        if (active) setDepartments([]);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    const params = {
      q: searchParams.get("q") || "",
      year: searchParams.get("year") || "",
      year_from: searchParams.get("year_from") || "",
      year_to: searchParams.get("year_to") || "",
      venue_type: searchParams.get("venue_type") || "",
      department: searchParams.get("department") || "",
      faculty: searchParams.get("faculty") || "",
      page,
    };

    publicationsApi
      .listPublic(params)
      .then((res) => {
        if (active) setPubData(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Failed to load publications.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [searchParams, page]);

  const applyFilters = (e) => {
    e.preventDefault();
    const next = new URLSearchParams();
    for (const [k, v] of Object.entries(formState)) {
      if (v.trim()) next.set(k, v.trim());
    }
    next.set("page", "1");
    setSearchParams(next);
  };

  const clearFilters = () => {
    setFormState({
      q: "",
      year: "",
      year_from: "",
      year_to: "",
      venue_type: "",
      department: "",
      faculty: "",
    });
    setSearchParams({});
  };

  const handlePageChange = (newPage) => {
    const next = new URLSearchParams(searchParams);
    next.set("page", String(newPage));
    setSearchParams(next);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Publications Repository</h1>
          <p className="text-sm text-slate-600 mt-1">
            Search canonical research publication metadata across DDU departments.
          </p>
        </div>
        <div className="text-sm text-slate-500">
          {pubData.count} publication{pubData.count === 1 ? "" : "s"}
        </div>
      </div>

      <form
        onSubmit={applyFilters}
        className="bg-white rounded-xl border border-slate-200 p-4 space-y-3"
      >
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          <div className="md:col-span-2">
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Keyword (title, DOI, or author name)
            </label>
            <input
              type="text"
              value={formState.q}
              onChange={(e) => setFormState((s) => ({ ...s, q: e.target.value }))}
              placeholder="Search title, DOI, or author..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Department
            </label>
            <select
              value={formState.department}
              onChange={(e) =>
                setFormState((s) => ({ ...s, department: e.target.value }))
              }
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="">All Departments</option>
              {departments.map((d) => (
                <option key={d.id} value={d.code}>
                  {d.code} — {d.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Venue Type
            </label>
            <select
              value={formState.venue_type}
              onChange={(e) =>
                setFormState((s) => ({ ...s, venue_type: e.target.value }))
              }
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="">All Venue Types</option>
              {VENUE_TYPES.map((vt) => (
                <option key={vt} value={vt}>
                  {vt}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-5 gap-3 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Exact Year
            </label>
            <input
              type="number"
              min="1"
              value={formState.year}
              onChange={(e) => setFormState((s) => ({ ...s, year: e.target.value }))}
              placeholder="e.g. 2024"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Year From
            </label>
            <input
              type="number"
              min="1"
              value={formState.year_from}
              onChange={(e) =>
                setFormState((s) => ({ ...s, year_from: e.target.value }))
              }
              placeholder="e.g. 2020"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Year To
            </label>
            <input
              type="number"
              min="1"
              value={formState.year_to}
              onChange={(e) => setFormState((s) => ({ ...s, year_to: e.target.value }))}
              placeholder="e.g. 2025"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Faculty UUID (optional)
            </label>
            <input
              type="text"
              value={formState.faculty}
              onChange={(e) => setFormState((s) => ({ ...s, faculty: e.target.value }))}
              placeholder="Filter by faculty ID"
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
          <div className="flex gap-2">
            <button
              type="submit"
              className="flex-1 rounded-lg bg-indigo-600 text-white px-4 py-2 text-sm font-medium hover:bg-indigo-700"
            >
              Apply
            </button>
            <button
              type="button"
              onClick={clearFilters}
              className="rounded-lg border border-slate-300 bg-white text-slate-700 px-3 py-2 text-sm hover:bg-slate-50"
            >
              Clear
            </button>
          </div>
        </div>
      </form>

      <AlertBanner message={error} />

      {loading ? (
        <div className="py-12 text-center text-sm text-slate-500">
          Loading publications...
        </div>
      ) : pubData.results.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-10 text-center text-sm text-slate-500">
          No publications matched your search criteria.
        </div>
      ) : (
        <div className="space-y-3">
          {pubData.results.map((pub) => (
            <article
              key={pub.id}
              className="bg-white rounded-xl border border-slate-200 p-5 space-y-2 hover:border-indigo-300 transition-colors"
            >
              <div className="flex items-start justify-between gap-3">
                <Link
                  to={`/publications/${pub.id}`}
                  className="text-base font-semibold text-slate-900 hover:text-indigo-600"
                >
                  {pub.title}
                </Link>
                <span className="shrink-0 px-2.5 py-0.5 rounded text-xs font-semibold bg-slate-100 text-slate-700">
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
                {pub.publisher && <span>Publisher: {pub.publisher}</span>}
                {pub.doi && <span>DOI: {pub.doi}</span>}
                {pub.paper_url && (
                  <a
                    href={pub.paper_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-indigo-600 hover:underline font-medium"
                  >
                    Paper URL
                  </a>
                )}
                {pub.source_url && (
                  <a
                    href={pub.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-slate-600 hover:underline"
                  >
                    Source URL
                  </a>
                )}
              </div>
            </article>
          ))}
        </div>
      )}

      <PaginationControls
        count={pubData.count}
        page={page}
        hasNext={Boolean(pubData.next)}
        hasPrevious={Boolean(pubData.previous)}
        onPageChange={handlePageChange}
      />
    </div>
  );
}
