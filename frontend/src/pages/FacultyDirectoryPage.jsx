import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { departmentsApi, facultyApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import PaginationControls from "../components/PaginationControls.jsx";

export default function FacultyDirectoryPage() {
  const [departments, setDepartments] = useState([]);
  const [facultyData, setFacultyData] = useState({ count: 0, results: [], next: null, previous: null });
  const [searchInput, setSearchInput] = useState("");
  const [appliedQ, setAppliedQ] = useState("");
  const [department, setDepartment] = useState("");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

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
    facultyApi
      .listPublic({ q: appliedQ, department, page })
      .then((res) => {
        if (active) setFacultyData(res);
      })
      .catch((err) => {
        if (active) setError(err.message || "Failed to load faculty directory.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [appliedQ, department, page]);

  const handleSubmit = (e) => {
    e.preventDefault();
    setPage(1);
    setAppliedQ(searchInput.trim());
  };

  const handleClear = () => {
    setSearchInput("");
    setAppliedQ("");
    setDepartment("");
    setPage(1);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Faculty Directory</h1>
          <p className="text-sm text-slate-600 mt-1">
            Browse active Dharmsinh Desai University faculty profiles and research areas.
          </p>
        </div>
        <div className="text-sm text-slate-500">
          {facultyData.count} active faculty member{facultyData.count === 1 ? "" : "s"}
        </div>
      </div>

      <form
        onSubmit={handleSubmit}
        className="bg-white rounded-xl border border-slate-200 p-4 grid grid-cols-1 md:grid-cols-4 gap-3"
      >
        <div className="md:col-span-2">
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Search faculty (name, designation, research interests)
          </label>
          <input
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="e.g. Machine Learning, Professor, Sharma..."
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-600 mb-1">
            Department
          </label>
          <select
            value={department}
            onChange={(e) => {
              setDepartment(e.target.value);
              setPage(1);
            }}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
          >
            <option value="">All Departments</option>
            {departments.map((dept) => (
              <option key={dept.id} value={dept.code}>
                {dept.code} — {dept.name}
              </option>
            ))}
          </select>
        </div>
        <div className="flex items-end gap-2">
          <button
            type="submit"
            className="flex-1 rounded-lg bg-indigo-600 text-white px-4 py-2 text-sm font-medium hover:bg-indigo-700"
          >
            Search
          </button>
          <button
            type="button"
            onClick={handleClear}
            className="rounded-lg border border-slate-300 bg-white text-slate-700 px-3 py-2 text-sm hover:bg-slate-50"
          >
            Clear
          </button>
        </div>
      </form>

      <AlertBanner message={error} />

      {loading ? (
        <div className="py-12 text-center text-sm text-slate-500">
          Loading faculty directory...
        </div>
      ) : facultyData.results.length === 0 ? (
        <div className="bg-white rounded-xl border border-slate-200 p-10 text-center text-sm text-slate-500">
          No active faculty members matched your filters.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {facultyData.results.map((faculty) => (
            <Link
              key={faculty.id}
              to={`/faculty/${faculty.id}`}
              className="rl-card border-t-2 border-t-rl-navy/20 hover:border-t-rl-teal p-5 hover:border-rl-teal-border hover:shadow-rl-elevated transition-all flex flex-col justify-between gap-3 min-w-0"
            >
              <div className="space-y-1.5 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center px-2.5 py-0.5 rounded text-[11px] font-semibold tracking-wide bg-rl-teal-soft border border-rl-teal-border text-rl-teal-ink">
                    {faculty.department?.code}
                  </span>
                </div>
                <h2 className="text-base font-semibold text-rl-navy break-words">
                  {faculty.full_name}
                </h2>
                <p className="text-sm text-rl-ink-secondary">{faculty.designation}</p>
                {faculty.research_interests && (
                  <p className="text-xs text-rl-ink-muted line-clamp-2 pt-1 leading-relaxed">
                    {faculty.research_interests}
                  </p>
                )}
              </div>
              <div className="text-xs font-semibold text-rl-teal pt-2 border-t border-rl-border/60">
                View profile &amp; publications &rarr;
              </div>
            </Link>
          ))}
        </div>
      )}

      <PaginationControls
        count={facultyData.count}
        page={page}
        hasNext={Boolean(facultyData.next)}
        hasPrevious={Boolean(facultyData.previous)}
        onPageChange={setPage}
      />
    </div>
  );
}
