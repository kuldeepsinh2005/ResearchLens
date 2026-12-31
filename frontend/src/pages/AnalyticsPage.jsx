import { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { analyticsApi, formatApiError } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import PaginationControls from "../components/PaginationControls.jsx";
import { EMPTY_PAGE, normalizePage } from "../utils/constants.js";

const EMPTY_FILTERS = {
  year_from: "",
  year_to: "",
  department: "",
  faculty: "",
  venue_type: "",
};

const VENUE_COLORS = {
  JOURNAL: "#0F6A6E",
  CONFERENCE: "#2E5375",
  BOOK_CHAPTER: "#557D63",
  PATENT: "#B67B24",
  OTHER: "#7B5B6E",
  UNSPECIFIED: "#8E8A80",
};

const FALLBACK_COLORS = ["#0F6A6E", "#2E5375", "#557D63", "#B67B24", "#7B5B6E", "#8E8A80"];

const TOOLTIP_STYLE = {
  backgroundColor: "#FFFFFF",
  border: "1px solid #C7C0B1",
  borderRadius: "8px",
  boxShadow: "0 8px 20px -6px rgba(18, 32, 51, 0.14)",
  fontSize: "12px",
  color: "#182230",
};

const TOOLTIP_LABEL_STYLE = {
  color: "#122033",
  fontWeight: 600,
  marginBottom: "4px",
};

const TOOLTIP_ITEM_STYLE = {
  color: "#2F3A47",
  paddingTop: "1px",
  paddingBottom: "1px",
};

function getVenueColor(venueKey, index = 0) {
  return VENUE_COLORS[venueKey] || FALLBACK_COLORS[index % FALLBACK_COLORS.length];
}

function formatNumber(val) {
  return Number(val || 0).toLocaleString();
}

function formatPercent(val) {
  return `${Number(val || 0).toFixed(1)}%`;
}

function formatRatio(val) {
  return Number(val || 0).toFixed(2);
}

function buildDoiHref(doi) {
  if (!doi || typeof doi !== "string") return null;
  const cleaned = doi.trim().replace(/^https?:\/\/(dx\.)?doi\.org\//i, "").replace(/^doi:\s*/i, "").trim();
  if (!cleaned) return null;
  return `https://doi.org/${cleaned}`;
}

function sortRows(rows, sortState, valueGetter, tieBreaker) {
  const { key, direction } = sortState;
  const factor = direction === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const va = valueGetter(a, key);
    const vb = valueGetter(b, key);
    if (va === vb) return tieBreaker(a, b);
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "number" && typeof vb === "number") {
      return (va - vb) * factor;
    }
    return String(va).localeCompare(String(vb)) * factor;
  });
}

function SortableHeader({ label, sortKey, sortState, onSort, align = "left" }) {
  const isActive = sortState.key === sortKey;
  const arrow = isActive ? (sortState.direction === "asc" ? " ▲" : " ▼") : "";
  return (
    <th
      className={`px-3 py-2.5 text-xs font-semibold text-slate-600 uppercase tracking-wide whitespace-nowrap ${
        align === "right" ? "text-right" : "text-left"
      }`}
    >
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        className={`inline-flex items-center gap-0.5 hover:text-indigo-700 transition-colors ${
          isActive ? "text-indigo-700" : ""
        }`}
      >
        <span>{label}</span>
        <span className="text-[10px]">{arrow}</span>
      </button>
    </th>
  );
}

function ExportButton({ label = "Export CSV", loading, disabled, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled || loading}
      className="px-3 py-1.5 rounded-md text-xs font-medium border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed transition-colors shrink-0"
    >
      {loading ? "Exporting..." : label}
    </button>
  );
}

export default function AnalyticsPage() {
  const [draftFilters, setDraftFilters] = useState(EMPTY_FILTERS);
  const [appliedFilters, setAppliedFilters] = useState(EMPTY_FILTERS);
  const [filterError, setFilterError] = useState("");

  const [summary, setSummary] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(true);
  const [summaryError, setSummaryError] = useState("");

  const [drillSearchDraft, setDrillSearchDraft] = useState("");
  const [drillSearch, setDrillSearch] = useState("");
  const [drillPage, setDrillPage] = useState(1);
  const [drillData, setDrillData] = useState(EMPTY_PAGE);
  const [drillLoading, setDrillLoading] = useState(true);
  const [drillError, setDrillError] = useState("");

  const [exportingTable, setExportingTable] = useState("");
  const [exportError, setExportError] = useState("");

  const [yearSort, setYearSort] = useState({ key: "year", direction: "desc" });
  const [deptSort, setDeptSort] = useState({ key: "total", direction: "desc" });
  const [facSort, setFacSort] = useState({ key: "total", direction: "desc" });

  const toggleSort = (setter, key) => {
    setter((prev) =>
      prev.key === key
        ? { key, direction: prev.direction === "asc" ? "desc" : "asc" }
        : { key, direction: key === "label" || key === "department_code" || key === "full_name" ? "asc" : "desc" }
    );
  };

  // Summary fetch — runs only when shared filters change
  useEffect(() => {
    const controller = new AbortController();
    setSummaryLoading(true);
    setSummaryError("");
    analyticsApi
      .getSummary(appliedFilters, { signal: controller.signal })
      .then((data) => {
        setSummary(data);
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        setSummaryError(formatApiError(err, "Failed to load publication analytics."));
      })
      .finally(() => {
        if (!controller.signal.aborted) setSummaryLoading(false);
      });
    return () => controller.abort();
  }, [appliedFilters]);

  // Drill-down fetch — independent from summary aggregation
  useEffect(() => {
    const controller = new AbortController();
    setDrillLoading(true);
    setDrillError("");
    analyticsApi
      .listPublications(
        {
          ...appliedFilters,
          q: drillSearch,
          page: drillPage,
          page_size: 10,
        },
        { signal: controller.signal }
      )
      .then((res) => {
        setDrillData(normalizePage(res));
      })
      .catch((err) => {
        if (err.name === "AbortError") return;
        setDrillError(formatApiError(err, "Failed to load publication drill-down list."));
      })
      .finally(() => {
        if (!controller.signal.aborted) setDrillLoading(false);
      });
    return () => controller.abort();
  }, [appliedFilters, drillSearch, drillPage]);

  const handleApplyFilters = (e) => {
    e.preventDefault();
    setFilterError("");
    const yFrom = draftFilters.year_from.trim();
    const yTo = draftFilters.year_to.trim();
    if (yFrom && (!/^\d+$/.test(yFrom) || Number(yFrom) < 1)) {
      setFilterError("Year from must be a positive integer.");
      return;
    }
    if (yTo && (!/^\d+$/.test(yTo) || Number(yTo) < 1)) {
      setFilterError("Year to must be a positive integer.");
      return;
    }
    if (yFrom && yTo && Number(yFrom) > Number(yTo)) {
      setFilterError("Year from cannot be greater than Year to.");
      return;
    }
    setDrillPage(1);
    setAppliedFilters({ ...draftFilters, year_from: yFrom, year_to: yTo });
  };

  const handleResetFilters = () => {
    setFilterError("");
    setDraftFilters(EMPTY_FILTERS);
    setAppliedFilters(EMPTY_FILTERS);
    setDrillSearchDraft("");
    setDrillSearch("");
    setDrillPage(1);
  };

  const handleDrillSearchSubmit = (e) => {
    e.preventDefault();
    setDrillPage(1);
    setDrillSearch(drillSearchDraft.trim());
  };

  const handleExport = useCallback(
    async (table) => {
      setExportError("");
      setExportingTable(table);
      try {
        const params =
          table === "publications" && drillSearch
            ? { ...appliedFilters, q: drillSearch }
            : appliedFilters;
        const { blob, filename } = await analyticsApi.exportCsv(table, params);
        const url = window.URL.createObjectURL(blob);
        try {
          const anchor = document.createElement("a");
          anchor.href = url;
          anchor.download = filename;
          document.body.appendChild(anchor);
          anchor.click();
          document.body.removeChild(anchor);
        } finally {
          window.setTimeout(() => window.URL.revokeObjectURL(url), 1000);
        }
      } catch (err) {
        setExportError(formatApiError(err, `Failed to export ${table} CSV.`));
      } finally {
        setExportingTable("");
      }
    },
    [appliedFilters, drillSearch]
  );

  const venueTypes = summary?.venue_types || [];
  const filterOptions = summary?.filter_options || {
    departments: [],
    faculty: [],
    venue_types: [],
  };
  const kpis = summary?.kpis || {
    total_publications: 0,
    active_publishing_faculty: 0,
    papers_per_active_faculty: 0,
    doi_count: 0,
    doi_percentage: 0,
  };

  const yearChartData = useMemo(() => {
    return (summary?.charts?.year_series || []).map((row) => ({
      label: row.label,
      total: row.total,
      ...(row.venue_breakdown || {}),
    }));
  }, [summary]);

  const donutData = useMemo(() => {
    return (summary?.charts?.publication_types || []).filter((row) => row.count > 0);
  }, [summary]);

  const topFacultyData = useMemo(() => {
    return (summary?.charts?.top_faculty || []).map((row) => ({
      name: row.full_name,
      department_code: row.department_code,
      total: row.total,
    }));
  }, [summary]);

  const sortedYearRows = useMemo(() => {
    return sortRows(
      summary?.tables?.year || [],
      yearSort,
      (row, key) => {
        if (key === "year") return row.year;
        if (key === "total") return row.total;
        return row.venue_breakdown?.[key] ?? 0;
      },
      (a, b) => {
        if (a.year === null && b.year === null) return 0;
        if (a.year === null) return 1;
        if (b.year === null) return -1;
        return b.year - a.year;
      }
    );
  }, [summary, yearSort]);

  const sortedDeptRows = useMemo(() => {
    return sortRows(
      summary?.tables?.department || [],
      deptSort,
      (row, key) => {
        if (key === "department_code") return row.department_code;
        if (key === "total") return row.total;
        return row.venue_breakdown?.[key] ?? 0;
      },
      (a, b) => a.department_code.localeCompare(b.department_code) || a.department_id.localeCompare(b.department_id)
    );
  }, [summary, deptSort]);

  const sortedFacultyRows = useMemo(() => {
    return sortRows(
      summary?.tables?.faculty || [],
      facSort,
      (row, key) => {
        if (key === "full_name") return row.full_name.toLowerCase();
        if (key === "department_code") return row.department_code;
        if (key === "total") return row.total;
        return row.venue_breakdown?.[key] ?? 0;
      },
      (a, b) =>
        a.full_name.toLowerCase().localeCompare(b.full_name.toLowerCase()) ||
        a.department_code.localeCompare(b.department_code) ||
        a.faculty_id.localeCompare(b.faculty_id)
    );
  }, [summary, facSort]);

  const facultyChartHeight = Math.max(240, topFacultyData.length * 36 + 40);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Publication Analytics</h1>
          <p className="text-sm text-slate-600 mt-1">
            Cross-department insights across publicly visible, approved faculty publications.
          </p>
        </div>
        {summary?.missing_year_count > 0 && (
          <div className="text-xs font-medium px-3 py-1.5 rounded-full bg-amber-50 border border-amber-200 text-amber-800 self-start">
            {summary.missing_year_count} publication(s) have an unspecified/missing year
          </div>
        )}
      </div>

      <div className="bg-rl-info-soft border border-rl-info-border border-l-4 border-l-rl-info rounded-xl px-4 py-3 text-xs text-rl-info leading-relaxed">
        <strong>Counting rules:</strong> Only approved, non-removed associations for active, publicly
        visible faculty are included. Overall totals count distinct publications once. Each participating
        faculty member receives 1 publication credit, and cross-department co-authored papers count once
        in each participating department—so faculty and department counts may sum higher than the unique
        publication total.
      </div>

      <AlertBanner message={exportError} onDismiss={() => setExportError("")} />
      <AlertBanner message={filterError} onDismiss={() => setFilterError("")} />
      <AlertBanner message={summaryError} onDismiss={() => setSummaryError("")} />

      {/* Shared Filter Bar */}
      <form
        onSubmit={handleApplyFilters}
        className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm"
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3 items-end">
          <div>
            <label htmlFor="analytics-year-from" className="block text-xs font-medium text-slate-600 mb-1">
              Year From
            </label>
            <input
              id="analytics-year-from"
              type="number"
              min="1"
              placeholder="e.g. 2020"
              value={draftFilters.year_from}
              onChange={(e) => setDraftFilters((prev) => ({ ...prev, year_from: e.target.value }))}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>

          <div>
            <label htmlFor="analytics-year-to" className="block text-xs font-medium text-slate-600 mb-1">
              Year To
            </label>
            <input
              id="analytics-year-to"
              type="number"
              min="1"
              placeholder="e.g. 2026"
              value={draftFilters.year_to}
              onChange={(e) => setDraftFilters((prev) => ({ ...prev, year_to: e.target.value }))}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
          </div>

          <div>
            <label htmlFor="analytics-dept" className="block text-xs font-medium text-slate-600 mb-1">
              Department
            </label>
            <select
              id="analytics-dept"
              value={draftFilters.department}
              onChange={(e) => setDraftFilters((prev) => ({ ...prev, department: e.target.value }))}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="">All Departments</option>
              {filterOptions.departments.map((dept) => (
                <option key={dept.id} value={dept.id}>
                  {dept.code} — {dept.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="analytics-faculty" className="block text-xs font-medium text-slate-600 mb-1">
              Faculty
            </label>
            <select
              id="analytics-faculty"
              value={draftFilters.faculty}
              onChange={(e) => setDraftFilters((prev) => ({ ...prev, faculty: e.target.value }))}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="">All Faculty</option>
              {filterOptions.faculty.map((fac) => (
                <option key={fac.id} value={fac.id}>
                  {fac.full_name} ({fac.department_code})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="analytics-venue-type" className="block text-xs font-medium text-slate-600 mb-1">
              Publication Type
            </label>
            <select
              id="analytics-venue-type"
              value={draftFilters.venue_type}
              onChange={(e) => setDraftFilters((prev) => ({ ...prev, venue_type: e.target.value }))}
              className="w-full rounded-md border border-slate-300 px-3 py-1.5 text-sm bg-white focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="">All Types</option>
              {filterOptions.venue_types.map((vt) => (
                <option key={vt.value} value={vt.value}>
                  {vt.label}
                </option>
              ))}
              {summary?.include_unspecified_venue && (
                <option value="UNSPECIFIED">Unspecified</option>
              )}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="submit"
              className="flex-1 px-3 py-1.5 rounded-md text-sm font-medium bg-indigo-600 text-white hover:bg-indigo-700 transition-colors"
            >
              Apply
            </button>
            <button
              type="button"
              onClick={handleResetFilters}
              className="px-3 py-1.5 rounded-md text-sm font-medium border border-slate-300 bg-white text-slate-700 hover:bg-slate-50 transition-colors"
            >
              Reset
            </button>
          </div>
        </div>
      </form>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rl-card border-t-4 border-t-rl-navy p-5 min-w-0">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-rl-ink-muted">
            Total Unique Publications
          </div>
          <div className="font-display rl-tabular text-3xl font-bold text-rl-navy mt-2">
            {summaryLoading ? "…" : formatNumber(kpis.total_publications)}
          </div>
          <div className="text-xs text-rl-ink-muted mt-1">Distinct canonical records</div>
        </div>

        <div className="rl-card border-t-4 border-t-rl-teal p-5 min-w-0">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-rl-ink-muted">
            Active Publishing Faculty
          </div>
          <div className="font-display rl-tabular text-3xl font-bold text-rl-navy mt-2">
            {summaryLoading ? "…" : formatNumber(kpis.active_publishing_faculty)}
          </div>
          <div className="text-xs text-rl-ink-muted mt-1">With ≥ 1 qualifying publication</div>
        </div>

        <div className="rl-card border-t-4 border-t-rl-amber p-5 min-w-0">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-rl-ink-muted">
            Papers per Active Faculty
          </div>
          <div className="font-display rl-tabular text-3xl font-bold text-rl-teal mt-2">
            {summaryLoading ? "…" : formatRatio(kpis.papers_per_active_faculty)}
          </div>
          <div className="text-xs text-rl-ink-muted mt-1">Unique papers ÷ active faculty</div>
        </div>

        <div className="rl-card border-t-4 border-t-rl-sage p-5 min-w-0">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-rl-ink-muted">
            Publications with DOI
          </div>
          <div className="font-display rl-tabular text-3xl font-bold text-rl-sage-ink mt-2">
            {summaryLoading ? "…" : formatPercent(kpis.doi_percentage)}
          </div>
          <div className="text-xs text-rl-ink-muted mt-1 rl-tabular">
            {summaryLoading
              ? "Loading..."
              : `${formatNumber(kpis.doi_count)} of ${formatNumber(kpis.total_publications)} records`}
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rl-card p-5 min-w-0">
          <h2 className="text-lg font-semibold text-rl-navy mb-1">Year-wise Publications</h2>
          <p className="text-xs text-rl-ink-muted mb-4">
            Stacked by publication type; records without a valid year are grouped as Unspecified.
          </p>
          {summaryLoading ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-rl-ink-muted">
              Loading chart...
            </div>
          ) : yearChartData.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-rl-ink-muted">
              No publications match the current filters.
            </div>
          ) : (
            <div className="h-[300px] w-full min-w-0">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={yearChartData} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#DDD8CC" />
                  <XAxis dataKey="label" tick={{ fontSize: 12, fill: "#4A5058" }} stroke="#C7C0B1" />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: "#4A5058" }} stroke="#C7C0B1" />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    cursor={{ fill: "rgba(15, 106, 110, 0.06)" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#4A5058" }} />
                  {venueTypes.map((vt, idx) => (
                    <Bar
                      key={vt.value}
                      dataKey={vt.value}
                      name={vt.label}
                      stackId="publications"
                      fill={getVenueColor(vt.value, idx)}
                      radius={idx === venueTypes.length - 1 ? [3, 3, 0, 0] : [0, 0, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rl-card p-5 min-w-0">
          <h2 className="text-lg font-semibold text-rl-navy mb-1">Publication Types</h2>
          <p className="text-xs text-rl-ink-muted mb-4">
            Distribution of unique publications across venue types.
          </p>
          {summaryLoading ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-rl-ink-muted">
              Loading chart...
            </div>
          ) : donutData.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-rl-ink-muted">
              No publications match the current filters.
            </div>
          ) : (
            <div className="h-[300px] w-full min-w-0">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={donutData}
                    dataKey="count"
                    nameKey="label"
                    cx="50%"
                    cy="48%"
                    innerRadius={58}
                    outerRadius={92}
                    paddingAngle={2}
                    stroke="#FFFFFF"
                    strokeWidth={2}
                  >
                    {donutData.map((entry, idx) => (
                      <Cell key={entry.venue_type} fill={getVenueColor(entry.venue_type, idx)} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    labelStyle={TOOLTIP_LABEL_STYLE}
                    itemStyle={TOOLTIP_ITEM_STYLE}
                    formatter={(value, name) => [formatNumber(value), name]}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px", color: "#4A5058" }} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Top 10 Faculty Chart */}
      <div className="rl-card p-5 min-w-0">
        <h2 className="text-lg font-semibold text-rl-navy mb-1">
          Top 10 Faculty by Publication Count
        </h2>
        <p className="text-xs text-rl-ink-muted mb-4">
          Each qualifying co-authored publication awards one credit per participating faculty member.
        </p>
        {summaryLoading ? (
          <div className="h-[240px] flex items-center justify-center text-sm text-rl-ink-muted">
            Loading chart...
          </div>
        ) : topFacultyData.length === 0 ? (
          <div className="h-[200px] flex items-center justify-center text-sm text-rl-ink-muted">
            No faculty publications match the current filters.
          </div>
        ) : (
          <div style={{ height: facultyChartHeight }} className="w-full min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topFacultyData}
                layout="vertical"
                margin={{ top: 4, right: 24, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#DDD8CC" horizontal={false} />
                <XAxis type="number" allowDecimals={false} tick={{ fontSize: 12, fill: "#4A5058" }} stroke="#C7C0B1" />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={180}
                  tick={{ fontSize: 12, fill: "#182230" }}
                  stroke="#C7C0B1"
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  labelStyle={TOOLTIP_LABEL_STYLE}
                  itemStyle={TOOLTIP_ITEM_STYLE}
                  cursor={{ fill: "rgba(15, 106, 110, 0.06)" }}
                  formatter={(value) => [formatNumber(value), "Publications"]}
                  labelFormatter={(label, payload) => {
                    const dept = payload?.[0]?.payload?.department_code;
                    return dept ? `${label} (${dept})` : label;
                  }}
                />
                <Bar dataKey="total" name="Publications" fill="#0F6A6E" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Metadata Completeness */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900 mb-1">Metadata Completeness</h2>
        <p className="text-xs text-slate-500 mb-4">
          Coverage of key publication fields (filtered unique publications) and research interests
          (active, publicly visible faculty).
        </p>
        {summaryLoading ? (
          <div className="text-sm text-slate-500 py-4">Loading completeness metrics...</div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {(summary?.metadata_completeness || []).map((item) => (
              <div
                key={item.field}
                className="border border-slate-200 rounded-lg p-3.5 bg-slate-50/50 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-medium text-slate-900">{item.label}</span>
                  <span className="text-sm font-semibold text-indigo-700">
                    {formatPercent(item.percentage)}
                  </span>
                </div>
                <div className="w-full h-2 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-indigo-600 rounded-full transition-all"
                    style={{ width: `${Math.min(100, Math.max(0, item.percentage))}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-xs text-slate-600">
                  <span>{formatNumber(item.available)} available</span>
                  <span>{formatNumber(item.missing)} missing</span>
                </div>
                <p className="text-[11px] text-slate-500 leading-snug">{item.description}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Year-wise Summary Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Year-wise Summary</h2>
            <p className="text-xs text-slate-500">Distinct publications grouped by publication year.</p>
          </div>
          <ExportButton
            label="Export Year CSV"
            loading={exportingTable === "year"}
            disabled={summaryLoading}
            onClick={() => handleExport("year")}
          />
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-sm">
            <thead className="bg-slate-50">
              <tr>
                <SortableHeader label="Year" sortKey="year" sortState={yearSort} onSort={(k) => toggleSort(setYearSort, k)} />
                <SortableHeader label="Total" sortKey="total" sortState={yearSort} onSort={(k) => toggleSort(setYearSort, k)} align="right" />
                {venueTypes.map((vt) => (
                  <SortableHeader
                    key={vt.value}
                    label={vt.label}
                    sortKey={vt.value}
                    sortState={yearSort}
                    onSort={(k) => toggleSort(setYearSort, k)}
                    align="right"
                  />
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedYearRows.length === 0 ? (
                <tr>
                  <td colSpan={2 + venueTypes.length} className="px-4 py-6 text-center text-slate-500">
                    {summaryLoading ? "Loading..." : "No year-wise data for the current filters."}
                  </td>
                </tr>
              ) : (
                sortedYearRows.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-medium text-slate-900 whitespace-nowrap">
                      {row.label}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-slate-900">
                      {formatNumber(row.total)}
                    </td>
                    {venueTypes.map((vt) => (
                      <td key={vt.value} className="px-3 py-2 text-right text-slate-600">
                        {formatNumber(row.venue_breakdown?.[vt.value] ?? 0)}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Department-wise Summary Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Department-wise Summary</h2>
            <p className="text-xs text-slate-500">
              Unique publications per department (cross-department papers count once in each department).
            </p>
          </div>
          <ExportButton
            label="Export Department CSV"
            loading={exportingTable === "department"}
            disabled={summaryLoading}
            onClick={() => handleExport("department")}
          />
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-sm">
            <thead className="bg-slate-50">
              <tr>
                <SortableHeader label="Department" sortKey="department_code" sortState={deptSort} onSort={(k) => toggleSort(setDeptSort, k)} />
                <SortableHeader label="Unique Publications" sortKey="total" sortState={deptSort} onSort={(k) => toggleSort(setDeptSort, k)} align="right" />
                {venueTypes.map((vt) => (
                  <SortableHeader
                    key={vt.value}
                    label={vt.label}
                    sortKey={vt.value}
                    sortState={deptSort}
                    onSort={(k) => toggleSort(setDeptSort, k)}
                    align="right"
                  />
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedDeptRows.length === 0 ? (
                <tr>
                  <td colSpan={2 + venueTypes.length} className="px-4 py-6 text-center text-slate-500">
                    {summaryLoading ? "Loading..." : "No department data for the current filters."}
                  </td>
                </tr>
              ) : (
                sortedDeptRows.map((row) => (
                  <tr key={row.department_id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 text-slate-900 whitespace-nowrap">
                      <span className="font-semibold">{row.department_code}</span>{" "}
                      <span className="text-slate-500 text-xs">{row.department_name}</span>
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-slate-900">
                      {formatNumber(row.total)}
                    </td>
                    {venueTypes.map((vt) => (
                      <td key={vt.value} className="px-3 py-2 text-right text-slate-600">
                        {formatNumber(row.venue_breakdown?.[vt.value] ?? 0)}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Faculty-wise Summary Table */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Faculty-wise Summary</h2>
            <p className="text-xs text-slate-500">
              Publication credits per active, publicly visible faculty member.
            </p>
          </div>
          <ExportButton
            label="Export Faculty CSV"
            loading={exportingTable === "faculty"}
            disabled={summaryLoading}
            onClick={() => handleExport("faculty")}
          />
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-sm">
            <thead className="bg-slate-50">
              <tr>
                <SortableHeader label="Faculty" sortKey="full_name" sortState={facSort} onSort={(k) => toggleSort(setFacSort, k)} />
                <SortableHeader label="Dept" sortKey="department_code" sortState={facSort} onSort={(k) => toggleSort(setFacSort, k)} />
                <SortableHeader label="Publications" sortKey="total" sortState={facSort} onSort={(k) => toggleSort(setFacSort, k)} align="right" />
                {venueTypes.map((vt) => (
                  <SortableHeader
                    key={vt.value}
                    label={vt.label}
                    sortKey={vt.value}
                    sortState={facSort}
                    onSort={(k) => toggleSort(setFacSort, k)}
                    align="right"
                  />
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {sortedFacultyRows.length === 0 ? (
                <tr>
                  <td colSpan={3 + venueTypes.length} className="px-4 py-6 text-center text-slate-500">
                    {summaryLoading ? "Loading..." : "No faculty data for the current filters."}
                  </td>
                </tr>
              ) : (
                sortedFacultyRows.map((row) => (
                  <tr key={row.faculty_id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-medium text-slate-900 whitespace-nowrap">
                      <Link
                        to={`/faculty/${row.faculty_id}`}
                        className="text-indigo-700 hover:underline"
                      >
                        {row.full_name}
                      </Link>
                    </td>
                    <td className="px-3 py-2 text-slate-600 whitespace-nowrap">
                      {row.department_code}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-slate-900">
                      {formatNumber(row.total)}
                    </td>
                    {venueTypes.map((vt) => (
                      <td key={vt.value} className="px-3 py-2 text-right text-slate-600">
                        {formatNumber(row.venue_breakdown?.[vt.value] ?? 0)}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Publication Drill-down */}
      <div className="bg-white border border-slate-200 rounded-xl shadow-sm overflow-hidden">
        <div className="px-5 py-4 border-b border-rl-border flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-rl-navy">Publication Drill-down</h2>
            <p className="text-xs text-slate-500">
              Searchable, paginated list matching the shared filters ({formatNumber(drillData.count)} records).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <form onSubmit={handleDrillSearchSubmit} className="flex items-center gap-2">
              <input
                type="search"
                placeholder="Search title, DOI, venue, author..."
                value={drillSearchDraft}
                onChange={(e) => setDrillSearchDraft(e.target.value)}
                className="w-full sm:w-64 min-w-0 rounded-md border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
              />
              <button
                type="submit"
                className="px-3 py-1.5 rounded-md text-xs font-medium bg-indigo-600 text-white hover:bg-indigo-700"
              >
                Search
              </button>
              {drillSearch && (
                <button
                  type="button"
                  onClick={() => {
                    setDrillSearchDraft("");
                    setDrillSearch("");
                    setDrillPage(1);
                  }}
                  className="px-2.5 py-1.5 rounded-md text-xs font-medium border border-slate-300 text-slate-700 hover:bg-slate-50"
                >
                  Clear
                </button>
              )}
            </form>
            <ExportButton
              label="Export Publications CSV"
              loading={exportingTable === "publications"}
              disabled={drillLoading}
              onClick={() => handleExport("publications")}
            />
          </div>
        </div>

        <div className="p-4">
          <AlertBanner message={drillError} onDismiss={() => setDrillError("")} />
          <div className="overflow-x-auto mt-2">
            <table className="min-w-full divide-y divide-slate-200 text-sm">
              <thead className="bg-slate-50">
                <tr>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Title
                  </th>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide whitespace-nowrap">
                    Year
                  </th>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Venue
                  </th>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide whitespace-nowrap">
                    Type
                  </th>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide whitespace-nowrap">
                    DOI
                  </th>
                  <th className="px-3 py-2.5 text-left text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Authors
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {drillLoading ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                      Loading publications...
                    </td>
                  </tr>
                ) : drillData.results.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                      No matching publications found.
                    </td>
                  </tr>
                ) : (
                  drillData.results.map((pub) => {
                    const doiHref = buildDoiHref(pub.doi);
                    return (
                      <tr key={pub.id} className="hover:bg-slate-50 align-top">
                        <td className="px-3 py-2.5 font-medium text-slate-900 min-w-[220px]">
                          <Link
                            to={`/publications/${pub.id}`}
                            className="text-indigo-700 hover:underline"
                          >
                            {pub.title}
                          </Link>
                        </td>
                        <td className="px-3 py-2.5 text-slate-700 whitespace-nowrap">
                          {pub.publication_year && pub.publication_year > 0
                            ? pub.publication_year
                            : "Unspecified"}
                        </td>
                        <td className="px-3 py-2.5 text-slate-600 min-w-[160px]">
                          {pub.venue_name || "—"}
                        </td>
                        <td className="px-3 py-2.5 whitespace-nowrap">
                          <span className="inline-block px-2 py-0.5 rounded-full text-xs font-medium bg-slate-100 text-slate-700">
                            {pub.venue_type_label}
                          </span>
                        </td>
                        <td className="px-3 py-2.5 text-xs whitespace-nowrap">
                          {doiHref ? (
                            <a
                              href={doiHref}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-indigo-600 hover:underline"
                            >
                              {pub.doi}
                            </a>
                          ) : (
                            <span className="text-slate-400">—</span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-xs text-slate-600 min-w-[180px]">
                          {pub.authors?.length ? pub.authors.join(", ") : "—"}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          <PaginationControls
            count={drillData.count}
            page={drillPage}
            pageSize={10}
            hasNext={Boolean(drillData.next)}
            hasPrevious={Boolean(drillData.previous)}
            onPageChange={setDrillPage}
          />
        </div>
      </div>
    </div>
  );
}
