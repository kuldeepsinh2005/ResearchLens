import { useCallback, useEffect, useState } from "react";
import { adminFacultyApi, departmentsApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import AdminDuplicateReviewPanel from "../components/admin/AdminDuplicateReviewPanel.jsx";
import AdminPublicationManagementPanel from "../components/admin/AdminPublicationManagementPanel.jsx";
import DuplicateMergePanel from "../components/admin/DuplicateMergePanel.jsx";
import PaginationControls from "../components/PaginationControls.jsx";
import { useAuth } from "../context/AuthContext.jsx";

export default function AdminWorkspacePage() {
  const { user } = useAuth();
  const isSuperAdmin = user?.role === "SUPER_ADMIN";

  const [deptData, setDeptData] = useState({ count: 0, results: [], next: null, previous: null });
  const [deptPage, setDeptPage] = useState(1);
  const [allDepartments, setAllDepartments] = useState([]);
  const [loadingAllDepts, setLoadingAllDepts] = useState(false);
  const [facultyData, setFacultyData] = useState({ count: 0, results: [], next: null, previous: null });
  const [facultyPage, setFacultyPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Department form (SUPER_ADMIN only)
  const [newDept, setNewDept] = useState({ code: "", name: "" });
  const [editingDeptId, setEditingDeptId] = useState(null);
  const [editDeptForm, setEditDeptForm] = useState({ code: "", name: "" });

  // Faculty onboarding form
  const [onboardForm, setOnboardForm] = useState({
    email: "",
    password: "",
    department_id: "",
    full_name: "",
    designation: "",
    institutional_email: "",
    scholar_id: "",
    orcid: "",
    openalex_id: "",
  });

  // Faculty edit form
  const [editingFacultyId, setEditingFacultyId] = useState(null);
  const [editFacultyForm, setEditFacultyForm] = useState({});
  const [verifyingFacProvider, setVerifyingFacProvider] = useState("");
  const [verifyFacResult, setVerifyFacResult] = useState(null);
  const [verifyFacErr, setVerifyFacErr] = useState("");
  const [discoveringIds, setDiscoveringIds] = useState(false);
  const [discoverIdsResult, setDiscoverIdsResult] = useState(null);
  const [discoverIdsErr, setDiscoverIdsErr] = useState("");
  const [dismissedCandidateKeys, setDismissedCandidateKeys] = useState([]);
  const [discoveringFacultyId, setDiscoveringFacultyId] = useState(null);
  const [facultyDiscoveryState, setFacultyDiscoveryState] = useState({});

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [deptRes, facRes] = await Promise.all([
        departmentsApi.listAdmin({ page: deptPage }),
        adminFacultyApi.list({ page: facultyPage }),
      ]);
      setDeptData(deptRes || { count: 0, results: [] });
      setFacultyData(facRes || { count: 0, results: [] });
    } catch (err) {
      setError(err.message || "Failed to load admin workspace data.");
    } finally {
      setLoading(false);
    }
  }, [deptPage, facultyPage]);

  const loadAllDepartments = useCallback(async () => {
    if (!isSuperAdmin) return;
    setLoadingAllDepts(true);
    try {
      const collected = [];
      let page = 1;
      while (true) {
        const res = await departmentsApi.listAdmin({ page });
        const items = res?.results || [];
        collected.push(...items);
        if (!res?.next) break;
        page += 1;
      }
      setAllDepartments(collected);
    } catch (err) {
      setError(err.message || "Failed to load departments for selection.");
    } finally {
      setLoadingAllDepts(false);
    }
  }, [isSuperAdmin]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  useEffect(() => {
    loadAllDepartments();
  }, [loadAllDepartments]);

  const handleCreateDept = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    try {
      await departmentsApi.create({
        code: newDept.code.trim().toUpperCase(),
        name: newDept.name.trim(),
      });
      setNewDept({ code: "", name: "" });
      setSuccess("Department created.");
      await Promise.all([loadData(), loadAllDepartments()]);
    } catch (err) {
      setError(err.message || "Failed to create department.");
    }
  };

  const handleSaveDept = async (e, deptId) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    try {
      await departmentsApi.update(deptId, {
        code: editDeptForm.code.trim().toUpperCase(),
        name: editDeptForm.name.trim(),
      });
      setEditingDeptId(null);
      setSuccess("Department updated.");
      await Promise.all([loadData(), loadAllDepartments()]);
    } catch (err) {
      setError(err.message || "Failed to update department.");
    }
  };

  const handleToggleDept = async (dept) => {
    setError("");
    setSuccess("");
    try {
      if (dept.is_active) {
        await departmentsApi.deactivate(dept.id);
        setSuccess(`Department ${dept.code} deactivated.`);
      } else {
        await departmentsApi.activate(dept.id);
        setSuccess(`Department ${dept.code} activated.`);
      }
      await Promise.all([loadData(), loadAllDepartments()]);
    } catch (err) {
      setError(err.message || "Failed to update department status.");
    }
  };

  const handleOnboardFaculty = async (e) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    try {
      const payload = {
        email: onboardForm.email.trim(),
        password: onboardForm.password,
        full_name: onboardForm.full_name.trim(),
        designation: onboardForm.designation.trim(),
        institutional_email: onboardForm.institutional_email.trim() || null,
        scholar_id: onboardForm.scholar_id.trim() || null,
        orcid: onboardForm.orcid.trim() || null,
        openalex_id: onboardForm.openalex_id.trim() || null,
      };
      if (isSuperAdmin) {
        payload.department_id = onboardForm.department_id;
      }
      const onboarded = await adminFacultyApi.onboard(payload);
      setOnboardForm({
        email: "",
        password: "",
        department_id: "",
        full_name: "",
        designation: "",
        institutional_email: "",
        scholar_id: "",
        orcid: "",
        openalex_id: "",
      });
      const disc = onboarded?.discovery_initiation;
      let discNote = "";
      if (disc) {
        if (disc.status === "SUCCESS" || disc.status === "EMPTY") {
          const total = disc.summary?.total ?? 0;
          discNote = ` Discovery check completed (${total} candidate${total === 1 ? "" : "s"} found for review).`;
        } else if (disc.status === "IDENTIFIER_REQUIRED" || disc.status === "UNVERIFIED_IDENTIFIERS") {
          discNote = ` Discovery requires verified identifiers (${disc.message || disc.status}).`;
        } else if (disc.status === "FAILED" || disc.status === "PARTIAL") {
          discNote = ` Discovery initiation reported a warning (${disc.status}); account remains active and discovery can be retried.`;
        } else if (disc.status === "PENDING_COMMIT") {
          discNote = " Discovery initiation was scheduled post-commit.";
        }
      }
      setSuccess(`Faculty account and profile onboarded.${discNote}`);
      await loadData();
    } catch (err) {
      setError(err.message || "Failed to onboard faculty.");
    }
  };

  const openFacultyEditor = (fac) => {
    setEditingFacultyId(fac.id);
    setVerifyFacResult(null);
    setVerifyFacErr("");
    setDiscoverIdsResult(null);
    setDiscoverIdsErr("");
    setDismissedCandidateKeys([]);
    setEditFacultyForm({
      full_name: fac.full_name || "",
      designation: fac.designation || "",
      department: fac.department_id || "",
      institutional_email: fac.institutional_email || "",
      official_profile_url: fac.official_profile_url || "",
      scholar_profile_url: fac.scholar_profile_url || "",
      scholar_id: fac.scholar_id || "",
      orcid: fac.orcid || "",
      openalex_id: fac.openalex_id || "",
    });
  };

  const handleDiscoverFacultyIdentifiers = async (facId) => {
    if (discoveringIds) return;
    setDiscoveringIds(true);
    setDiscoverIdsErr("");
    setDiscoverIdsResult(null);
    setDismissedCandidateKeys([]);
    try {
      const res = await adminFacultyApi.discoverIdentifiers(facId, {});
      setDiscoverIdsResult(res);
    } catch (err) {
      setDiscoverIdsErr(err.message || "Researcher identity discovery request failed.");
    } finally {
      setDiscoveringIds(false);
    }
  };

  const handleUseDiscoveredCandidate = (cand) => {
    setVerifyFacResult(null);
    setVerifyFacErr("");
    if (cand.provider === "OPENALEX") {
      setEditFacultyForm((f) => ({ ...f, openalex_id: cand.identifier }));
    } else if (cand.provider === "ORCID") {
      setEditFacultyForm((f) => ({ ...f, orcid: cand.identifier }));
    }
  };

  const handleDismissDiscoveredCandidate = (provider, identifier) => {
    const key = `${provider}:${identifier}`;
    setDismissedCandidateKeys((prev) => (prev.includes(key) ? prev : [...prev, key]));
  };

  const handleVerifyFacultyIdentifier = async (facId, provider, identifier) => {
    setVerifyFacErr("");
    setVerifyFacResult(null);
    if (!identifier || !identifier.trim()) {
      setVerifyFacErr(`Enter an ${provider} identifier before verifying.`);
      return;
    }
    setVerifyingFacProvider(provider);
    try {
      const res = await adminFacultyApi.verifyIdentifier(facId, {
        provider,
        identifier: identifier.trim(),
      });
      setVerifyFacResult(res);
    } catch (err) {
      setVerifyFacErr(err.message || "Identifier verification failed.");
    } finally {
      setVerifyingFacProvider("");
    }
  };

  const handleSaveFaculty = async (e, facId) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    try {
      const payload = {
        full_name: editFacultyForm.full_name.trim(),
        designation: editFacultyForm.designation.trim(),
        institutional_email: editFacultyForm.institutional_email.trim() || null,
        official_profile_url: editFacultyForm.official_profile_url.trim() || null,
        scholar_profile_url: editFacultyForm.scholar_profile_url.trim() || null,
        scholar_id: editFacultyForm.scholar_id.trim() || null,
        orcid: editFacultyForm.orcid.trim() || null,
        openalex_id: editFacultyForm.openalex_id.trim() || null,
      };
      if (isSuperAdmin && editFacultyForm.department) {
        payload.department = editFacultyForm.department;
      }
      await adminFacultyApi.update(facId, payload);
      setEditingFacultyId(null);
      setSuccess("Faculty administrative fields updated.");
      await loadData();
    } catch (err) {
      setError(err.message || "Failed to update faculty.");
    }
  };

  const handleToggleFaculty = async (fac) => {
    setError("");
    setSuccess("");
    try {
      if (fac.is_active) {
        await adminFacultyApi.deactivate(fac.id);
        setSuccess(`Deactivated ${fac.full_name}.`);
      } else {
        await adminFacultyApi.reactivate(fac.id);
        setSuccess(`Reactivated ${fac.full_name}.`);
      }
      await loadData();
    } catch (err) {
      setError(err.message || "Failed to toggle faculty status.");
    }
  };

  const handleAdminDiscoverWorks = async (facId) => {
    if (discoveringFacultyId === facId) return;
    setDiscoveringFacultyId(facId);
    try {
      const res = await adminFacultyApi.discoverWorks(facId);
      setFacultyDiscoveryState((prev) => ({
        ...prev,
        [facId]: { data: res, error: "" },
      }));
    } catch (err) {
      setFacultyDiscoveryState((prev) => ({
        ...prev,
        [facId]: { data: null, error: err.message || "Discovery request failed." },
      }));
    } finally {
      setDiscoveringFacultyId(null);
    }
  };

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">
          {isSuperAdmin ? "Super Admin Workspace" : "Department Admin Workspace"}
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          {isSuperAdmin
            ? "Manage departments and institution-wide faculty accounts."
            : "Manage faculty accounts and profiles within your assigned department."}
        </p>
      </div>

      <AlertBanner message={error} onDismiss={() => setError("")} />
      <AlertBanner type="success" message={success} onDismiss={() => setSuccess("")} />

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">
          {isSuperAdmin ? "Departments" : "Your Department"}
        </h2>

        {isSuperAdmin && (
          <form onSubmit={handleCreateDept} className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end text-sm">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Code *</label>
              <input
                type="text"
                required
                maxLength={16}
                value={newDept.code}
                onChange={(e) => setNewDept((d) => ({ ...d, code: e.target.value }))}
                placeholder="e.g. EC"
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
              />
            </div>
            <div className="sm:col-span-2">
              <label className="block text-xs font-medium text-slate-600 mb-1">Name *</label>
              <input
                type="text"
                required
                maxLength={150}
                value={newDept.name}
                onChange={(e) => setNewDept((d) => ({ ...d, name: e.target.value }))}
                placeholder="Department Name"
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
              />
            </div>
            <button
              type="submit"
              className="rounded-lg bg-indigo-600 text-white px-4 py-2 font-medium hover:bg-indigo-700"
            >
              Create Department
            </button>
          </form>
        )}

        <div className="divide-y divide-slate-200 border border-slate-200 rounded-lg">
          {(deptData.results || []).map((dept) => (
            <div key={dept.id} className="p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-sm">
              {editingDeptId === dept.id ? (
                <form
                  onSubmit={(e) => handleSaveDept(e, dept.id)}
                  className="flex flex-wrap items-center gap-2 flex-1"
                >
                  <input
                    type="text"
                    required
                    maxLength={16}
                    value={editDeptForm.code}
                    onChange={(e) => setEditDeptForm((f) => ({ ...f, code: e.target.value }))}
                    className="rounded border border-slate-300 px-2 py-1 w-24"
                  />
                  <input
                    type="text"
                    required
                    maxLength={150}
                    value={editDeptForm.name}
                    onChange={(e) => setEditDeptForm((f) => ({ ...f, name: e.target.value }))}
                    className="rounded border border-slate-300 px-2 py-1 flex-1 min-w-[200px]"
                  />
                  <button
                    type="submit"
                    className="px-3 py-1 rounded bg-indigo-600 text-white text-xs font-medium"
                  >
                    Save
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingDeptId(null)}
                    className="px-3 py-1 rounded border border-slate-300 text-xs"
                  >
                    Cancel
                  </button>
                </form>
              ) : (
                <>
                  <div>
                    <span className="font-semibold text-slate-900">{dept.code}</span> —{" "}
                    <span>{dept.name}</span>{" "}
                    <span
                      className={`ml-2 px-2 py-0.5 rounded text-xs font-medium ${
                        dept.is_active
                          ? "bg-emerald-50 text-emerald-700"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {dept.is_active ? "Active" : "Inactive"}
                    </span>
                  </div>
                  {isSuperAdmin && (
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setEditingDeptId(dept.id);
                          setEditDeptForm({ code: dept.code, name: dept.name });
                        }}
                        className="px-2.5 py-1 rounded border border-slate-300 text-xs hover:bg-slate-50"
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        onClick={() => handleToggleDept(dept)}
                        className="px-2.5 py-1 rounded border border-slate-300 text-xs hover:bg-slate-50"
                      >
                        {dept.is_active ? "Deactivate" : "Activate"}
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>
          ))}
        </div>

        <PaginationControls
          count={deptData.count}
          page={deptPage}
          hasNext={Boolean(deptData.next)}
          hasPrevious={Boolean(deptData.previous)}
          onPageChange={setDeptPage}
        />
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Onboard Faculty</h2>
        <form onSubmit={handleOnboardFaculty} className="grid grid-cols-1 md:grid-cols-3 gap-3 text-sm">
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Login Email *</label>
            <input
              type="email"
              required
              value={onboardForm.email}
              onChange={(e) => setOnboardForm((f) => ({ ...f, email: e.target.value }))}
              placeholder="faculty@ddu.ac.in"
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Initial Password * (min 8 characters)
            </label>
            <input
              type="password"
              required
              minLength={8}
              value={onboardForm.password}
              onChange={(e) => setOnboardForm((f) => ({ ...f, password: e.target.value }))}
              placeholder="Minimum 8 characters"
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          {isSuperAdmin && (
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1">Department *</label>
              <select
                required
                disabled={loadingAllDepts && allDepartments.length === 0}
                value={onboardForm.department_id}
                onChange={(e) =>
                  setOnboardForm((f) => ({ ...f, department_id: e.target.value }))
                }
                className="w-full rounded-lg border border-slate-300 px-3 py-1.5 bg-white disabled:opacity-50"
              >
                <option value="">
                  {loadingAllDepts && allDepartments.length === 0
                    ? "Loading departments..."
                    : "Select department"}
                </option>
                {allDepartments
                  .filter((d) => d.is_active)
                  .map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.code} — {d.name}
                    </option>
                  ))}
              </select>
            </div>
          )}
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Full Name *</label>
            <input
              type="text"
              required
              value={onboardForm.full_name}
              onChange={(e) => setOnboardForm((f) => ({ ...f, full_name: e.target.value }))}
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Designation *</label>
            <input
              type="text"
              required
              value={onboardForm.designation}
              onChange={(e) => setOnboardForm((f) => ({ ...f, designation: e.target.value }))}
              placeholder="Assistant Professor"
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">
              Institutional Email
            </label>
            <input
              type="email"
              value={onboardForm.institutional_email}
              onChange={(e) =>
                setOnboardForm((f) => ({ ...f, institutional_email: e.target.value }))
              }
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">Scholar ID</label>
            <input
              type="text"
              value={onboardForm.scholar_id}
              onChange={(e) => setOnboardForm((f) => ({ ...f, scholar_id: e.target.value }))}
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">ORCID</label>
            <input
              type="text"
              value={onboardForm.orcid}
              onChange={(e) => setOnboardForm((f) => ({ ...f, orcid: e.target.value }))}
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-600 mb-1">OpenAlex ID</label>
            <input
              type="text"
              value={onboardForm.openalex_id}
              onChange={(e) => setOnboardForm((f) => ({ ...f, openalex_id: e.target.value }))}
              placeholder="A5023888391"
              className="w-full rounded-lg border border-slate-300 px-3 py-1.5"
            />
          </div>
          <div className="flex items-end">
            <button
              type="submit"
              className="w-full rounded-lg bg-indigo-600 text-white px-4 py-2 font-medium hover:bg-indigo-700"
            >
              Onboard Faculty
            </button>
          </div>
        </form>
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">
            Faculty Accounts ({facultyData.count})
          </h2>
        </div>

        {loading ? (
          <div className="py-8 text-center text-sm text-slate-500">Loading faculty...</div>
        ) : (
          <div className="space-y-3">
            {(facultyData.results || []).map((fac) => (
              <div
                key={fac.id}
                className="rounded-lg border border-slate-200 p-4 space-y-3 text-sm"
              >
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div>
                    <div className="font-semibold text-slate-900">
                      {fac.full_name}{" "}
                      <span
                        className={`ml-2 px-2 py-0.5 rounded text-xs font-medium ${
                          fac.is_active
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-rose-50 text-rose-700"
                        }`}
                      >
                        {fac.is_active ? "Active" : "Inactive"}
                      </span>
                    </div>
                    <div className="text-xs text-slate-500">
                      {fac.designation} • {fac.department_code} • {fac.email}
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      disabled={discoveringFacultyId === fac.id}
                      onClick={() => handleAdminDiscoverWorks(fac.id)}
                      className="px-3 py-1 rounded border border-indigo-200 text-indigo-700 text-xs hover:bg-indigo-50 disabled:opacity-50"
                    >
                      {discoveringFacultyId === fac.id
                        ? "Discovering..."
                        : facultyDiscoveryState[fac.id]?.data || facultyDiscoveryState[fac.id]?.error
                        ? "Retry Discovery"
                        : "Discover Works"}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        editingFacultyId === fac.id
                          ? setEditingFacultyId(null)
                          : openFacultyEditor(fac)
                      }
                      className="px-3 py-1 rounded border border-slate-300 text-xs hover:bg-slate-50"
                    >
                      {editingFacultyId === fac.id ? "Cancel" : "Edit Admin Fields"}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleToggleFaculty(fac)}
                      className="px-3 py-1 rounded border border-slate-300 text-xs hover:bg-slate-50"
                    >
                      {fac.is_active ? "Deactivate" : "Reactivate"}
                    </button>
                  </div>
                </div>

                {facultyDiscoveryState[fac.id] && (
                  <div className="rounded border border-slate-200 bg-slate-50 p-2.5 text-xs space-y-1">
                    {facultyDiscoveryState[fac.id].error ? (
                      <p className="text-rose-700">{facultyDiscoveryState[fac.id].error}</p>
                    ) : (
                      <>
                        <div className="font-medium text-slate-800">
                          Discovery Status: {facultyDiscoveryState[fac.id].data?.status}
                          {facultyDiscoveryState[fac.id].data?.summary
                            ? ` — ${facultyDiscoveryState[fac.id].data.summary.total ?? 0} candidate(s)`
                            : ""}
                        </div>
                        {facultyDiscoveryState[fac.id].data?.message && (
                          <p className="text-slate-600">{facultyDiscoveryState[fac.id].data.message}</p>
                        )}
                        {(facultyDiscoveryState[fac.id].data?.warnings || []).map((w, idx) => (
                          <p key={idx} className="text-amber-700">
                            {w.provider}: {w.message}
                          </p>
                        ))}
                      </>
                    )}
                  </div>
                )}

                {editingFacultyId === fac.id && (
                  <form
                    onSubmit={(e) => handleSaveFaculty(e, fac.id)}
                    className="border-t border-slate-100 pt-3 grid grid-cols-1 md:grid-cols-3 gap-3"
                  >
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Full Name *
                      </label>
                      <input
                        type="text"
                        required
                        maxLength={200}
                        value={editFacultyForm.full_name}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({ ...f, full_name: e.target.value }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Designation
                      </label>
                      <input
                        type="text"
                        required
                        value={editFacultyForm.designation}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({ ...f, designation: e.target.value }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    {isSuperAdmin && (
                      <div>
                        <label className="block text-xs font-medium text-slate-600 mb-1">
                          Department
                        </label>
                        <select
                          disabled={loadingAllDepts && allDepartments.length === 0}
                          value={editFacultyForm.department}
                          onChange={(e) =>
                            setEditFacultyForm((f) => ({
                              ...f,
                              department: e.target.value,
                            }))
                          }
                          className="w-full rounded border border-slate-300 px-2.5 py-1.5 bg-white disabled:opacity-50"
                        >
                          {allDepartments
                            .filter((d) => d.is_active || d.id === editFacultyForm.department)
                            .map((d) => (
                              <option key={d.id} value={d.id}>
                                {d.code} — {d.name}
                              </option>
                            ))}
                        </select>
                      </div>
                    )}
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Institutional Email
                      </label>
                      <input
                        type="email"
                        value={editFacultyForm.institutional_email}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({
                            ...f,
                            institutional_email: e.target.value,
                          }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Official Profile URL
                      </label>
                      <input
                        type="url"
                        value={editFacultyForm.official_profile_url}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({
                            ...f,
                            official_profile_url: e.target.value,
                          }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Scholar Profile URL
                      </label>
                      <input
                        type="url"
                        value={editFacultyForm.scholar_profile_url}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({
                            ...f,
                            scholar_profile_url: e.target.value,
                          }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Scholar ID
                      </label>
                      <input
                        type="text"
                        value={editFacultyForm.scholar_id}
                        onChange={(e) =>
                          setEditFacultyForm((f) => ({ ...f, scholar_id: e.target.value }))
                        }
                        className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        ORCID
                      </label>
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          value={editFacultyForm.orcid}
                          onChange={(e) => {
                            setEditFacultyForm((f) => ({ ...f, orcid: e.target.value }));
                            setVerifyFacResult(null);
                            setVerifyFacErr("");
                          }}
                          className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                        />
                        <button
                          type="button"
                          disabled={Boolean(verifyingFacProvider)}
                          onClick={() =>
                            handleVerifyFacultyIdentifier(fac.id, "ORCID", editFacultyForm.orcid)
                          }
                          className="shrink-0 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {verifyingFacProvider === "ORCID" ? "..." : "Verify"}
                        </button>
                      </div>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        OpenAlex ID
                      </label>
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          value={editFacultyForm.openalex_id}
                          onChange={(e) => {
                            setEditFacultyForm((f) => ({ ...f, openalex_id: e.target.value }));
                            setVerifyFacResult(null);
                            setVerifyFacErr("");
                          }}
                          className="w-full rounded border border-slate-300 px-2.5 py-1.5"
                        />
                        <button
                          type="button"
                          disabled={Boolean(verifyingFacProvider)}
                          onClick={() =>
                            handleVerifyFacultyIdentifier(
                              fac.id,
                              "OPENALEX",
                              editFacultyForm.openalex_id
                            )
                          }
                          className="shrink-0 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {verifyingFacProvider === "OPENALEX" ? "..." : "Verify"}
                        </button>
                      </div>
                    </div>
                    {(verifyFacErr || verifyFacResult) && (
                      <div className="md:col-span-3 rounded border border-slate-200 bg-white p-2.5 text-xs space-y-1">
                        {verifyFacErr && <p className="text-rose-700">{verifyFacErr}</p>}
                        {verifyFacResult && (
                          <>
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-semibold text-slate-800">
                                {verifyFacResult.provider}: {verifyFacResult.normalized_identifier}
                              </span>
                              <span
                                className={`px-2 py-0.5 rounded font-medium ${
                                  verifyFacResult.status === "VERIFIED_MATCH"
                                    ? "bg-emerald-100 text-emerald-800"
                                    : verifyFacResult.status === "UNCERTAIN_MATCH"
                                    ? "bg-amber-100 text-amber-800"
                                    : "bg-rose-100 text-rose-800"
                                }`}
                              >
                                {verifyFacResult.status}
                              </span>
                            </div>
                            {verifyFacResult.warning && (
                              <p className="text-rose-700">{verifyFacResult.warning}</p>
                            )}
                            {verifyFacResult.comparison?.external_name && (
                              <div className="text-slate-700">
                                External Name:{" "}
                                <strong>{verifyFacResult.comparison.external_name}</strong>
                              </div>
                            )}
                            {verifyFacResult.comparison?.external_affiliations?.length > 0 && (
                              <div className="text-slate-600">
                                Affiliations:{" "}
                                {verifyFacResult.comparison.external_affiliations.join("; ")}
                              </div>
                            )}
                            {verifyFacResult.comparison?.reasons?.length > 0 && (
                              <ul className="list-disc pl-4 text-slate-600">
                                {verifyFacResult.comparison.reasons.map((r, idx) => (
                                  <li key={idx}>{r}</li>
                                ))}
                              </ul>
                            )}
                          </>
                        )}
                      </div>
                    )}
                    <div className="md:col-span-3 flex flex-wrap items-center justify-between gap-2 pt-1">
                      <button
                        type="button"
                        disabled={discoveringIds}
                        onClick={() => handleDiscoverFacultyIdentifiers(fac.id)}
                        className="rounded border border-indigo-300 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
                      >
                        {discoveringIds ? "Discovering Identifiers..." : "Discover Identifiers"}
                      </button>
                      <span className="text-[11px] text-slate-500">
                        Discovery is advisory only; click Verify and Save Changes to persist.
                      </span>
                    </div>
                    {discoverIdsErr && (
                      <div className="md:col-span-3 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                        {discoverIdsErr}
                      </div>
                    )}
                    {discoverIdsResult && (
                      <div className="md:col-span-3 rounded-lg border border-slate-200 bg-white p-3 space-y-3 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
                          <span className="font-semibold text-slate-800">
                            Discovered Identity Candidates for {discoverIdsResult.full_name}
                          </span>
                          <span className="text-[11px] text-slate-500">
                            Admin review &amp; Save Changes required
                          </span>
                        </div>
                        {["OPENALEX", "ORCID"].map((provKey) => {
                          const provData = discoverIdsResult.providers?.[provKey];
                          if (!provData) return null;
                          const visibleCands = (provData.candidates || []).filter(
                            (cand) =>
                              !dismissedCandidateKeys.includes(
                                `${cand.provider}:${cand.identifier}`
                              )
                          );
                          return (
                            <div key={provKey} className="space-y-2">
                              <div className="flex items-center justify-between">
                                <span className="font-semibold text-slate-700">
                                  {provKey} ({provData.status})
                                </span>
                                {provData.warning && (
                                  <span className="text-rose-700">{provData.warning}</span>
                                )}
                              </div>
                              {provData.status === "EMPTY" && (
                                <p className="text-slate-500">
                                  No matching candidates found from {provKey}.
                                </p>
                              )}
                              {provData.status === "OK" && visibleCands.length === 0 && (
                                <p className="text-slate-500">
                                  All candidates from {provKey} were dismissed.
                                </p>
                              )}
                              {visibleCands.map((cand) => (
                                <div
                                  key={`${cand.provider}:${cand.identifier}`}
                                  className="rounded border border-slate-200 bg-slate-50 p-2.5 space-y-1.5"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div>
                                      <span className="font-semibold text-slate-900">
                                        {cand.external_name || "Unknown Name"}
                                      </span>{" "}
                                      <span className="text-slate-600">
                                        ({cand.provider}: {cand.identifier})
                                      </span>
                                    </div>
                                    <span
                                      className={`px-2 py-0.5 rounded text-[11px] font-medium ${
                                        cand.classification === "STRONG_CANDIDATE"
                                          ? "bg-emerald-100 text-emerald-800"
                                          : "bg-amber-100 text-amber-800"
                                      }`}
                                    >
                                      {cand.classification}
                                    </span>
                                  </div>
                                  {cand.affiliations?.length > 0 && (
                                    <div className="text-slate-700">
                                      Affiliations: {cand.affiliations.join("; ")}
                                    </div>
                                  )}
                                  {cand.alternative_names?.length > 0 && (
                                    <div className="text-slate-600">
                                      Alternative Names: {cand.alternative_names.join(", ")}
                                    </div>
                                  )}
                                  <div className="flex flex-wrap gap-3 text-slate-600">
                                    {cand.publication_count !== null &&
                                      cand.publication_count !== undefined && (
                                        <span>Works: {cand.publication_count}</span>
                                      )}
                                    {cand.orcid && cand.provider === "OPENALEX" && (
                                      <span>Linked ORCID: {cand.orcid}</span>
                                    )}
                                    {cand.profile_url && (
                                      <a
                                        href={cand.profile_url}
                                        target="_blank"
                                        rel="noreferrer"
                                        className="text-indigo-600 hover:underline"
                                      >
                                        Open External Profile
                                      </a>
                                    )}
                                  </div>
                                  {cand.reasons?.length > 0 && (
                                    <ul className="list-disc pl-4 text-slate-600">
                                      {cand.reasons.map((r, rIdx) => (
                                        <li key={rIdx}>{r}</li>
                                      ))}
                                    </ul>
                                  )}
                                  {cand.warnings?.length > 0 && (
                                    <div className="text-amber-700">
                                      {cand.warnings.join(" ")}
                                    </div>
                                  )}
                                  <div className="flex flex-wrap gap-2 pt-1">
                                    <button
                                      type="button"
                                      onClick={() => handleUseDiscoveredCandidate(cand)}
                                      className="rounded bg-indigo-600 px-2.5 py-1 text-white hover:bg-indigo-700"
                                    >
                                      Use Candidate
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        handleDismissDiscoveredCandidate(
                                          cand.provider,
                                          cand.identifier
                                        )
                                      }
                                      className="rounded border border-slate-300 bg-white px-2.5 py-1 text-slate-700 hover:bg-slate-100"
                                    >
                                      Dismiss Candidate
                                    </button>
                                  </div>
                                </div>
                              ))}
                            </div>
                          );
                        })}
                      </div>
                    )}
                    <div className="md:col-span-3 flex justify-end gap-2">
                      <button
                        type="submit"
                        className="px-4 py-1.5 rounded-lg bg-indigo-600 text-white text-xs font-medium hover:bg-indigo-700"
                      >
                        Save Changes
                      </button>
                    </div>
                  </form>
                )}
              </div>
            ))}
          </div>
        )}

        <PaginationControls
          count={facultyData.count}
          page={facultyPage}
          pageSize={10}
          hasNext={Boolean(facultyData.next)}
          hasPrevious={Boolean(facultyData.previous)}
          onPageChange={setFacultyPage}
        />
      </section>

      <AdminDuplicateReviewPanel isSuperAdmin={isSuperAdmin} onChanged={loadData} />

      <AdminPublicationManagementPanel isSuperAdmin={isSuperAdmin} />

      {isSuperAdmin && <DuplicateMergePanel onMerged={loadData} />}
    </div>
  );
}
