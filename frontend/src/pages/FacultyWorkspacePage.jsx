import { useEffect, useState } from "react";
import { facultyApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import DiscoveryImportTab from "../components/faculty/DiscoveryImportTab.jsx";
import FacultyDuplicateReviewTab from "../components/faculty/FacultyDuplicateReviewTab.jsx";
import ManualSubmitTab from "../components/faculty/ManualSubmitTab.jsx";
import MyPublicationsTab from "../components/faculty/MyPublicationsTab.jsx";

export default function FacultyWorkspacePage() {
  const [activeTab, setActiveTab] = useState("publications");
  const [profile, setProfile] = useState(null);
  const [qualifications, setQualifications] = useState("");
  const [researchInterests, setResearchInterests] = useState("");
  const [orcid, setOrcid] = useState("");
  const [scholarId, setScholarId] = useState("");
  const [scholarProfileUrl, setScholarProfileUrl] = useState("");
  const [openalexId, setOpenalexId] = useState("");
  const [verifyingProvider, setVerifyingProvider] = useState("");
  const [verifyResult, setVerifyResult] = useState(null);
  const [verifyErr, setVerifyErr] = useState("");
  const [loadingProfile, setLoadingProfile] = useState(true);
  const [savingProfile, setSavingProfile] = useState(false);
  const [profileMsg, setProfileMsg] = useState("");
  const [profileErr, setProfileErr] = useState("");

  useEffect(() => {
    let active = true;
    facultyApi
      .getMe()
      .then((res) => {
        if (!active) return;
        setProfile(res);
        setQualifications(res.qualifications || "");
        setResearchInterests(res.research_interests || "");
        setOrcid(res.orcid || "");
        setScholarId(res.scholar_id || "");
        setScholarProfileUrl(res.scholar_profile_url || "");
        setOpenalexId(res.openalex_id || "");
      })
      .catch((err) => {
        if (active) setProfileErr(err.message || "Failed to load faculty profile.");
      })
      .finally(() => {
        if (active) setLoadingProfile(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleSaveProfile = async (e) => {
    e.preventDefault();
    setSavingProfile(true);
    setProfileErr("");
    setProfileMsg("");
    try {
      const updated = await facultyApi.updateMe({
        qualifications: qualifications.trim() || null,
        research_interests: researchInterests.trim() || null,
        orcid: orcid.trim() || null,
        scholar_id: scholarId.trim() || null,
        scholar_profile_url: scholarProfileUrl.trim() || null,
        openalex_id: openalexId.trim() || null,
      });
      setProfile(updated);
      setQualifications(updated.qualifications || "");
      setResearchInterests(updated.research_interests || "");
      setOrcid(updated.orcid || "");
      setScholarId(updated.scholar_id || "");
      setScholarProfileUrl(updated.scholar_profile_url || "");
      setOpenalexId(updated.openalex_id || "");
      setProfileMsg("Profile fields updated successfully.");
    } catch (err) {
      setProfileErr(err.message || "Failed to update profile.");
    } finally {
      setSavingProfile(false);
    }
  };

  const handleVerifyIdentifier = async (provider, identifier) => {
    setVerifyErr("");
    setVerifyResult(null);
    if (!identifier.trim()) {
      setVerifyErr(`Enter an ${provider} identifier before verifying.`);
      return;
    }
    setVerifyingProvider(provider);
    try {
      const res = await facultyApi.verifyIdentifier({
        provider,
        identifier: identifier.trim(),
      });
      setVerifyResult(res);
    } catch (err) {
      setVerifyErr(err.message || "Identifier verification failed.");
    } finally {
      setVerifyingProvider("");
    }
  };

  const tabs = [
    { id: "publications", label: "My Publications" },
    { id: "manual", label: "Manual Submit & Enrich" },
    { id: "discovery", label: "Discovery Import" },
    { id: "duplicates", label: "Potential Duplicates" },
    { id: "profile", label: "Profile Settings" },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Faculty Workspace</h1>
        {profile && (
          <p className="text-sm text-slate-600 mt-1">
            {profile.full_name} • {profile.designation} • {profile.department?.code}
          </p>
        )}
      </div>

      <div className="border-b border-rl-border flex flex-wrap gap-1.5">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveTab(tab.id)}
            className={`px-4 py-2.5 text-sm font-semibold border-b-2 transition-colors rounded-t-md ${
              activeTab === tab.id
                ? "border-rl-teal text-rl-teal bg-rl-teal-soft/50"
                : "border-transparent text-rl-ink-secondary hover:text-rl-navy hover:bg-rl-surface-muted/60"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {activeTab === "publications" && <MyPublicationsTab />}
      {activeTab === "manual" && (
        <ManualSubmitTab onSubmitted={() => {}} />
      )}
      {activeTab === "discovery" && (
        <DiscoveryImportTab onImported={() => {}} />
      )}
      {activeTab === "duplicates" && <FacultyDuplicateReviewTab />}
      {activeTab === "profile" && (
        <div className="max-w-2xl rl-card p-6 space-y-5">
          <AlertBanner message={profileErr} onDismiss={() => setProfileErr("")} />
          <AlertBanner
            type="success"
            message={profileMsg}
            onDismiss={() => setProfileMsg("")}
          />

          {loadingProfile ? (
            <div className="text-sm text-slate-500">Loading profile...</div>
          ) : (
            profile && (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm bg-slate-50 rounded-lg p-4 border border-slate-200">
                  <div>
                    <span className="text-slate-500">Full Name:</span>{" "}
                    <strong>{profile.full_name}</strong>
                  </div>
                  <div>
                    <span className="text-slate-500">Designation:</span>{" "}
                    <strong>{profile.designation}</strong>
                  </div>
                  <div>
                    <span className="text-slate-500">Department:</span>{" "}
                    <strong>{profile.department?.name}</strong>
                  </div>
                  <div>
                    <span className="text-slate-500">Login Email:</span>{" "}
                    <strong>{profile.email}</strong>
                  </div>
                </div>

                <form onSubmit={handleSaveProfile} className="space-y-4 text-sm">
                  <div>
                    <label className="block text-xs font-medium text-slate-600 mb-1">
                      Qualifications
                    </label>
                    <input
                      type="text"
                      maxLength={250}
                      value={qualifications}
                      onChange={(e) => setQualifications(e.target.value)}
                      placeholder="e.g. Ph.D. (Computer Engineering), M.Tech."
                      className="w-full rounded-lg border border-slate-300 px-3 py-2"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 mb-1">
                      Research Interests
                    </label>
                    <textarea
                      rows={3}
                      value={researchInterests}
                      onChange={(e) => setResearchInterests(e.target.value)}
                      placeholder="e.g. Machine Learning, Distributed Systems"
                      className="w-full rounded-lg border border-slate-300 px-3 py-2"
                    />
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Google Scholar ID
                      </label>
                      <input
                        type="text"
                        maxLength={100}
                        value={scholarId}
                        onChange={(e) => setScholarId(e.target.value)}
                        placeholder="e.g. abc123XYZ or Scholar citations URL"
                        className="w-full rounded-lg border border-slate-300 px-3 py-2"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Google Scholar Profile URL
                      </label>
                      <input
                        type="url"
                        maxLength={500}
                        value={scholarProfileUrl}
                        onChange={(e) => setScholarProfileUrl(e.target.value)}
                        placeholder="https://scholar.google.com/citations?user=..."
                        className="w-full rounded-lg border border-slate-300 px-3 py-2"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        ORCID
                      </label>
                      <div className="flex gap-2">
                        <input
                          type="text"
                          maxLength={64}
                          value={orcid}
                          onChange={(e) => {
                            setOrcid(e.target.value);
                            setVerifyResult(null);
                            setVerifyErr("");
                          }}
                          placeholder="0000-0002-1825-0097"
                          className="w-full rounded-lg border border-slate-300 px-3 py-2"
                        />
                        <button
                          type="button"
                          disabled={Boolean(verifyingProvider)}
                          onClick={() => handleVerifyIdentifier("ORCID", orcid)}
                          className="shrink-0 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {verifyingProvider === "ORCID" ? "Checking..." : "Verify"}
                        </button>
                      </div>
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        OpenAlex ID
                      </label>
                      <div className="flex gap-2">
                        <input
                          type="text"
                          maxLength={64}
                          value={openalexId}
                          onChange={(e) => {
                            setOpenalexId(e.target.value);
                            setVerifyResult(null);
                            setVerifyErr("");
                          }}
                          placeholder="A5023888391 or https://openalex.org/A..."
                          className="w-full rounded-lg border border-slate-300 px-3 py-2"
                        />
                        <button
                          type="button"
                          disabled={Boolean(verifyingProvider)}
                          onClick={() => handleVerifyIdentifier("OPENALEX", openalexId)}
                          className="shrink-0 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          {verifyingProvider === "OPENALEX" ? "Checking..." : "Verify"}
                        </button>
                      </div>
                    </div>
                  </div>
                  {verifyErr && (
                    <AlertBanner message={verifyErr} onDismiss={() => setVerifyErr("")} />
                  )}
                  {verifyResult && (
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-800">
                          {verifyResult.provider}: {verifyResult.normalized_identifier}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded font-medium ${
                            verifyResult.status === "VERIFIED_MATCH"
                              ? "bg-emerald-100 text-emerald-800"
                              : verifyResult.status === "UNCERTAIN_MATCH"
                              ? "bg-amber-100 text-amber-800"
                              : "bg-rose-100 text-rose-800"
                          }`}
                        >
                          {verifyResult.status}
                        </span>
                      </div>
                      {verifyResult.warning && (
                        <p className="text-rose-700">{verifyResult.warning}</p>
                      )}
                      {verifyResult.comparison && (
                        <div className="text-slate-700 space-y-1">
                          {verifyResult.comparison.external_name && (
                            <div>
                              External Name: <strong>{verifyResult.comparison.external_name}</strong>
                            </div>
                          )}
                          {verifyResult.comparison.external_affiliations?.length > 0 && (
                            <div>
                              Affiliations: {verifyResult.comparison.external_affiliations.join("; ")}
                            </div>
                          )}
                          {verifyResult.comparison.reasons?.length > 0 && (
                            <ul className="list-disc pl-4 text-slate-600">
                              {verifyResult.comparison.reasons.map((r, idx) => (
                                <li key={idx}>{r}</li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                  <button
                    type="submit"
                    disabled={savingProfile}
                    className="rounded-lg bg-indigo-600 text-white px-4 py-2 font-medium hover:bg-indigo-700 disabled:opacity-50"
                  >
                    {savingProfile ? "Saving..." : "Save Profile"}
                  </button>
                </form>
              </>
            )
          )}
        </div>
      )}
    </div>
  );
}
