import { useEffect, useState } from "react";
import { facultyApi } from "../api/client.js";
import AlertBanner from "../components/AlertBanner.jsx";
import DiscoveryImportTab from "../components/faculty/DiscoveryImportTab.jsx";
import ManualSubmitTab from "../components/faculty/ManualSubmitTab.jsx";
import MyPublicationsTab from "../components/faculty/MyPublicationsTab.jsx";

export default function FacultyWorkspacePage() {
  const [activeTab, setActiveTab] = useState("publications");
  const [profile, setProfile] = useState(null);
  const [qualifications, setQualifications] = useState("");
  const [researchInterests, setResearchInterests] = useState("");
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
      });
      setProfile(updated);
      setProfileMsg("Profile fields updated successfully.");
    } catch (err) {
      setProfileErr(err.message || "Failed to update profile.");
    } finally {
      setSavingProfile(false);
    }
  };

  const tabs = [
    { id: "publications", label: "My Publications" },
    { id: "manual", label: "Manual Submit & Enrich" },
    { id: "discovery", label: "Discovery Import" },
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

      <div className="border-b border-slate-200 flex flex-wrap gap-2">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveTab(tab.id)}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === tab.id
                ? "border-indigo-600 text-indigo-600"
                : "border-transparent text-slate-600 hover:text-slate-900"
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
      {activeTab === "profile" && (
        <div className="max-w-2xl bg-white rounded-xl border border-slate-200 p-6 space-y-5">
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
