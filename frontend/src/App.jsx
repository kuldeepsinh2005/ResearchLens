import { useEffect, useState } from "react";
import { fetchBackendHealth } from "./api/client.js";

export default function App() {
  const [backendStatus, setBackendStatus] = useState("checking...");

  useEffect(() => {
    fetchBackendHealth()
      .then((data) => setBackendStatus(data.status || "ok"))
      .catch(() => setBackendStatus("offline"));
  }, []);

  return (
    <main className="min-h-screen flex items-center justify-center p-6">
      <section className="max-w-xl w-full bg-white rounded-xl shadow-sm border border-slate-200 p-8 space-y-4">
        <div className="space-y-1">
          <p className="text-xs font-semibold uppercase tracking-wider text-indigo-600">
            Dharmsinh Desai University
          </p>
          <h1 className="text-2xl font-bold text-slate-900">ResearchLens</h1>
          <p className="text-sm text-slate-600">
            Centralized Research Publication Repository for DDU Faculty
          </p>
        </div>
        <div className="rounded-lg border border-slate-200 p-3 text-sm">
          <div className="text-slate-500">Backend API</div>
          <div className="font-semibold text-slate-900">{backendStatus}</div>
        </div>
      </section>
    </main>
  );
}
