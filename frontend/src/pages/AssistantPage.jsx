import { useState } from "react";
import { Link } from "react-router-dom";
import { assistantApi } from "../api/client.js";
import { useAssistantContext } from "../context/AssistantContext.jsx";

const STATUS_STYLES = {
  ok: "bg-emerald-50 text-emerald-700 border-emerald-200",
  clarification_required: "bg-amber-50 text-amber-800 border-amber-200",
  insufficient_evidence: "bg-amber-50 text-amber-800 border-amber-200",
  unsupported: "bg-slate-100 text-slate-700 border-slate-300",
  error: "bg-rose-50 text-rose-700 border-rose-200",
};

const ERROR_CODE_LABELS = {
  service_unavailable: "Ollama unavailable",
  timeout: "Ollama timeout",
  model_not_found: "Model unavailable",
  inference_error: "Inference failed",
  malformed_response: "Malformed response",
  invalid_model_output: "Invalid model output",
};

function getStatusLabel(res) {
  if (res?.status === "error" && res?.error_code && ERROR_CODE_LABELS[res.error_code]) {
    return ERROR_CODE_LABELS[res.error_code];
  }
  return (res?.status || "ok").replaceAll("_", " ");
}

const EXAMPLE_QUESTIONS = [
  "Find papers about bot detection",
  "Who works on cryptography?",
  "Show publication counts by year between 2020 and 2024",
  "How many faculty members work on NLP?",
];

export default function AssistantPage() {
  const { conversationPayload, recordTurn, clearConversation } = useAssistantContext();
  const [question, setQuestion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [turns, setTurns] = useState([]);
  const [errorBanner, setErrorBanner] = useState("");

  const handleClear = () => {
    setTurns([]);
    setErrorBanner("");
    clearConversation();
  };

  const submitQuestion = async (rawText) => {
    const cleaned = rawText.trim();
    if (!cleaned || submitting) return;

    setSubmitting(true);
    setErrorBanner("");
    try {
      const data = await assistantApi.ask({
        question: cleaned,
        conversation_context: conversationPayload,
      });

      const pubIds = data?.evidence?.evidence_ids?.publications || [];
      const facIds = data?.evidence?.evidence_ids?.faculty || [];

      recordTurn({ role: "user", content: cleaned });
      recordTurn({
        role: "assistant",
        content: data?.answer || "",
        publicationIds: pubIds,
        facultyIds: facIds,
      });

      setTurns((prev) => [...prev, { question: cleaned, response: data }]);
      setQuestion("");
    } catch (err) {
      // On 503 Ollama failure, backend still returns structured evidence + safe message.
      const fallback = err?.data;
      if (fallback && fallback.answer) {
        recordTurn({ role: "user", content: cleaned });
        setTurns((prev) => [...prev, { question: cleaned, response: fallback }]);
        setQuestion("");
      } else {
        setErrorBanner(err?.message || "Unable to process your question right now.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    submitQuestion(question);
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Research Assistant</h1>
          <p className="text-sm text-slate-600 mt-1">
            Ask questions about public DDU faculty profiles, publications, and repository counts.
            Answers are grounded in retrieved metadata with validated citations.
          </p>
        </div>
        {turns.length > 0 && (
          <button
            type="button"
            onClick={handleClear}
            className="px-3 py-1.5 text-sm font-medium rounded-md border border-slate-300 text-slate-700 hover:bg-slate-100"
          >
            Clear Conversation
          </button>
        )}
      </div>

      <form onSubmit={handleSubmit} className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-3">
        <label htmlFor="assistant-question" className="block text-sm font-medium text-slate-700">
          Your question
        </label>
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            id="assistant-question"
            type="text"
            value={question}
            maxLength={500}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g., Find papers about bot detection"
            className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
            disabled={submitting}
          />
          <button
            type="submit"
            disabled={submitting || !question.trim()}
            className="px-5 py-2 rounded-lg text-sm font-medium bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {submitting ? "Thinking..." : "Ask"}
          </button>
        </div>
        <div className="flex flex-wrap gap-2">
          {EXAMPLE_QUESTIONS.map((sample) => (
            <button
              key={sample}
              type="button"
              onClick={() => submitQuestion(sample)}
              disabled={submitting}
              className="text-xs px-2.5 py-1 rounded-full bg-slate-100 text-slate-600 hover:bg-indigo-50 hover:text-indigo-700 transition-colors"
            >
              {sample}
            </button>
          ))}
        </div>
        <p className="text-[11px] text-slate-500">
          Temporary session only: conversation context clears on page refresh, logout, or login.
        </p>
      </form>

      {errorBanner && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          {errorBanner}
        </div>
      )}

      <div className="space-y-4">
        {turns.map((turn, idx) => {
          const res = turn.response;
          const badgeClass = STATUS_STYLES[res.status] || STATUS_STYLES.unsupported;
          const analytics = res?.evidence?.analytics || [];
          const pubEvidence = res?.evidence?.publications || [];
          const facEvidence = res?.evidence?.faculty || [];
          const citations = res?.citations || [];
          const warnings = res?.warnings || [];
          const showFallbackEvidence = res.status === "error" && (pubEvidence.length > 0 || facEvidence.length > 0);

          return (
            <div key={idx} className="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
              <div>
                <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Question
                </div>
                <div className="text-slate-900 font-medium mt-0.5">{turn.question}</div>
              </div>

              <div className="border-t border-slate-100 pt-3 space-y-2">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className={`text-xs font-medium px-2 py-0.5 rounded-full border ${badgeClass}`}>
                    {getStatusLabel(res)}
                  </span>
                  {res?.plan?.intent && (
                    <span className="text-xs text-slate-500">Intent: {res.plan.intent}</span>
                  )}
                  {res.model && (
                    <span className="text-xs text-slate-400">Model: {res.model}</span>
                  )}
                </div>
                <p className="text-sm text-slate-800 whitespace-pre-wrap leading-relaxed">
                  {res.answer}
                </p>
              </div>

              {analytics.length > 0 && (
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 space-y-1.5">
                  <div className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Authoritative Repository Statistics
                  </div>
                  {analytics.map((item, aIdx) => (
                    <div key={aIdx} className="text-sm text-slate-800">
                      <span className="font-medium">{item.metric}:</span>{" "}
                      {Array.isArray(item.value) ? (
                        <span>
                          {item.value.map((row) => `${row.year}: ${row.count}`).join(" · ")}
                        </span>
                      ) : (
                        <span className="font-semibold">{String(item.value)}</span>
                      )}
                      {item.metric === "shared_publications_count" && (
                        <div className="text-xs text-slate-600 mt-1 space-y-1">
                          <div>
                            Raw author metadata matches: <strong>{item.raw_shared_count ?? 0}</strong> ·
                            Approved faculty associations: <strong>{item.approved_shared_count ?? 0}</strong>
                          </div>
                          {(item.shared_publications || []).length > 0 && (
                            <ul className="list-disc list-inside space-y-0.5">
                              {item.shared_publications.map((sp) => (
                                <li key={sp.id}>
                                  <Link to={`/publications/${sp.id}`} className="text-indigo-700 hover:underline">
                                    {sp.title}
                                  </Link>{" "}
                                  ({sp.publication_year}) —{" "}
                                  <span className="text-slate-500">
                                    {sp.match_type === "approved_and_raw"
                                      ? "approved & listed"
                                      : sp.match_type === "raw_only"
                                      ? "listed in author metadata only"
                                      : "approved association"}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          )}
                        </div>
                      )}
                      {item.note && (
                        <div className="text-xs text-slate-500">{item.note}</div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {citations.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Validated Citations
                  </div>
                  <ul className="space-y-1.5">
                    {citations.map((c) => (
                      <li
                        key={c.label}
                        className="text-xs flex items-start gap-2 rounded-md border border-slate-200 bg-slate-50 px-3 py-2"
                      >
                        <span className="font-mono font-semibold text-indigo-700 shrink-0">
                          [{c.label}]
                        </span>
                        <div className="min-w-0">
                          {c.type === "publication" ? (
                            <Link
                              to={`/publications/${c.id}`}
                              className="text-indigo-700 hover:underline font-medium"
                            >
                              {c.title}
                            </Link>
                          ) : c.type === "faculty" ? (
                            <Link
                              to={`/faculty/${c.id}`}
                              className="text-indigo-700 hover:underline font-medium"
                            >
                              {c.full_name}
                            </Link>
                          ) : (
                            <span className="font-medium text-slate-800">
                              {c.metric} (authoritative database metric)
                            </span>
                          )}
                          {c.type === "publication" && c.publication_year && (
                            <span className="text-slate-500 ml-1">({c.publication_year})</span>
                          )}
                          {c.type === "faculty" && c.designation && (
                            <span className="text-slate-500 ml-1">— {c.designation}</span>
                          )}
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {showFallbackEvidence && (
                <div className="space-y-3 border-t border-slate-100 pt-3">
                  <div className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Retrieved Public Evidence (No LLM answer generated)
                  </div>
                  {pubEvidence.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-xs font-medium text-slate-500">
                        Publications ({pubEvidence.length})
                      </div>
                      <ul className="space-y-1.5">
                        {pubEvidence.map((p) => (
                          <li key={p.id} className="text-xs rounded-md border border-slate-200 bg-slate-50 px-3 py-2">
                            <Link to={`/publications/${p.id}`} className="text-indigo-700 hover:underline font-medium">
                              {p.title}
                            </Link>
                            {p.publication_year && <span className="text-slate-500 ml-1">({p.publication_year})</span>}
                            {p.venue_name && <span className="text-slate-500 ml-1">· {p.venue_name}</span>}
                            {!p.abstract_available && (
                              <span className="text-amber-700 ml-2">[abstract unavailable]</span>
                            )}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {facEvidence.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-xs font-medium text-slate-500">
                        Faculty ({facEvidence.length})
                      </div>
                      <ul className="space-y-1.5">
                        {facEvidence.map((f) => (
                          <li key={f.id} className="text-xs rounded-md border border-slate-200 bg-slate-50 px-3 py-2">
                            <Link to={`/faculty/${f.id}`} className="text-indigo-700 hover:underline font-medium">
                              {f.full_name}
                            </Link>
                            {f.designation && <span className="text-slate-500 ml-1">— {f.designation}</span>}
                            {f.department?.name && <span className="text-slate-500 ml-1">({f.department.name})</span>}
                            {!f.research_interests_available && (
                              <span className="text-slate-400 ml-2">[no research interests listed]</span>
                            )}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {warnings.length > 0 && (
                <div className="rounded-md bg-amber-50 border border-amber-200 px-3 py-2 text-xs text-amber-800 space-y-1">
                  {warnings.map((w, wIdx) => (
                    <div key={wIdx}>• {w}</div>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
