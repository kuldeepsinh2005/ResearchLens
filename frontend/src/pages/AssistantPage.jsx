import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { assistantApi, assistantV2Api } from "../api/client.js";
import AssistantV2ResponseCard from "../components/assistant/AssistantV2ResponseCard.jsx";
import { useAssistantContext } from "../context/AssistantContext.jsx";
import { useAuth } from "../context/AuthContext.jsx";
import {
  getFriendlyHttpError,
  sanitizeConversationContext,
} from "../utils/assistantV2.js";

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
  const {
    conversationPayload,
    recordTurn,
    clearConversation,
    v2Context,
    v2Turns,
    recordV2Turn,
    clearV2Conversation,
    beginRequest,
    cancelActiveRequest,
    finishRequest,
    isCurrentEpoch,
  } = useAssistantContext();
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const prevUserIdRef = useRef(userId);
  const [mode, setMode] = useState("v2"); // "v2" (default Beta) | "v1" (legacy)
  const [question, setQuestion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [turns, setTurns] = useState([]);
  const [errorState, setErrorState] = useState(null);

  useEffect(() => {
    if (prevUserIdRef.current !== userId) {
      prevUserIdRef.current = userId;
      setTurns([]);
      setErrorState(null);
      setSubmitting(false);
      setQuestion("");
    }
  }, [userId]);

  const handleClear = () => {
    setSubmitting(false);
    setErrorState(null);
    if (mode === "v2") {
      clearV2Conversation();
    } else {
      setTurns([]);
      clearConversation();
    }
  };

  const switchToLegacyV1 = (preservedQuestion = "") => {
    cancelActiveRequest();
    setSubmitting(false);
    setErrorState(null);
    if (typeof preservedQuestion === "string" && preservedQuestion.trim()) {
      setQuestion(preservedQuestion.trim());
    }
    setMode("v1");
  };

  const submitV2Question = async (rawText) => {
    const cleaned = rawText.trim();
    if (!cleaned || submitting) return;

    const { epoch, signal } = beginRequest();
    setSubmitting(true);
    setErrorState(null);
    try {
      const data = await assistantV2Api.ask(
        {
          question: cleaned,
          conversation_context: sanitizeConversationContext(v2Context),
        },
        { signal }
      );
      if (!isCurrentEpoch(epoch)) return;
      recordV2Turn({ question: cleaned, response: data }, data?.next_conversation_context);
      setQuestion("");
    } catch (err) {
      if (err?.name === "AbortError" || !isCurrentEpoch(epoch)) return;
      // Preserve structured 503 response cards when backend returns an ask payload.
      if (err?.status === 503 && err?.data && typeof err.data === "object" && err.data.status) {
        recordV2Turn({ question: cleaned, response: err.data }, err.data.next_conversation_context);
        return;
      }
      setErrorState(getFriendlyHttpError(err));
    } finally {
      finishRequest(epoch);
      if (isCurrentEpoch(epoch)) {
        setSubmitting(false);
      }
    }
  };

  const submitV1Question = async (rawText) => {
    const cleaned = rawText.trim();
    if (!cleaned || submitting) return;

    const { epoch, signal } = beginRequest();
    setSubmitting(true);
    setErrorState(null);
    try {
      const data = await assistantApi.ask(
        {
          question: cleaned,
          conversation_context: conversationPayload,
        },
        { signal }
      );
      if (!isCurrentEpoch(epoch)) return;

      const pubIds = data?.evidence?.evidence_ids?.publications || [];
      const facIds = data?.evidence?.evidence_ids?.faculty || [];

      recordTurn({ role: "user", content: cleaned });
      recordTurn({
        role: "assistant",
        content: data?.answer || "",
        publicationIds: pubIds,
        facultyIds: facIds,
        replaceRefs: data?.status !== "clarification_required",
      });

      setTurns((prev) => [...prev, { question: cleaned, response: data }]);
      setQuestion("");
    } catch (err) {
      if (err?.name === "AbortError" || !isCurrentEpoch(epoch)) return;
      const fallback = err?.data;
      if (fallback && fallback.answer) {
        const fbPubIds = fallback?.evidence?.evidence_ids?.publications || [];
        const fbFacIds = fallback?.evidence?.evidence_ids?.faculty || [];
        recordTurn({ role: "user", content: cleaned });
        if (fbPubIds.length > 0 || fbFacIds.length > 0) {
          recordTurn({
            role: "assistant",
            content: fallback.answer,
            publicationIds: fbPubIds,
            facultyIds: fbFacIds,
            replaceRefs: true,
          });
        }
        setTurns((prev) => [...prev, { question: cleaned, response: fallback }]);
        setQuestion("");
      } else {
        setErrorState(getFriendlyHttpError(err));
      }
    } finally {
      finishRequest(epoch);
      if (isCurrentEpoch(epoch)) {
        setSubmitting(false);
      }
    }
  };

  const submitQuestion = (rawText) => {
    if (mode === "v2") {
      return submitV2Question(rawText);
    }
    return submitV1Question(rawText);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    submitQuestion(question);
  };

  const activeTurnsCount = mode === "v2" ? v2Turns.length : turns.length;

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h1 className="text-2xl font-bold text-slate-900">Research Assistant</h1>
            {mode === "v2" ? (
              <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200">
                v2 (Beta)
              </span>
            ) : (
              <span className="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 border border-slate-300">
                Legacy v1
              </span>
            )}
          </div>
          <p className="text-sm text-slate-600 mt-1">
            Ask questions about public DDU faculty profiles, publications, and repository counts.
            Answers are grounded in retrieved metadata with validated citations.
          </p>
          {mode === "v2" && (
            <p className="text-xs text-amber-700 mt-1">
              v2 (Beta) uses strict query validation and may report planning failures on complex questions while model evaluation is in progress.
            </p>
          )}
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <div className="inline-flex rounded-md border border-slate-300 bg-white overflow-hidden text-xs font-medium">
            <button
              type="button"
              onClick={() => {
                cancelActiveRequest();
                setSubmitting(false);
                setErrorState(null);
                setMode("v2");
              }}
              className={`px-3 py-1.5 ${mode === "v2" ? "bg-indigo-600 text-white" : "text-slate-700 hover:bg-slate-50"}`}
            >
              v2 (Beta)
            </button>
            <button
              type="button"
              onClick={() => switchToLegacyV1(question)}
              className={`px-3 py-1.5 border-l border-slate-300 ${mode === "v1" ? "bg-slate-800 text-white" : "text-slate-700 hover:bg-slate-50"}`}
            >
              Legacy v1
            </button>
          </div>
          {activeTurnsCount > 0 && (
            <button
              type="button"
              onClick={handleClear}
              className="px-3 py-1.5 text-sm font-medium rounded-md border border-slate-300 text-slate-700 hover:bg-slate-100"
            >
              Clear Conversation
            </button>
          )}
        </div>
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
            maxLength={mode === "v2" ? 1000 : 500}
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

      {errorState && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700 space-y-2">
          <div className="font-semibold">{errorState.title}</div>
          <div>{errorState.message}</div>
          {errorState.offerLegacyFallback && mode === "v2" && (
            <button
              type="button"
              onClick={() => switchToLegacyV1(question)}
              className="text-xs font-medium px-3 py-1 rounded border border-indigo-300 bg-white text-indigo-700 hover:bg-indigo-50"
            >
              Try legacy v1
            </button>
          )}
        </div>
      )}

      {mode === "v2" ? (
        <div className="space-y-4">
          {v2Turns.map((turn, idx) => (
            <AssistantV2ResponseCard
              key={idx}
              question={turn.question}
              response={turn.response}
              onTryLegacyV1={switchToLegacyV1}
              onSelectClarification={(clarQ) => submitV2Question(clarQ)}
              submitting={submitting}
            />
          ))}
        </div>
      ) : (
        <div className="space-y-4">
        {turns.map((turn, idx) => {
          const res = turn.response;
          const badgeClass = STATUS_STYLES[res.status] || STATUS_STYLES.unsupported;
          const analytics = res?.evidence?.analytics || [];
          const pubEvidence = res?.evidence?.publications || [];
          const relatedSuggestions = res?.evidence?.related_suggestions || [];
          const facEvidence = res?.evidence?.faculty || [];
          const citations = res?.citations || [];
          const warnings = res?.warnings || [];
          const showFallbackEvidence = res.status === "error" && (pubEvidence.length > 0 || facEvidence.length > 0);

          return (
            <div key={idx} className="rl-card border-l-4 border-l-rl-navy p-5 sm:p-6 space-y-4">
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
                <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 space-y-2">
                  <div className="text-xs font-semibold text-slate-600 uppercase tracking-wide">
                    Authoritative Repository Statistics
                  </div>
                  {analytics.map((item, aIdx) => (
                    <div key={aIdx} className="text-sm text-slate-800 space-y-1">
                      <div className="font-medium text-slate-900">
                        {item.metric.replaceAll("_", " ")}
                      </div>
                      {item.metric === "publications_by_year" ? (
                        Array.isArray(item.value) && item.value.length > 0 ? (
                          <div className="text-sm">
                            {item.value.map((row) => `${row.year}: ${row.count}`).join(" · ")}
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500">No matching publications found.</div>
                        )
                      ) : item.metric === "publications_by_venue_type" ? (
                        Array.isArray(item.value) && item.value.length > 0 ? (
                          <div className="text-sm">
                            {item.value.map((row) => `${row.venue_type}: ${row.count}`).join(" · ")}
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500">No matching publications found.</div>
                        )
                      ) : item.metric === "publications_missing_metadata" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          Missing/invalid year: <strong>{item.value.missing_year_count ?? 0}</strong> ·{" "}
                          Missing venue: <strong>{item.value.missing_venue_count ?? 0}</strong> ·{" "}
                          Missing either: <strong>{item.value.missing_either_count ?? 0}</strong>
                        </div>
                      ) : item.metric === "publications_multiple_faculty_coauthors" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          Approved associations (≥{item.value.min_faculty ?? 2} faculty):{" "}
                          <strong>{item.value.approved_count ?? 0}</strong> · Raw author metadata matches:{" "}
                          <strong>{item.value.raw_count ?? 0}</strong>
                        </div>
                      ) : item.metric === "faculty_coauthors" ? (
                        Array.isArray(item.value) && item.value.length > 0 ? (
                          <ul className="space-y-1.5 text-xs">
                            {item.value.map((co) => (
                              <li key={co.faculty_id} className="rounded border border-slate-200 bg-white px-2.5 py-1.5">
                                <div>
                                  <Link to={`/faculty/${co.faculty_id}`} className="font-medium text-indigo-700 hover:underline">
                                    {co.full_name}
                                  </Link>{" "}
                                  — listed in author metadata: <strong>{co.raw_shared_count ?? 0}</strong> ·
                                  approved for both: <strong>{co.approved_shared_count ?? 0}</strong>
                                </div>
                                {Array.isArray(co.shared_titles) && co.shared_titles.length > 0 && (
                                  <ul className="list-disc list-inside mt-1 text-slate-600 space-y-0.5">
                                    {co.shared_titles.map((st) => (
                                      <li key={st.id}>
                                        <Link to={`/publications/${st.id}`} className="text-indigo-700 hover:underline">
                                          {st.title}
                                        </Link>{" "}
                                        ({st.publication_year}) —{" "}
                                        <span className="text-slate-500">
                                          {st.approved_for_both
                                            ? "approved & listed"
                                            : "listed in author metadata only"}
                                        </span>
                                      </li>
                                    ))}
                                  </ul>
                                )}
                              </li>
                            ))}
                          </ul>
                        ) : (
                          <div className="text-xs text-slate-500">No qualifying co-authors found.</div>
                        )
                      ) : item.metric === "department_research_areas" ? (
                        Array.isArray(item.value) && item.value.length > 0 ? (
                          <div className="flex flex-wrap gap-1.5">
                            {item.value.map((row) => (
                              <span
                                key={row.area}
                                className="text-xs px-2 py-0.5 rounded-full bg-white border border-slate-200 text-slate-700"
                              >
                                {row.area} ({row.publication_count ?? 0} pubs, {row.faculty_count ?? 0} faculty)
                              </span>
                            ))}
                          </div>
                        ) : (
                          <div className="text-xs text-slate-500">No recorded research areas found.</div>
                        )
                      ) : item.metric === "year_comparison" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          {item.value.year_a}: <strong>{item.value.count_a ?? 0}</strong> vs{" "}
                          {item.value.year_b}: <strong>{item.value.count_b ?? 0}</strong> (
                          {item.value.relation}, diff {item.value.difference >= 0 ? `+${item.value.difference}` : item.value.difference})
                        </div>
                      ) : item.metric === "most_productive_year" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          {Array.isArray(item.value.top_years) && item.value.top_years.length > 0 ? (
                            <>
                              Year(s): <strong>{item.value.top_years.join(", ")}</strong> —{" "}
                              <strong>{item.value.top_count ?? 0}</strong> publications
                            </>
                          ) : (
                            "No publicly visible publications found."
                          )}
                        </div>
                      ) : item.metric === "journal_share" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          {item.value.percentage === null || item.value.percentage === undefined ? (
                            "No publications available to calculate percentage."
                          ) : (
                            <>
                              <strong>{item.value.percentage}%</strong> ({item.value.numerator ?? 0}/
                              {item.value.denominator ?? 0}) {String(item.value.venue_type || "").toLowerCase()}
                            </>
                          )}
                        </div>
                      ) : item.metric === "most_common_venue" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700 space-y-1">
                          <div>
                            Top venue(s):{" "}
                            <strong>
                              {Array.isArray(item.value.top_venues) && item.value.top_venues.length > 0
                                ? item.value.top_venues.join(", ")
                                : "None"}
                            </strong>{" "}
                            ({item.value.top_count ?? 0} publications; {item.value.missing_venue_count ?? 0} missing venue)
                          </div>
                        </div>
                      ) : item.metric === "faculty_venue_comparison" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700 space-y-1">
                          {["faculty_a", "faculty_b"].map((key) => {
                            const f = item.value[key] || {};
                            return (
                              <div key={key}>
                                <strong>{f.full_name || "Unknown"}</strong>: Journal <strong>{f.journal ?? 0}</strong> ·
                                Conference <strong>{f.conference ?? 0}</strong> · Other <strong>{f.other ?? 0}</strong> ·
                                Total <strong>{f.total ?? 0}</strong>
                              </div>
                            );
                          })}
                        </div>
                      ) : item.metric === "faculty_topic_comparison" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700 space-y-0.5">
                          <div>
                            Topic: <strong>{item.value.topic}</strong> —{" "}
                            <strong>{item.value.faculty_a?.full_name}</strong>: {item.value.faculty_a?.count ?? 0} ·{" "}
                            <strong>{item.value.faculty_b?.full_name}</strong>: {item.value.faculty_b?.count ?? 0} (leader: {item.value.leader})
                          </div>
                        </div>
                      ) : item.metric === "half_year_publication_count" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          {item.value.count === null || item.value.count === undefined ? (
                            <span>
                              Unavailable: only <strong>{item.value.available_with_date ?? 0}</strong> of{" "}
                              <strong>{item.value.total_in_year ?? 0}</strong> publications in {item.value.year} have an exact date.
                            </span>
                          ) : (
                            <span>
                              {item.value.half === 1 ? "First" : "Second"} half of {item.value.year}:{" "}
                              <strong>{item.value.count}</strong>
                            </span>
                          )}
                        </div>
                      ) : item.metric === "faculty_first_publication" && item.value && typeof item.value === "object" ? (
                        <div className="text-xs text-slate-700">
                          {Array.isArray(item.value.faculty) && item.value.faculty.length > 0 ? (
                            <span>
                              {item.value.faculty
                                .map((f) => `${f.full_name} (${f.first_publication_year})`)
                                .join(" · ")}
                            </span>
                          ) : (
                            `No active faculty had their earliest approved publication in ${item.value.year_from}–${item.value.year_to}.`
                          )}
                        </div>
                      ) : item.metric === "faculty_publication_count" ? (
                        <span className="font-semibold">
                          {item.value}
                          {item.filters?.faculty_name ? ` (${item.filters.faculty_name}` : ""}
                          {item.filters?.year ? `${item.filters?.faculty_name ? ", " : " ("}${item.filters.year}` : ""}
                          {(item.filters?.faculty_name || item.filters?.year) ? ")" : ""}
                        </span>
                      ) : item.metric === "shared_publications_count" ? (
                        <div className="text-xs text-slate-600 space-y-1">
                          <div>
                            Raw author metadata matches: <strong>{item.raw_shared_count ?? 0}</strong> ·
                            Approved faculty associations: <strong>{item.approved_shared_count ?? 0}</strong>
                          </div>
                          {Array.isArray(item.shared_publications) && item.shared_publications.length > 0 ? (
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
                          ) : (
                            <div className="text-xs text-slate-500">No shared publications found.</div>
                          )}
                        </div>
                      ) : (
                        <span className="font-semibold">
                          {item.value === null || item.value === undefined
                            ? "—"
                            : Array.isArray(item.value)
                            ? item.value.length === 0
                              ? "No matching records"
                              : `${item.value.length} item(s)`
                            : typeof item.value === "object"
                            ? JSON.stringify(item.value)
                            : String(item.value)}
                        </span>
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
                            {p.retrieval?.match_tier === "direct" && (
                              <span className="text-emerald-700 ml-2">[Direct match]</span>
                            )}
                            {p.retrieval?.match_tier === "related" && (
                              <span className="text-rl-info ml-2">[Related (semantic)]</span>
                            )}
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

              {relatedSuggestions.length > 0 && (
                <div className="space-y-2 border-t border-slate-100 pt-3">
                  <div className="text-xs font-semibold text-rl-info uppercase tracking-wide">
                    Related suggestions — not direct evidence
                  </div>
                  <p className="text-xs text-slate-500">
                    These semantically similar records did not directly match the query terms and were not used as factual evidence or citations.
                  </p>
                  <ul className="space-y-1.5">
                    {relatedSuggestions.map((p) => (
                      <li
                        key={p.id}
                        className="text-xs rounded-md border border-rl-info-border bg-rl-info-soft/70 px-3 py-2"
                      >
                        <Link to={`/publications/${p.id}`} className="text-indigo-700 hover:underline font-medium">
                          {p.title}
                        </Link>
                        {p.publication_year && <span className="text-slate-500 ml-1">({p.publication_year})</span>}
                        {p.venue_name && <span className="text-slate-500 ml-1">· {p.venue_name}</span>}
                        <span className="text-rl-info ml-2">[Related suggestion]</span>
                      </li>
                    ))}
                  </ul>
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
      )}
    </div>
  );
}
