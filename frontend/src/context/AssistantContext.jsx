import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useAuth } from "./AuthContext.jsx";
import { EMPTY_V2_CONTEXT, sanitizeConversationContext } from "../utils/assistantV2.js";

const MAX_RECENT_MESSAGES = 6;
const MAX_MESSAGE_LENGTH = 500;
const MAX_REFERENCED_IDS = 10;

const AssistantContext = createContext(null);

function trimUniqueIds(ids, maxCount = MAX_REFERENCED_IDS) {
  const seen = new Set();
  const out = [];
  for (const id of ids) {
    if (typeof id !== "string" || !id.trim()) continue;
    const norm = id.trim();
    if (seen.has(norm)) continue;
    seen.add(norm);
    out.push(norm);
  }
  return out.slice(-maxCount);
}

/**
 * In-memory, page-session-only conversation context for ResearchLens assistant (v1 & v2).
 *
 * - Never persists to browser storage, cookies, or the backend database.
 * - Preserved across SPA navigation within the mounted page session.
 * - Automatically cleared (and aborts in-flight requests!) on logout, login, or account switch.
 * - Monotonic requestEpochRef prevents stale responses from overwriting newer turns or accounts.
 */
export function AssistantProvider({ children }) {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const prevUserIdRef = useRef(userId);
  const requestEpochRef = useRef(0);
  const activeAbortRef = useRef(null);

  // Legacy v1 state (preserved verbatim)
  const [messages, setMessages] = useState([]);
  const [referencedPublicationIds, setReferencedPublicationIds] = useState([]);
  const [referencedFacultyIds, setReferencedFacultyIds] = useState([]);

  // v2 (Beta) state (allowlisted, strictly in memory)
  const [v2Context, setV2Context] = useState(() => ({ ...EMPTY_V2_CONTEXT }));
  const [v2Turns, setV2Turns] = useState([]);

  const abortActiveRequest = useCallback(() => {
    if (activeAbortRef.current) {
      activeAbortRef.current.abort();
      activeAbortRef.current = null;
    }
  }, []);

  const beginRequest = useCallback(() => {
    abortActiveRequest();
    const epoch = requestEpochRef.current + 1;
    requestEpochRef.current = epoch;
    const controller = new AbortController();
    activeAbortRef.current = controller;
    return { epoch, signal: controller.signal };
  }, [abortActiveRequest]);

  const cancelActiveRequest = useCallback(() => {
    requestEpochRef.current += 1;
    abortActiveRequest();
  }, [abortActiveRequest]);

  const finishRequest = useCallback((epoch) => {
    if (requestEpochRef.current === epoch) {
      activeAbortRef.current = null;
    }
  }, []);

  const isCurrentEpoch = useCallback((epoch) => requestEpochRef.current === epoch, []);

  const clearConversation = useCallback(() => {
    cancelActiveRequest();
    setMessages([]);
    setReferencedPublicationIds([]);
    setReferencedFacultyIds([]);
  }, [cancelActiveRequest]);

  const clearV2Conversation = useCallback(() => {
    cancelActiveRequest();
    setV2Context({ ...EMPTY_V2_CONTEXT });
    setV2Turns([]);
  }, [cancelActiveRequest]);

  const clearAllConversations = useCallback(() => {
    cancelActiveRequest();
    setMessages([]);
    setReferencedPublicationIds([]);
    setReferencedFacultyIds([]);
    setV2Context({ ...EMPTY_V2_CONTEXT });
    setV2Turns([]);
  }, [cancelActiveRequest]);

  // Reset all conversation state & cancel in-flight requests whenever auth identity changes.
  useEffect(() => {
    if (prevUserIdRef.current !== userId) {
      prevUserIdRef.current = userId;
      clearAllConversations();
    }
  }, [userId, clearAllConversations]);

  // Cancel any active fetch on unmount.
  useEffect(() => () => abortActiveRequest(), [abortActiveRequest]);

  const recordTurn = useCallback(
    ({ role, content, publicationIds = [], facultyIds = [], replaceRefs = false }) => {
      if ((role === "user" || role === "assistant") && typeof content === "string") {
        const cleaned = content.replace(/\s+/g, " ").trim().slice(0, MAX_MESSAGE_LENGTH);
        if (cleaned) {
          setMessages((prev) => [...prev, { role, content: cleaned }].slice(-MAX_RECENT_MESSAGES));
        }
      }
      if (replaceRefs) {
        setReferencedPublicationIds(trimUniqueIds(publicationIds));
        setReferencedFacultyIds(trimUniqueIds(facultyIds));
      } else {
        if (publicationIds.length > 0) {
          setReferencedPublicationIds((prev) => trimUniqueIds([...prev, ...publicationIds]));
        }
        if (facultyIds.length > 0) {
          setReferencedFacultyIds((prev) => trimUniqueIds([...prev, ...facultyIds]));
        }
      }
    },
    []
  );

  const recordV2Turn = useCallback((turn, nextContext) => {
    setV2Turns((prev) => [...prev, turn]);
    if (nextContext !== undefined && nextContext !== null) {
      setV2Context(sanitizeConversationContext(nextContext));
    }
  }, []);

  const conversationPayload = useMemo(
    () => ({
      recent_messages: messages,
      referenced_publication_ids: referencedPublicationIds,
      referenced_faculty_ids: referencedFacultyIds,
    }),
    [messages, referencedPublicationIds, referencedFacultyIds]
  );

  return (
    <AssistantContext.Provider
      value={{
        // Legacy v1
        messages,
        referencedPublicationIds,
        referencedFacultyIds,
        conversationPayload,
        recordTurn,
        clearConversation,
        // v2 (Beta)
        v2Context,
        v2Turns,
        recordV2Turn,
        clearV2Conversation,
        clearAllConversations,
        // Race-safety helpers
        beginRequest,
        cancelActiveRequest,
        finishRequest,
        isCurrentEpoch,
        abortActiveRequest,
      }}
    >
      {children}
    </AssistantContext.Provider>
  );
}

export function useAssistantContext() {
  const ctx = useContext(AssistantContext);
  if (!ctx) {
    throw new Error("useAssistantContext must be used inside an AssistantProvider");
  }
  return ctx;
}
