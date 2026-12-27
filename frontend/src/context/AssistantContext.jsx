import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { useAuth } from "./AuthContext.jsx";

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
 * In-memory, page-session-only conversation context for the ResearchLens assistant.
 *
 * - Never persists to localStorage, sessionStorage, cookies, or the backend database.
 * - Preserved across SPA navigation within the mounted page session.
 * - Automatically cleared on logout, login, or account change.
 * - Naturally reset on full page refresh or closing the tab.
 */
export function AssistantProvider({ children }) {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const prevUserIdRef = useRef(userId);

  const [messages, setMessages] = useState([]);
  const [referencedPublicationIds, setReferencedPublicationIds] = useState([]);
  const [referencedFacultyIds, setReferencedFacultyIds] = useState([]);

  const clearConversation = useCallback(() => {
    setMessages([]);
    setReferencedPublicationIds([]);
    setReferencedFacultyIds([]);
  }, []);

  // Reset conversation whenever authentication identity changes (logout, login, or switch).
  useEffect(() => {
    if (prevUserIdRef.current !== userId) {
      prevUserIdRef.current = userId;
      clearConversation();
    }
  }, [userId, clearConversation]);

  const recordTurn = useCallback(
    ({ role, content, publicationIds = [], facultyIds = [], replaceRefs = false }) => {
      if ((role === "user" || role === "assistant") && typeof content === "string") {
        const cleaned = content.replace(/\s+/g, " ").trim().slice(0, MAX_MESSAGE_LENGTH);
        if (cleaned) {
          setMessages((prev) => [...prev, { role, content: cleaned }].slice(-MAX_RECENT_MESSAGES));
        }
      }
      if (replaceRefs) {
        // Replace with the most recent turn's entities so stale references never override follow-ups.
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
        messages,
        referencedPublicationIds,
        referencedFacultyIds,
        conversationPayload,
        recordTurn,
        clearConversation,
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
