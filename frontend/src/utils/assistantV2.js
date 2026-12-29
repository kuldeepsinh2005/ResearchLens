/**
 * Pure, unit-testable QA-5 helpers for ResearchLens Assistant v2 (Beta).
 *
 * Security invariants:
 * - Zero persistent browser storage usage.
 * - Strict UUID validation before constructing internal routes.
 * - Strict URL scheme validation (`http:` / `https:` only, no credentials).
 * - Allowlisted conversation context clamping matching QA-4 backend limits.
 * - `is_ambiguous_faculty_match` is ALWAYS checked before `EXTERNAL_AUTHOR`.
 */

export const V2_MAX_RECENT_MESSAGES = 6;
export const V2_MAX_MESSAGE_CHARS = 500;
export const V2_MAX_REFERENCED_IDS = 10;
export const V2_MAX_SUMMARY_CHARS = 300;

const UUID_RE = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;
const INTERNAL_ROUTE_RE = /^\/(publications|faculty)\/([0-9a-fA-F-]{36})$/;
const INLINE_TAG_RE = /\[([PFDA]\d+)\]/g;

export const EMPTY_V2_CONTEXT = Object.freeze({
  recent_messages: [],
  referenced_publication_ids: [],
  referenced_faculty_ids: [],
  referenced_department_ids: [],
  last_interpreted_summary: null,
});

export function isValidUuid(value) {
  return typeof value === "string" && UUID_RE.test(value.trim());
}

export function getSafeExternalUrl(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 1000) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (!parsed.hostname) return null;
    if (parsed.username || parsed.password) return null;
    return parsed.href;
  } catch {
    return null;
  }
}

export function getSafeInternalPath(rawPath) {
  if (typeof rawPath !== "string") return null;
  const match = rawPath.trim().match(INTERNAL_ROUTE_RE);
  if (!match) return null;
  const [, section, id] = match;
  if (!isValidUuid(id)) return null;
  return `/${section}/${id}`;
}

function clampUuidList(rawList) {
  if (!Array.isArray(rawList)) return [];
  const seen = new Set();
  const out = [];
  for (const item of rawList) {
    if (!isValidUuid(item)) continue;
    const norm = item.trim();
    if (seen.has(norm)) continue;
    seen.add(norm);
    out.push(norm);
    if (out.length >= V2_MAX_REFERENCED_IDS) break;
  }
  return out;
}

export function sanitizeConversationContext(raw) {
  if (!raw || typeof raw !== "object") {
    return {
      recent_messages: [],
      referenced_publication_ids: [],
      referenced_faculty_ids: [],
      referenced_department_ids: [],
      last_interpreted_summary: null,
    };
  }
  const recent = [];
  if (Array.isArray(raw.recent_messages)) {
    for (const msg of raw.recent_messages) {
      if (!msg || typeof msg !== "object") continue;
      if (msg.role !== "user" && msg.role !== "assistant") continue;
      if (typeof msg.content !== "string") continue;
      const cleaned = msg.content.trim().slice(0, V2_MAX_MESSAGE_CHARS);
      if (!cleaned) continue;
      recent.push({ role: msg.role, content: cleaned });
    }
  }
  const summary =
    typeof raw.last_interpreted_summary === "string" && raw.last_interpreted_summary.trim()
      ? raw.last_interpreted_summary.trim().slice(0, V2_MAX_SUMMARY_CHARS)
      : null;

  return {
    recent_messages: recent.slice(-V2_MAX_RECENT_MESSAGES),
    referenced_publication_ids: clampUuidList(raw.referenced_publication_ids),
    referenced_faculty_ids: clampUuidList(raw.referenced_faculty_ids),
    referenced_department_ids: clampUuidList(raw.referenced_department_ids),
    last_interpreted_summary: summary,
  };
}

export function shouldOfferLegacyFallback(responseOrError) {
  if (!responseOrError || typeof responseOrError !== "object") return false;
  const httpStatus = responseOrError.httpStatus ?? responseOrError.statusCode ?? null;
  const data = responseOrError.data && typeof responseOrError.data === "object"
    ? responseOrError.data
    : responseOrError;
  if (httpStatus === 503 || responseOrError.status === 503) return true;
  if (data.status === "service_unavailable") return true;
  return data.error_code === "planning_failed" || data.error_code === "service_unavailable";
}

export function getDomainStateLabel(domainState) {
  if (!domainState || typeof domainState !== "string") return null;
  const labels = {
    IN_DOMAIN_ANSWERABLE: "Answerable",
    IN_DOMAIN_UNAVAILABLE_DATA: "Data unavailable",
    IN_DOMAIN_RESTRICTED_NON_PUBLIC: "Restricted (non-public)",
    IN_DOMAIN_RESTRICTED_SENSITIVE: "Restricted (sensitive)",
    OUT_OF_DOMAIN: "Out of domain",
  };
  return labels[domainState] || domainState.replaceAll("_", " ");
}

export function formatMetricValue(value) {
  if (value === null || value === undefined || value === "") return "N/A";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (Array.isArray(value)) return value.length === 0 ? "None" : value.join(", ");
  if (typeof value === "object") {
    const entries = Object.entries(value).slice(0, 5);
    return entries.map(([k, v]) => `${k}: ${formatMetricValue(v)}`).join(" · ");
  }
  return String(value);
}

/**
 * Determine honest author identity badge.
 * `is_ambiguous_faculty_match` is ALWAYS checked BEFORE `EXTERNAL_AUTHOR`.
 */
export function getAuthorBadge(row) {
  if (!row || typeof row !== "object") return null;
  if (row.is_ambiguous_faculty_match) {
    return {
      label: "Ambiguous DDU match (unconfirmed)",
      tone: "amber",
    };
  }
  if (row.is_ambiguous_external) {
    return {
      label: "Ambiguous external author",
      tone: "amber",
    };
  }
  if (row.match_kind === "raw_name_match") {
    return {
      label: "Raw name match (unverified)",
      tone: "amber",
    };
  }
  if (row.author_type === "EXTERNAL_AUTHOR") {
    return {
      label: "External author",
      tone: "slate",
    };
  }
  if (row.author_type === "DDU_FACULTY") {
    return {
      label: row.match_kind === "approved_linked" ? "Approved DDU faculty" : "DDU faculty",
      tone: "emerald",
    };
  }
  return null;
}

export function formatExplainRow(row) {
  if (!row || typeof row !== "object") {
    return { target: "explanation", summary: "Explanation unavailable.", details: [] };
  }
  const target = String(row.explain_target || "interpretation");
  const summary =
    typeof row.summary === "string" && row.summary.trim()
      ? row.summary.trim()
      : `Explanation (${target}).`;
  const details = Array.isArray(row.details)
    ? row.details.map((d) => String(d))
    : [];
  return { target, summary, details };
}

const HIDDEN_TABLE_KEYS = new Set([
  "id",
  "Publication.id",
  "FacultyProfile.id",
  "Department.id",
  "PublicationAuthor.id",
  "PublicationAuthor.publication_id",
  "PublicationAuthor.faculty_id",
  "faculty_id",
  "source_faculty_id",
  "via_faculty_id",
  "shared_publication_ids",
  "approved_publication_ids",
  "entity_name",
  "identity_status",
  "is_ambiguous_faculty_match",
  "is_ambiguous_external",
  "FacultyProfile.department_id",
  "department_id",
]);

function humanizeColumn(key) {
  const bare = key.includes(".") ? key.split(".")[1] : key;
  return bare.replaceAll("_", " ").replace(/\b\w/g, (ch) => ch.toUpperCase());
}

export function extractTableSpec(evidence) {
  const items = Array.isArray(evidence?.items) ? evidence.items : [];
  if (items.length === 0 || evidence?.is_explain_result) {
    return { columns: [], rows: [] };
  }
  const colOrder = [];
  const seen = new Set();
  for (const row of items) {
    if (!row || typeof row !== "object") continue;
    for (const key of Object.keys(row)) {
      if (HIDDEN_TABLE_KEYS.has(key) || seen.has(key)) continue;
      seen.add(key);
      colOrder.push(key);
      if (colOrder.length >= 8) break;
    }
    if (colOrder.length >= 8) break;
  }
  return {
    columns: colOrder.map((key) => ({
      key,
      label: key === "citation_tag" ? "Ref" : humanizeColumn(key),
    })),
    rows: items,
  };
}

export function tokenizeInlineCitations(text, citations = []) {
  const safeText = typeof text === "string" ? text : "";
  if (!safeText) return [];
  const map = new Map();
  for (const c of Array.isArray(citations) ? citations : []) {
    if (c && typeof c.tag === "string") map.set(c.tag, c);
  }
  const tokens = [];
  let lastIndex = 0;
  INLINE_TAG_RE.lastIndex = 0;
  let match = INLINE_TAG_RE.exec(safeText);
  while (match !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: "text", value: safeText.slice(lastIndex, match.index) });
    }
    const tag = match[1];
    const entry = map.get(tag) || null;
    if (entry) {
      tokens.push({ type: "citation", value: `[${tag}]`, citation: entry });
    } else {
      tokens.push({ type: "text", value: match[0] });
    }
    lastIndex = match.index + match[0].length;
    match = INLINE_TAG_RE.exec(safeText);
  }
  if (lastIndex < safeText.length) {
    tokens.push({ type: "text", value: safeText.slice(lastIndex) });
  }
  return tokens;
}

export function getClarificationCandidateLabel(cand) {
  if (!cand || typeof cand !== "object") return null;
  const raw =
    cand.display_label ??
    cand["FacultyProfile.full_name"] ??
    cand["Publication.title"] ??
    cand["Department.name"] ??
    cand.name ??
    null;
  if (typeof raw !== "string") return null;
  const cleaned = raw.replace(/\s+/g, " ").trim();
  return cleaned || null;
}

/**
 * Build a concise, intent-preserving fresh follow-up question for a clarification candidate.
 * Avoids unbounded `${question} (${label})` growth and never invents an unsupported API field.
 */
export function buildClarificationFollowUp(originalQuestion, candidate) {
  const label = getClarificationCandidateLabel(candidate);
  if (!label) return null;
  const safeLabel = label.slice(0, 120);
  const rawBase = typeof originalQuestion === "string" ? originalQuestion : "";
  // Strip a prior clarification prefix (handling escaped embedded quotes) so chained selections stay concise.
  const withoutPrefix = rawBase.replace(/^Regarding\s+"(?:\\.|[^"\\]){1,160}":\s*/i, "").trim();
  const cleanBase = withoutPrefix.replace(/\s+/g, " ").trim();
  const quotedLabel = JSON.stringify(safeLabel);
  if (!cleanBase) {
    return `Show details for ${quotedLabel}.`;
  }
  const maxBase = 220;
  let compactBase = cleanBase;
  if (compactBase.length > maxBase) {
    const sliced = compactBase.slice(0, maxBase);
    const lastSpace = sliced.lastIndexOf(" ");
    compactBase = (lastSpace > 80 ? sliced.slice(0, lastSpace) : sliced).trim() + "...";
  }
  return `Regarding ${quotedLabel}: ${compactBase}`.slice(0, V2_MAX_MESSAGE_CHARS);
}

export function getFriendlyHttpError(err) {
  const httpStatus = typeof err?.status === "number" ? err.status : null;
  const data = err?.data && typeof err.data === "object" ? err.data : null;
  const errorCode = data?.error_code || null;
  const warnings = Array.isArray(data?.warnings) ? data.warnings.map(String) : [];
  const domainState = data?.domain_state ?? null;

  if (httpStatus === 400) {
    return {
      httpStatus: 400,
      title: "Invalid request",
      message: warnings[0] || err?.message || "Please check your question and try again.",
      errorCode,
      domainState,
      warnings,
      offerLegacyFallback: false,
    };
  }
  if (httpStatus === 429) {
    return {
      httpStatus: 429,
      title: "Rate limit reached",
      message: "Too many assistant requests in a short period. Please wait a moment and retry.",
      errorCode: errorCode || "rate_limited",
      domainState,
      warnings,
      offerLegacyFallback: false,
    };
  }
  if (httpStatus === 503) {
    return {
      httpStatus: 503,
      title: "Assistant service unavailable",
      message:
        data?.answer ||
        warnings[0] ||
        "The local query planner service is temporarily unavailable. You can retry or try legacy v1.",
      errorCode: errorCode || "service_unavailable",
      domainState,
      warnings,
      offerLegacyFallback: true,
    };
  }
  if (httpStatus !== null) {
    return {
      httpStatus,
      title: `Request failed (HTTP ${httpStatus})`,
      message: warnings[0] || err?.message || "An unexpected server error occurred.",
      errorCode,
      domainState,
      warnings,
      offerLegacyFallback: shouldOfferLegacyFallback({ httpStatus, data }),
    };
  }
  return {
    httpStatus: null,
    title: "Network error",
    message: err?.message || "Could not reach the ResearchLens backend server.",
    errorCode: "network_error",
    domainState: null,
    warnings: [],
    offerLegacyFallback: false,
  };
}
