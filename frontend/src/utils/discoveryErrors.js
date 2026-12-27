/**
 * Map backend discovery and submission errors to safe, user-facing alerts.
 *
 * Never exposes raw classification codes, evidence JSON, candidate objects,
 * database UUIDs, or "[object Object]" artifacts to faculty users.
 */

const DUPLICATE_DOI_ALERT = {
  type: "warning",
  title: "Publication already exists",
  message:
    "A publication with this DOI is already present in ResearchLens. You can review your existing publications to check its association.",
};

const INTERNAL_KEY_SET = new Set([
  "classification",
  "evidence",
  "candidates",
  "existing_publication_id",
  "normalized_doi",
  "normalized_title",
  "retry_token",
  "next_retry_at",
  "match_tier",
]);

function isExactDoiDuplicateError(err) {
  const data = err?.data;
  if (data && typeof data === "object") {
    if (data.classification === "EXACT_DOI_MATCH") return true;
    if (data.existing_publication_id && data.doi) return true;
    const doiText = Array.isArray(data.doi)
      ? data.doi.join(" ")
      : typeof data.doi === "string"
      ? data.doi
      : "";
    if (/already exists/i.test(doiText)) return true;
  }
  const msg = String(err?.message || "");
  if (
    msg.includes("EXACT_DOI_MATCH") ||
    /canonical publication with this doi already exists/i.test(msg)
  ) {
    return true;
  }
  return false;
}

function looksTechnical(text) {
  if (!text) return true;
  return (
    text.includes("[object Object]") ||
    text.includes('{"') ||
    text.includes("existing_publication_id") ||
    text.includes("classification:") ||
    text.includes("evidence:") ||
    /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i.test(text)
  );
}

export function formatDiscoveryError(
  err,
  fallbackMessage = "Unable to complete the request. Please try again."
) {
  if (!err) {
    return { type: "error", title: "", message: fallbackMessage };
  }

  // 1. Exact DOI duplicate — message-only, zero linking action, zero technical payload
  if (isExactDoiDuplicateError(err)) {
    return { ...DUPLICATE_DOI_ALERT };
  }

  // 2. Network / unreachable backend
  const rawMsg = String(err.message || "");
  if (
    err.status === 0 ||
    err instanceof TypeError ||
    /failed to fetch|networkerror|network error/i.test(rawMsg)
  ) {
    return {
      type: "error",
      title: "",
      message: "Unable to complete discovery. Please try again.",
    };
  }

  // 3. External source temporarily unavailable or rate-limited
  if (
    err.status === 429 ||
    err.status === 502 ||
    err.status === 503 ||
    err.status === 504
  ) {
    return {
      type: "warning",
      title: "Source temporarily unavailable",
      message: "The publication source is temporarily unavailable. Please try again later.",
    };
  }

  // 4. Clean validation guidance without internal keys or raw JSON
  const data = err.data;
  if (data && typeof data === "object" && err.status === 400) {
    if (typeof data.detail === "string" && !looksTechnical(data.detail)) {
      return { type: "error", title: "", message: data.detail };
    }
    const cleanParts = [];
    for (const [key, val] of Object.entries(data)) {
      if (INTERNAL_KEY_SET.has(key)) continue;
      let text = "";
      if (Array.isArray(val)) {
        text = val.filter((v) => typeof v === "string").join(" ");
      } else if (typeof val === "string") {
        text = val;
      }
      if (text && !looksTechnical(text)) {
        cleanParts.push(text);
      }
    }
    if (cleanParts.length > 0) {
      return { type: "error", title: "", message: cleanParts.join(" ") };
    }
  }

  // 5. Unexpected server/unknown error
  if (err.status >= 500 || looksTechnical(rawMsg)) {
    return { type: "error", title: "", message: fallbackMessage };
  }

  return { type: "error", title: "", message: rawMsg || fallbackMessage };
}
