export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  import.meta.env.VITE_API_URL ||
  "http://localhost:8000/api/v1";

const ACCESS_KEY = "researchlens_access_token";
const REFRESH_KEY = "researchlens_refresh_token";

let refreshPromise = null;
let authFailureHandler = null;

export function setAuthFailureHandler(handler) {
  authFailureHandler = handler;
}

export function getAccessToken() {
  return localStorage.getItem(ACCESS_KEY);
}

export function getRefreshToken() {
  return localStorage.getItem(REFRESH_KEY);
}

export function setTokens({ access, refresh }) {
  if (access) localStorage.setItem(ACCESS_KEY, access);
  if (refresh) localStorage.setItem(REFRESH_KEY, refresh);
}

export function clearTokens() {
  localStorage.removeItem(ACCESS_KEY);
  localStorage.removeItem(REFRESH_KEY);
}

export class ApiError extends Error {
  constructor(message, status, data = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
  }
}

export function formatApiError(err, fallback = "An unexpected error occurred.") {
  if (!err) return fallback;
  const data = err.data;
  if (typeof data === "string" && data.trim()) return data;
  if (data && typeof data === "object") {
    if (typeof data.detail === "string") return data.detail;
    const parts = [];
    for (const [key, val] of Object.entries(data)) {
      if (Array.isArray(val)) {
        parts.push(`${key}: ${val.join(", ")}`);
      } else if (typeof val === "string") {
        parts.push(`${key}: ${val}`);
      } else if (val && typeof val === "object") {
        parts.push(`${key}: ${JSON.stringify(val)}`);
      }
    }
    if (parts.length > 0) return parts.join(" | ");
  }
  return err.message || fallback;
}

async function performRefresh() {
  const refresh = getRefreshToken();
  if (!refresh) {
    clearTokens();
    if (authFailureHandler) authFailureHandler();
    throw new ApiError("Session expired. Please log in again.", 401);
  }

  const response = await fetch(`${API_BASE_URL}/auth/refresh/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh }),
  });

  if (!response.ok) {
    let errData = null;
    try {
      const errText = await response.text();
      if (errText) {
        try {
          errData = JSON.parse(errText);
        } catch {
          errData = errText;
        }
      }
    } catch {
      errData = null;
    }

    // Only clear stored tokens and log out on auth rejection (400/401/403).
    // Preserve tokens on rate-limit (429) and transient server errors (5xx).
    if (response.status === 400 || response.status === 401 || response.status === 403) {
      clearTokens();
      if (authFailureHandler) authFailureHandler();
      throw new ApiError("Session expired. Please log in again.", 401, errData);
    }

    const err = new ApiError(
      response.status === 429
        ? "Too many requests. Please wait a moment and retry."
        : `Token refresh temporarily unavailable (${response.status}).`,
      response.status,
      errData
    );
    err.message = formatApiError(err, err.message);
    throw err;
  }

  const data = await response.json();
  setTokens({ access: data.access, refresh: data.refresh });
  return data.access;
}

async function getValidRefreshedToken() {
  if (!refreshPromise) {
    refreshPromise = performRefresh().finally(() => {
      refreshPromise = null;
    });
  }
  return refreshPromise;
}

export async function apiRequest(
  path,
  { method = "GET", body = null, auth = false, signal = undefined, _retry = false } = {}
) {
  const headers = { Accept: "application/json" };
  if (body !== null) {
    headers["Content-Type"] = "application/json";
  }

  if (auth) {
    const token = getAccessToken();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers,
    signal,
    body: body !== null ? JSON.stringify(body) : undefined,
  });

  if (response.status === 401 && auth && !_retry && getRefreshToken()) {
    await getValidRefreshedToken();
    return apiRequest(path, { method, body, auth, signal, _retry: true });
  }

  let data = null;
  const text = await response.text();
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!response.ok) {
    const err = new ApiError(
      `Request failed (${response.status})`,
      response.status,
      data
    );
    err.message = formatApiError(err, `Request failed (${response.status})`);
    throw err;
  }

  return data;
}

function extractFilenameFromDisposition(headerValue, fallback = "export.csv") {
  if (!headerValue || typeof headerValue !== "string") return fallback;
  const utf8Match = headerValue.match(/filename\*\s*=\s*UTF-8''([^;]+)/i);
  if (utf8Match && utf8Match[1]) {
    try {
      return decodeURIComponent(utf8Match[1].trim().replace(/^["']|["']$/g, "")) || fallback;
    } catch {
      return utf8Match[1].trim().replace(/^["']|["']$/g, "") || fallback;
    }
  }
  const basicMatch = headerValue.match(/filename\s*=\s*("?)([^";]+)\1/i);
  if (basicMatch && basicMatch[2]) {
    return basicMatch[2].trim() || fallback;
  }
  return fallback;
}

export async function apiDownloadBlob(
  path,
  { auth = true, signal = undefined, fallbackFilename = "export.csv", _retry = false } = {}
) {
  const headers = { Accept: "text/csv, application/json" };
  if (auth) {
    const token = getAccessToken();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: "GET",
    headers,
    signal,
  });

  if (response.status === 401 && auth && !_retry && getRefreshToken()) {
    await getValidRefreshedToken();
    return apiDownloadBlob(path, { auth, signal, fallbackFilename, _retry: true });
  }

  if (!response.ok) {
    let data = null;
    const text = await response.text();
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }
    const err = new ApiError(
      `Download failed (${response.status})`,
      response.status,
      data
    );
    err.message = formatApiError(err, `Download failed (${response.status})`);
    throw err;
  }

  const blob = await response.blob();
  const filename = extractFilenameFromDisposition(
    response.headers.get("Content-Disposition"),
    fallbackFilename
  );
  return { blob, filename };
}

function toQueryString(params = {}) {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && String(value).trim() !== "") {
      search.set(key, String(value).trim());
    }
  }
  const str = search.toString();
  return str ? `?${str}` : "";
}

export async function fetchBackendHealth() {
  return apiRequest("/health/");
}

export const authApi = {
  login: (email, password) =>
    apiRequest("/auth/login/", { method: "POST", body: { email, password } }),
  me: () => apiRequest("/auth/me/", { auth: true }),
  requestPasswordReset: (email) =>
    apiRequest("/auth/password-reset/request/", { method: "POST", body: { email } }),
  validatePasswordReset: (uid, token) =>
    apiRequest("/auth/password-reset/validate/", { method: "POST", body: { uid, token } }),
  confirmPasswordReset: ({ uid, token, new_password, confirm_password }) =>
    apiRequest("/auth/password-reset/confirm/", {
      method: "POST",
      body: { uid, token, new_password, confirm_password },
    }),
};

export const departmentsApi = {
  listPublic: (params = {}) => apiRequest(`/departments/${toQueryString(params)}`),
  listAllPublic: async () => {
    const collected = [];
    let page = 1;
    while (true) {
      const res = await apiRequest(`/departments/${toQueryString({ page })}`);
      const items = res?.results || [];
      collected.push(...items);
      if (!res?.next) break;
      page += 1;
    }
    return collected;
  },
  listAdmin: (params = {}) =>
    apiRequest(`/departments/${toQueryString(params)}`, { auth: true }),
  create: (payload) =>
    apiRequest("/departments/", { method: "POST", body: payload, auth: true }),
  update: (id, payload) =>
    apiRequest(`/departments/${id}/`, { method: "PATCH", body: payload, auth: true }),
  activate: (id) =>
    apiRequest(`/departments/${id}/activate/`, { method: "POST", auth: true }),
  deactivate: (id) =>
    apiRequest(`/departments/${id}/deactivate/`, { method: "POST", auth: true }),
};

export const facultyApi = {
  listPublic: (params = {}) => apiRequest(`/faculty/${toQueryString(params)}`),
  getPublicDetail: (id) => apiRequest(`/faculty/${id}/`),
  getPublicPublications: (id, params = {}) =>
    apiRequest(`/faculty/${id}/publications/${toQueryString(params)}`),
  getMe: () => apiRequest("/faculty/me/", { auth: true }),
  updateMe: (payload) =>
    apiRequest("/faculty/me/", { method: "PATCH", body: payload, auth: true }),
  getMyPublications: (params = {}) =>
    apiRequest(`/faculty/me/publications/${toQueryString(params)}`, { auth: true }),
  getMyPublicationDetail: (publicationId) =>
    apiRequest(`/faculty/me/publications/${publicationId}/`, { auth: true }),
  verifyIdentifier: (payload) =>
    apiRequest("/faculty/me/identifiers/verify/", { method: "POST", body: payload, auth: true }),
};

export const publicationsApi = {
  listPublic: (params = {}) => apiRequest(`/publications/${toQueryString(params)}`),
  getPublicDetail: (id) => apiRequest(`/publications/${id}/`),
  listAdmin: (params = {}) => apiRequest(`/publications/admin/${toQueryString(params)}`, { auth: true }),
  getAdminDetail: (id) => apiRequest(`/publications/admin/${id}/`, { auth: true }),
  updateAdminMetadata: (id, payload) =>
    apiRequest(`/publications/admin/${id}/`, { method: "PATCH", body: payload, auth: true }),
  adminAddAuthor: (pubId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/add/`, { method: "POST", body: payload, auth: true }),
  adminEditAuthorName: (pubId, authorId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/`, { method: "PATCH", body: payload, auth: true }),
  adminDeleteAuthor: (pubId, authorId) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/`, { method: "DELETE", auth: true }),
  adminReorderAuthors: (pubId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/reorder/`, { method: "POST", body: payload, auth: true }),
  adminAssignAuthor: (pubId, authorId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/assign/`, { method: "POST", body: payload, auth: true }),
  adminReleaseAuthor: (pubId, authorId) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/release/`, { method: "POST", auth: true }),
  adminReassignAuthor: (pubId, authorId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/reassign/`, { method: "POST", body: payload, auth: true }),
  adminSwapAuthors: (pubId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/swap/`, { method: "POST", body: payload, auth: true }),
  adminUpdateAuthorStatus: (pubId, authorId, payload) =>
    apiRequest(`/publications/admin/${pubId}/authors/${authorId}/status/`, { method: "POST", body: payload, auth: true }),
  updateMetadata: (id, payload) =>
    apiRequest(`/publications/${id}/`, { method: "PATCH", body: payload, auth: true }),
  enrichMissingMetadata: (id, payload = {}) =>
    apiRequest(`/publications/${id}/enrich-missing/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  approveAssociation: (id) =>
    apiRequest(`/publications/${id}/association/approve/`, { method: "POST", auth: true }),
  rejectAssociation: (id) =>
    apiRequest(`/publications/${id}/association/reject/`, { method: "POST", auth: true }),
  unclaimAssociation: (id) =>
    apiRequest(`/publications/${id}/association/unclaim/`, { method: "POST", auth: true }),
  getMyDismissed: (params = {}) =>
    apiRequest(`/publications/my-dismissed/${toQueryString(params)}`, { auth: true }),
  readdDismissedAssociation: (id, payload = {}) =>
    apiRequest(`/publications/${id}/association/re-add/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  removeAssociation: (id) =>
    apiRequest(`/publications/${id}/association/remove/`, { method: "POST", auth: true }),
  restoreAssociation: (id) =>
    apiRequest(`/publications/${id}/association/restore/`, { method: "POST", auth: true }),
  correctAuthorPosition: (id, payload) =>
    apiRequest(`/publications/${id}/association/correct-position/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  enrichmentSearch: (payload) =>
    apiRequest("/publications/enrichment/search/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
  previewDuplicates: (payload) =>
    apiRequest("/publications/duplicates/preview/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
  manualSubmit: (payload) =>
    apiRequest("/publications/manual-submit/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
  merge: (payload) =>
    apiRequest("/publications/merge/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
  extractTopics: (payload) =>
    apiRequest("/publications/extract-topics/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
};

export const discoveryApi = {
  preview: (payload) =>
    apiRequest("/discovery/preview/", { method: "POST", body: payload, auth: true }),
  enrich: (payload) =>
    apiRequest("/discovery/enrich/", { method: "POST", body: payload, auth: true }),
  enrichRetry: (payload) =>
    apiRequest("/discovery/enrich/retry/", { method: "POST", body: payload, auth: true }),
  coverage: (payload) =>
    apiRequest("/discovery/coverage/", { method: "POST", body: payload, auth: true }),
  importRecords: (payload) =>
    apiRequest("/discovery/import/", { method: "POST", body: payload, auth: true }),
  facultyWorksPreview: (payload = {}) =>
    apiRequest("/discovery/faculty-works/", { method: "POST", body: payload, auth: true }),
  facultyWorksImport: (payload) =>
    apiRequest("/discovery/faculty-works/import/", { method: "POST", body: payload, auth: true }),
};

export const adminFacultyApi = {
  list: (params = {}) =>
    apiRequest(`/admin/faculty/${toQueryString(params)}`, { auth: true }),
  onboard: (payload) =>
    apiRequest("/admin/faculty/", { method: "POST", body: payload, auth: true }),
  update: (id, payload) =>
    apiRequest(`/admin/faculty/${id}/`, { method: "PATCH", body: payload, auth: true }),
  deactivate: (id) =>
    apiRequest(`/admin/faculty/${id}/deactivate/`, { method: "POST", auth: true }),
  reactivate: (id) =>
    apiRequest(`/admin/faculty/${id}/reactivate/`, { method: "POST", auth: true }),
  verifyIdentifier: (id, payload) =>
    apiRequest(`/admin/faculty/${id}/verify-identifier/`, { method: "POST", body: payload, auth: true }),
  discoverIdentifiers: (id, payload = {}) =>
    apiRequest(`/admin/faculty/${id}/discover-identifiers/`, { method: "POST", body: payload, auth: true }),
  discoverWorks: (id) =>
    apiRequest(`/admin/faculty/${id}/discover-works/`, { method: "POST", auth: true }),
};

export const duplicateDecisionsApi = {
  list: (params = {}) =>
    apiRequest(`/publications/duplicate-decisions/${toQueryString(params)}`, { auth: true }),
  myList: (params = {}) =>
    apiRequest(`/publications/duplicate-decisions/my/${toQueryString(params)}`, { auth: true }),
  getDetail: (id) =>
    apiRequest(`/publications/duplicate-decisions/${id}/`, { auth: true }),
  confirmDistinct: (id, payload) =>
    apiRequest(`/publications/duplicate-decisions/${id}/confirm-distinct/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  defer: (id, payload) =>
    apiRequest(`/publications/duplicate-decisions/${id}/defer/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  reopen: (id, payload) =>
    apiRequest(`/publications/duplicate-decisions/${id}/reopen/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  confirmDuplicate: (id, payload) =>
    apiRequest(`/publications/duplicate-decisions/${id}/confirm-duplicate/`, {
      method: "POST",
      body: payload,
      auth: true,
    }),
  scan: (payload = {}) =>
    apiRequest("/publications/duplicate-decisions/scan/", {
      method: "POST",
      body: payload,
      auth: true,
    }),
};

export const assistantApi = {
  plan: (payload, { signal } = {}) =>
    apiRequest("/assistant/plan/", { method: "POST", body: payload, signal }),
  ask: (payload, { signal } = {}) =>
    apiRequest("/assistant/ask/", { method: "POST", body: payload, signal }),
};

export const assistantV2Api = {
  plan: (payload, { signal } = {}) =>
    apiRequest("/assistant/v2/plan/", { method: "POST", body: payload, signal }),
  ask: (payload, { signal } = {}) =>
    apiRequest("/assistant/v2/ask/", { method: "POST", body: payload, signal }),
};

export const analyticsApi = {
  getSummary: (params = {}, { signal } = {}) =>
    apiRequest(`/publications/analytics/${toQueryString(params)}`, { auth: true, signal }),
  listPublications: (params = {}, { signal } = {}) =>
    apiRequest(`/publications/analytics/publications/${toQueryString(params)}`, {
      auth: true,
      signal,
    }),
  exportCsv: (table, params = {}, { signal } = {}) =>
    apiDownloadBlob(
      `/publications/analytics/export/${toQueryString({ ...params, table })}`,
      {
        auth: true,
        signal,
        fallbackFilename: `researchlens-analytics-${table}.csv`,
      }
    ),
};
