import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  V2_MAX_MESSAGE_CHARS,
  V2_MAX_RECENT_MESSAGES,
  V2_MAX_REFERENCED_IDS,
  V2_MAX_SUMMARY_CHARS,
  extractTableSpec,
  formatExplainRow,
  formatMetricValue,
  getAuthorBadge,
  getDomainStateLabel,
  getFriendlyHttpError,
  getSafeExternalUrl,
  getSafeInternalPath,
  isValidUuid,
  sanitizeConversationContext,
  shouldOfferLegacyFallback,
  tokenizeInlineCitations,
} from "../src/utils/assistantV2.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VALID_UUID_1 = "11111111-1111-4111-8111-111111111111";
const VALID_UUID_2 = "22222222-2222-4222-8222-222222222222";

test("UUID and URL safety helpers enforce strict allowlists", () => {
  assert.equal(isValidUuid(VALID_UUID_1), true);
  assert.equal(isValidUuid("not-a-uuid"), false);
  assert.equal(getSafeInternalPath(`/publications/${VALID_UUID_1}`), `/publications/${VALID_UUID_1}`);
  assert.equal(getSafeInternalPath(`/faculty/${VALID_UUID_2}`), `/faculty/${VALID_UUID_2}`);
  assert.equal(getSafeInternalPath("/publications/../../admin"), null);
  assert.equal(getSafeInternalPath("/admin/11111111-1111-4111-8111-111111111111"), null);

  assert.equal(getSafeExternalUrl("https://doi.org/10.1000/abc"), "https://doi.org/10.1000/abc");
  assert.equal(getSafeExternalUrl("http://example.edu/paper"), "http://example.edu/paper");
  assert.equal(getSafeExternalUrl("javascript:alert(1)"), null);
  assert.equal(getSafeExternalUrl("data:text/html,hi"), null);
  assert.equal(getSafeExternalUrl("ftp://example.org/x"), null);
  assert.equal(getSafeExternalUrl("https://user:pass@example.org/x"), null);
});

test("sanitizeConversationContext strips unknown keys, caller_scope, invalid UUIDs and clamps sizes", () => {
  const manyIds = Array.from({ length: 15 }, (_, i) =>
    `${String(i).padStart(8, "0")}-1111-4111-8111-111111111111`
  );
  const raw = {
    caller_scope: { mode: "ADMIN" },
    extra: "evil",
    recent_messages: Array.from({ length: 10 }, (_, i) => ({
      role: i % 2 === 0 ? "user" : "assistant",
      content: "x".repeat(V2_MAX_MESSAGE_CHARS + 50),
    })),
    referenced_publication_ids: ["bad-id", VALID_UUID_1, VALID_UUID_1, ...manyIds],
    referenced_faculty_ids: [VALID_UUID_2],
    referenced_department_ids: [],
    last_interpreted_summary: "s".repeat(V2_MAX_SUMMARY_CHARS + 40),
  };
  const clean = sanitizeConversationContext(raw);
  assert.equal("caller_scope" in clean, false);
  assert.equal("extra" in clean, false);
  assert.equal(clean.recent_messages.length, V2_MAX_RECENT_MESSAGES);
  assert.equal(clean.recent_messages[0].content.length, V2_MAX_MESSAGE_CHARS);
  assert.equal(clean.referenced_publication_ids.length, V2_MAX_REFERENCED_IDS);
  assert.equal(clean.referenced_publication_ids[0], VALID_UUID_1);
  assert.equal(clean.last_interpreted_summary.length, V2_MAX_SUMMARY_CHARS);
});

test("getAuthorBadge checks is_ambiguous_faculty_match strictly BEFORE EXTERNAL_AUTHOR", () => {
  const amb = getAuthorBadge({
    is_ambiguous_faculty_match: true,
    author_type: "EXTERNAL_AUTHOR",
  });
  assert.equal(amb.label, "Ambiguous DDU match (unconfirmed)");
  assert.equal(amb.tone, "amber");

  const ext = getAuthorBadge({ author_type: "EXTERNAL_AUTHOR" });
  assert.equal(ext.label, "External author");

  const raw = getAuthorBadge({ match_kind: "raw_name_match" });
  assert.equal(raw.label, "Raw name match (unverified)");
});

test("generic tables, EXPLAIN_RESULT, null metrics, inline citations, and domain_state=null", () => {
  assert.equal(formatMetricValue(null), "N/A");
  assert.equal(formatMetricValue(undefined), "N/A");
  assert.equal(getDomainStateLabel(null), null);
  assert.equal(getDomainStateLabel("IN_DOMAIN_UNAVAILABLE_DATA"), "Data unavailable");

  const ex = formatExplainRow({
    explain_target: "visibility",
    summary: "Public rules only",
    details: ["Rule 1"],
  });
  assert.equal(ex.target, "visibility");
  assert.equal(ex.details.length, 1);

  const tbl = extractTableSpec({
    is_explain_result: false,
    items: [
      {
        citation_tag: "P1",
        "Publication.id": VALID_UUID_1,
        "Publication.title": "Verified Paper",
        "Publication.publication_year": 2025,
      },
    ],
  });
  assert.equal(tbl.columns.some((c) => c.key === "Publication.id"), false);
  assert.equal(tbl.columns[0].label, "Ref");

  const tokens = tokenizeInlineCitations("See [P1] and [P99].", [
    { tag: "P1", entity_name: "Publication", label: "Verified Paper", internal_path: `/publications/${VALID_UUID_1}` },
  ]);
  assert.equal(tokens.filter((t) => t.type === "citation").length, 1);
  assert.equal(tokens.find((t) => t.type === "citation").value, "[P1]");
});

test("HTTP 400/429/503 errors and legacy v1 fallback eligibility", () => {
  assert.equal(shouldOfferLegacyFallback({ error_code: "planning_failed" }), true);
  assert.equal(shouldOfferLegacyFallback({ status: "service_unavailable" }), true);
  assert.equal(shouldOfferLegacyFallback({ status: "ok" }), false);

  const e400 = getFriendlyHttpError({ status: 400, data: { warnings: ["Bad input"] } });
  assert.equal(e400.httpStatus, 400);
  assert.equal(e400.offerLegacyFallback, false);

  const e429 = getFriendlyHttpError({ status: 429, data: {} });
  assert.equal(e429.httpStatus, 429);
  assert.equal(e429.errorCode, "rate_limited");

  const e503 = getFriendlyHttpError({ status: 503, data: { domain_state: null, warnings: ["Ollama down"] } });
  assert.equal(e503.httpStatus, 503);
  assert.equal(e503.domainState, null);
  assert.equal(e503.offerLegacyFallback, true);
});

test("static safety checks: zero persistent storage, zero dangerouslySetInnerHTML, AbortController + epoch + Beta/v1 UI", () => {
  const srcRoot = path.resolve(__dirname, "../src");
  const files = [
    "utils/assistantV2.js",
    "context/AssistantContext.jsx",
    "components/assistant/AssistantV2ResponseCard.jsx",
    "pages/AssistantPage.jsx",
  ];
  for (const rel of files) {
    const content = fs.readFileSync(path.join(srcRoot, rel), "utf8");
    assert.equal(/localStorage|sessionStorage/.test(content), false, `${rel} must not use browser storage`);
    assert.equal(content.includes("dangerouslySetInnerHTML"), false, `${rel} must not use dangerouslySetInnerHTML`);
  }
  const ctxSrc = fs.readFileSync(path.join(srcRoot, "context/AssistantContext.jsx"), "utf8");
  assert.equal(ctxSrc.includes("AbortController"), true);
  assert.equal(ctxSrc.includes("requestEpochRef"), true);

  const pageSrc = fs.readFileSync(path.join(srcRoot, "pages/AssistantPage.jsx"), "utf8");
  assert.equal(pageSrc.includes("v2 (Beta)"), true);
  assert.equal(pageSrc.includes("Try legacy v1"), true);
});
