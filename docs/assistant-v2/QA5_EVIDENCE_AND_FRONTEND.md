# ResearchLens Q&A v2 — QA-5: Evidence, Verification and Frontend

> **Milestone:** QA-5 (Evidence Builder, Answer Generator, Answer Verifier, Additive API, Generic React Frontend)  
> **Baseline:** `4ee63e0` (`QA-4 Correctness III`)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md` (unchanged)  
> **Migrations / Schema Changes:** None

---

## 1. Backend Modules (`core-backend/assistant/`)

| Module | Responsibility |
|---|---|
| `evidence_builder.py` | Converts QA-4 `/ask/` body & QA-3 typed results into a bounded, redacted `EvidenceBundle` (`MAX_EVIDENCE_CHARS = 10000` compact UTF-8 JSON), mints opaque non-colliding citation tags (`[P1..]`, `[F1..]`, `[D1..]`, `[A1..]`), validates external URLs (`http`/`https`, non-empty host, no embedded credentials), formats `EXPLAIN_RESULT` rows cleanly, keeps suggestions excluded, and aggregates flags across `warnings`, `provenance.notes`, and `data.completeness`/rows. |
| `answer_verifier.py` | Deterministic zero-LLM two-tier verifier (`verified`, `partially_verified`, `fallback_deterministic`, `not_applicable`) with masked tags & quoted titles, per-segment claim-to-evidence numeric & entity association, negation-aware checks, and generic deterministic fallback synthesis covering every QA-4 status and QA-3 result type. |
| `answer_generator.py` | Deadline-aware synthesizer using separate `ANSWER_JSON_SCHEMA` (`segments`, `limitations_note`), `OLLAMA_ANSWER_MODEL`, `ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS` (default `25.0`), `num_predict=512`, `num_ctx=4096`, `temperature=0`, `follow_redirects=False`, and untrusted-data framing in the user JSON message. |
| `ollama_client.py` | Extracted backward-compatible `call_ollama_chat_json(...)` helper; `call_ollama_planner()` and `call_ollama_planner_with_usage()` keep identical signatures and contracts. |
| `agent.py` | Attaches internal `_deadline_monotonic` outside `body` so QA-5 synthesis shares QA-4's single `OVERALL_REQUEST_TIMEOUT_S = 55.0` clock. |
| `views.py` | Runs QA-5 strictly inside `AssistantV2AskView.post()` (never in `AssistantV2PlanView`) adding 5 additive keys: `answer`, `citations`, `evidence`, `verification_status`, `verification_issues`. |

## 2. QA-3 / QA-4 Contract Flags Audited (All Present)

- **Relationship/author:** `is_ambiguous_faculty_match` (checked **before** `author_type="EXTERNAL_AUTHOR"` in evidence builder, verifier, and frontend), `is_ambiguous_external`, `faculty_id=None` redaction, `raw_name_match`, `raw_count`, `approved_count`, `author_type`, `hop_distance`, `via_faculty_id`.
- **Completeness/scan:** `scan_incomplete`, `total_count_is_lower_bound`, `intermediate_partner_budget_exceeded`, `shared_pub_ids_capped`, `hop2_skipped_incomplete_hop1_exclusion`, `threshold_uncalibrated`.
- **Retrieval:** `PARTIAL_LEXICAL`, `relaxed_or_fallback_used`, `sources`, row-level `match_quality`, `completeness["publication_date"]`, `missing_research_interests`.
- **Analytics/domain:** `None` aggregates (`N/A`, never `0`), divide-by-zero, `ComparisonResult` (`side_by_side` and signed modes), `RANK` shortfalls/ties, `EXPLAIN_RESULT` rows, `domain_state: null` on `503` and unvalidated `planning_failed`.

## 3. Additive `/api/v1/assistant/v2/ask/` Response Contract

Retains all 14 QA-4 keys unchanged and adds:
- `answer` (`str`)
- `citations` (`list[dict]`: `tag`, `entity_name`, `record_id`, `label`, `internal_path`, `external_urls`)
- `evidence` (`dict`, bounded to `MAX_EVIDENCE_CHARS = 10000`)
- `verification_status` (`"verified" | "partially_verified" | "fallback_deterministic" | "not_applicable"`)
- `verification_issues` (`list[dict]`: `code`, `severity`, `message`, optional `segment_index`)

Synthesis LLM is skipped completely (`not_applicable`, 0 Ollama calls) for `restricted`, `unsupported`, `clarification_required`, `failed`, `service_unavailable`, `empty` (even with suggestions), `SuggestionSet`, and `partial_data` when `data is None`.

## 4. Verification Policy

- **Tier 1 (`partially_verified`):** Strips isolated invalid extra citation tags or non-object segments when coherent verified prose remains.
- **Tier 2 (`fallback_deterministic`):** Any core contradiction (citation to a suggestion, unknown sole citation, entity-value or entity-name mismatch, unsupported number/percentage, unsupported metric claim, raw/ambiguous claimed approved, 2-hop claimed direct, missing research interests claimed as no expertise, lower-bound claimed exact, truncated/capped claimed complete list, `None` aggregate claimed zero, comparison direction mismatch, ranking mismatch) or incoherent post-strip prose replaces the answer with a deterministic evidence-grounded summary.
- **Positive & negation safeguards:** Citation tags and verbatim quoted titles are masked before numeric/keyword checks; local negation preserves honest disclosures.

## 5. Frontend (`frontend/src/`)

- `api/client.js`: Adds `assistantV2Api.plan`/`ask` and forwards `AbortSignal` to `fetch()`. Legacy `assistantApi` unchanged.
- `utils/assistantV2.js`: Pure helpers (`isValidUuid`, `getSafeExternalUrl`, `getSafeInternalPath`, `sanitizeConversationContext`, `shouldOfferLegacyFallback`, `getDomainStateLabel`, `formatMetricValue`, `getAuthorBadge`, `formatExplainRow`, `extractTableSpec`, `tokenizeInlineCitations`, `getFriendlyHttpError`).
- `context/AssistantContext.jsx`: Strictly in-memory v1 & v2 state cleared on logout/login/account switch/reset; `AbortController` + monotonic `requestEpochRef` guard against stale cross-turn and cross-account responses.
- `components/assistant/AssistantV2ResponseCard.jsx`: Generic typed rendering (inline clickable citation chips without `dangerouslySetInnerHTML`, validated citations, expandable evidence tables, `EXPLAIN_RESULT` cards, side-by-side comparisons, completeness/truncation/fallback notices, clarification candidate buttons, separated optional suggestions with uncalibrated notice, collapsible `safe_trace`).
- `pages/AssistantPage.jsx`: Defaults to **`v2 (Beta)`** with mode toggle and one-click **`Try legacy v1`** fallback on `planning_failed`/`service_unavailable` (pre-filling the question without auto-submitting). Handles HTTP `400`, `429`, `503`, `domain_state: null`, network errors, and silent aborts.

## 6. Known Limitations

- **`llama3.2:latest` live planning reliability (deferred to QA-6):** QA-5 does not tune planner prompts, change the model, or alter `PLANNER_JSON_SCHEMA`. The QA-4 live smoke-test limitation (`0/5` valid answerable plans and citation-count misclassification) remains for **QA-6**.
- **Deterministic tests:** QA-5 automated tests use mocked Ollama responses and PostgreSQL fixtures rather than live Ollama inference.
