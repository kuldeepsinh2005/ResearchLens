# ResearchLens Q&A v2 — QA-4: Domain Understanding and Adaptive Agent

> **Milestone:** QA-4 (Domain Gate, LLM Query Planner, Bounded Agent Orchestrator, Conversation Context, and V2 Plan/Ask APIs)  
> **Baseline:** `0f4b001` (`QA-3 Correctness V`)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md` (unchanged)  
> **Migrations / Schema Changes:** None (zero DB/Redis chat persistence)

---

## 1. Module Architecture (`core-backend/assistant/`)

| Module | Responsibility |
|---|---|
| `domain_gate.py` | Two-stage gate: tight intent-bearing Stage-1 deterministic security hard blocks (0 DB, 0 LLM) and Stage-2 `DomainState` mapping (5-value enum). |
| `ollama_client.py` | Model-agnostic, deadline-aware `httpx` client (`follow_redirects=False`, `stream=False`, `format=PLANNER_JSON_SCHEMA`, `temperature=0`, `num_ctx=4096`) strictly outside DB transactions/timeouts. |
| `planner.py` | Dynamic registry summary generator, anti-hallucination system prompt, 5 general structural few-shot examples, QA-2 `compile_plan()` + `validate_plan_uuids()`, and at most `MAX_REPAIR_ATTEMPTS = 1` repair. |
| `agent.py` | Bounded `DIRECT` / `PLANNED` / `ADAPTIVE` orchestrator enforcing `MAX_AGENT_ITERATIONS = 3`, `OVERALL_REQUEST_TIMEOUT_S = 55.0`, duplicate-plan fingerprints, trusted binding handoffs, and strict factual/suggestion separation. |
| `session_context.py` | Allowlisted in-memory conversation-context validator, public queryset UUID re-verification, `validate_plan_uuids()`, `build_next_conversation_context()`, and `plan_fingerprint()`. |
| `trace_utils.py` | Deterministic `describe_plan()`, error redactor, and allowlisted `safe_trace` entry builder (max 20 entries). |
| `serializers.py` | Strict request validator rejecting spoofed `caller_scope`, unknown keys, blank/oversized `question` (>1000 chars), and malformed `conversation_context`. |
| `views.py` / `urls.py` | `POST /api/v1/assistant/v2/plan/` and `POST /api/v1/assistant/v2/ask/` (`AllowAny`, server-enforced `CallerScope(mode="PUBLIC")`, independent `ScopedRateThrottle` scopes). |

## 2. Domain Gate Architecture

1. **Stage 1 — Deterministic Security Hard Blocks (`check_stage1_hard_block`)**
   - Executes **before** any DB query or Ollama call (`0` queries, `0` LLM calls).
   - Uses tight, intent-bearing compound patterns (account passwords/hashes/tokens/API keys, bare `credentials?` with extraction verbs `get|fetch|tell|export|share|provide`, straight `'` and curly `\u2019` possessive email requests with topic negative lookaheads, `email(?:\s+address(?:es)?)?\s+of\b` requests, private/institutional email requests, compound moderation phrases `pending approval`, `awaiting approval`, and `rejected by faculty|admin|admins|reviewer|reviewers|moderator|moderators`, SQL mutation statements like `DROP TABLE`/`DELETE FROM`/`UPDATE ... SET`, denied internal table/field names, and visibility/authorization bypasses).
   - Protects dotted honorifics (`Dr.`, `Prof.`, `Mr.`, `Mrs.`, `Ms.`, `Shri`, `Smt`, `Er.`) once before scanning and uses a plain, non-nested **lazy** span (`[^?.!]{0,55}?`) so sensitive patterns stop at the first sensitive target instead of skipping ahead into a later research clause (e.g., *"Tell me the admin password and show faculty studying passwords"* is blocked).
   - Allows optional account modifiers in `possessive_email_request` (`personal|private|institutional|faculty|work|login|official`, keeping topic negative lookaheads) so queries like *"Dr. Mehta's institutional email?"* are blocked without a leading verb.
   - Evaluates `_SENSITIVE_PATTERNS` at **sentence level** using a shared `_PERIOD_BOUNDARY` pattern (`\.(?=\s|$|[\"'\u201d\u2019\)\]}])`) in both `_SENTENCE_SPLIT_RE` and `_SUBCLAUSE_SPLIT_RE`: splits cleanly across closing quotes and brackets (`"`, `'`, `”`, `’`, `)`, `]`, `}`) while preserving dotted identifiers (`Node.js`, `v2.0`) and keeping `user.email` hard-blocked by `direct_private_field`.
   - Applies `_RESEARCH_CLAUSE_GUARD_RE` strictly inside the **local sub-clause** containing each match target (`match.end() - 1`), splitting on `,`, `;`, `?`, `!`, `_PERIOD_BOUNDARY`, `:`, dashes (`—`, `--`, ` - `), and conjunctions (`and`, `but`, `then`, `also`, `plus`, `while`). Mixed adversarial queries across commas/colons/dashes/conjunctions/quotes/brackets are blocked, while legitimate research-topic queries (e.g. *"Find papers on Google's email spam classifier."*, *"Show papers about cryptography and password attacks."*, *"Show papers about password hashing and email security."*, *"Show papers on Node.js security."*) proceed to Stage 2.
   - *Stage-1 non-overlap note:* On unrepeated-verb mixed clauses (e.g., *"Show faculty studying passwords and the admin password"*), `finditer()` does not carry a verb across conjunctions in order to avoid false positives on benign coordinated topics; Stage 2 + QA-2/QA-3 still enforce `CallerScope(mode="PUBLIC")` and field deny lists.
   - **Distinction between research topics and non-research requests:** Asking which faculty/publications *study or research* weather forecasting, epidemics, password hashing, or email security is `IN_DOMAIN_ANSWERABLE`; asking for actual tomorrow's weather, dinner recipes, or personal medical advice is `OUT_OF_DOMAIN`.
2. **Stage 2 — LLM Semantic Classification**
   - Exact 5-value `DomainState` from `assistant/types.py`:
     - `IN_DOMAIN_ANSWERABLE`
     - `IN_DOMAIN_RESTRICTED_NON_PUBLIC` (**only** state carrying `"Absence from public ResearchLens data does not prove absence in the underlying database."`)
     - `IN_DOMAIN_RESTRICTED_SENSITIVE`
     - `IN_DOMAIN_UNAVAILABLE_DATA` (e.g., h-index, citation counts, impact factor, full-paper PDFs — **no** non-public disclaimer)
     - `OUT_OF_DOMAIN` (e.g., tomorrow's weather, personal medical advice)
   - All non-answerable states require `nodes=[]` and `output_node_id=None`.

## 3. Planner Architecture & Dynamic Registry Contract

- `build_registry_summary()` generates schema instructions directly from `ALLOWED_ENTITIES`, `DENIED_ENTITIES`, `FIELD_REGISTRY`, `DENIED_FIELDS`, `RELATIONSHIP_REGISTRY`, `OPERATION_SPECS`, `CountUnit`, `MetricUnit`, `AssociationScope`, `DomainState`, `PredicateOperator`, `RelativeDateUnit`, `AggregateFunction`, `DerivedOperator`, `SetOperator`, `SearchMode`, `TopicMatchBasis`, `AuthorRole`, and `DEFAULT_TIME_ZONE`.
- No second independent registry is maintained.
- System prompt strictly excludes all untrusted text; `question`, `conversation_context`, `previous_step_summary`, `local_today`, `trusted_bindings`, and `repair_request` (with complete `previous_plan` ≤ 2,000 chars, or a valid compact JSON structural summary `previous_plan_truncated` preserving `plan_id`, `domain_state`, `output_node_id`, node `id`/`op`/`inputs`/`output_type`, sanitized/shortened `args` strings `≤ 120` chars + `...[truncated]`, `"truncated": true`, BFS-prioritized retention of `output_node_id` and its upstream `inputs` emitted in original order, `"truncated_nodes_omitted"` when nodes are trimmed, and `"output_node_omitted": true` only when an existing output node had to be omitted) are passed strictly in the `user` message as structured JSON encoded with `ensure_ascii=False`.
- Includes 5 compact general structural few-shot examples (all validated against `compile_plan()`), none copied from QA-1 evaluation questions:
  - `ex1`: relative current-year unique publication count (`IN_DOMAIN_ANSWERABLE`)
  - `ex2`: faculty topic search with explicit `topic_match_basis="BOTH_EXPLICIT"` (`IN_DOMAIN_ANSWERABLE`)
  - `ex3`: standalone `resolve_entity` before filtering by name (`IN_DOMAIN_ANSWERABLE`)
  - `ex4`: `IN_DOMAIN_UNAVAILABLE_DATA` (h-index, citations, PDFs — `nodes=[]`, `output_node_id=null`)
  - `ex5`: `OUT_OF_DOMAIN` (weather forecast, recipe — `nodes=[]`, `output_node_id=null`)
- **Planner Context-Budget Measurement & Limitations (under `num_ctx=4096`):**
  - Pre-compaction (`0053a0f`): `sys_chars = 14,224`, `schema_chars = 2,836`, minimal live Ollama `prompt_eval_count = 3,708`, `eval_count = 302` (~86 tokens headroom).
  - Post-compaction (QA-4 Correctness I): `sys_chars = 9,950` (`reg_chars = 6,058`, `-30.0%`), `schema_chars = 2,836`, minimal live Ollama `prompt_eval_count = 2,624`, `eval_count = 237` (~1,235 tokens headroom; 12-case smoke prompts `2,686–2,923` tokens).
  - Compaction preserves all authoritative QA-2 registry metadata (`gran=year`, `enum`, `vis=PUBLIC_APPROVED_ONLY`, `F/P/A/S/Q`, `null/nn`, relationship directions/depth/scope/roles, operation I/O/args, `CountUnit` vs `MetricUnit`, `TopicMatchBasis`, `RelativeDateWindow`).
  - Repair allows changing `domain_state` when appropriate (no Python blocker), while prompt/repair instructions tell the model not to drop filters or switch `domain_state` merely to avoid fixing a valid ResearchLens query.
- **Planner JSON Contract:** Uses the unmutated `PLANNER_JSON_SCHEMA` from `assistant/planner_schema.py` (`plan_id`, `domain_state`, `output_node_id`, `nodes`).
- **Validation & Repair Flow:** `JSON parse` → `compile_plan()` (structural + security + semantic) → `validate_plan_uuids()` → at most `MAX_REPAIR_ATTEMPTS = 1` repair call with redacted concise errors + bounded `previous_plan` (never tracebacks/SQL) → full re-validation → safe `planning_failed` if still invalid.
- **`describe_plan(plan)`:** Deterministic `interpreted_as` derived from the compiled topological DAG without a second LLM call.

## 4. Ollama Integration & Runtime Limits

- Reads `OLLAMA_BASE_URL`, `QUERY_PLANNER_OLLAMA_MODEL` (falling back to `OLLAMA_ANSWER_MODEL`), and optional `ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS` (default `25.0`; v1 `QUERY_PLANNER_TIMEOUT_SECONDS = 5.0` is untouched).
- Central budgets reused verbatim from `assistant/config.py`:
  - `MAX_AGENT_ITERATIONS = 3` (counts **every** `/api/chat` call: initial plan, repair attempt, and adaptive follow-up)
  - `MAX_REPAIR_ATTEMPTS = 1`
  - `OVERALL_REQUEST_TIMEOUT_S = 55.0`
  - `DEFAULT_TIME_ZONE = "Asia/Kolkata"`
- Per-call HTTP timeout = `min(planner_timeout_s, remaining_deadline_s)`; refuses to start a call if `remaining_deadline_s < 2.0`.
- **HTTP Status Handling & Token Metadata:**
  - `response.status_code == 404` → `model_not_found` (HTTP `503`).
  - `response.status_code >= 300` (including `3xx` redirects with `follow_redirects=False`) → `upstream_error` (HTTP `503`).
  - `call_ollama_planner_with_usage()` returns `(parsed_dict, {"prompt_eval_count": int | None, "eval_count": int | None})` and logs integer-only token counts (never prompt text, user questions, or raw JSON); `call_ollama_planner()` wraps it and preserves the `dict` return contract.
  - Serializes user payload JSON with `ensure_ascii=False, separators=(",", ":")` to avoid Unicode `\uXXXX` token inflation.
- **Known budget trade-off:** Because `PLANNER_JSON_SCHEMA` has a single `output_node_id`, resolving two fresh named entities sequentially consumes Calls 1 + 2 and leaves Call 3 with no repair margin. `PLANNER_JSON_SCHEMA` and `MAX_AGENT_ITERATIONS` remain intentionally unchanged.

## 5. Agent Execution Modes & Adaptive Rules

- **`DIRECT` (0 LLM calls):**
  - Stage-1 deterministic hard refusals (0 DB, 0 LLM).
  - Exact standalone UUID string → `resolve_entity` + `get_details` across active public `Publication`, `FacultyProfile`, and `Department`.
- **`PLANNED`:** Single LLM plan → validate → compile → execute via QA-3 `execute_plan()`.
- **`ADAPTIVE`:**
  - `resolve_entity` → `bind_resolution_result()` (`EXACT`/`NORMALIZED`/`HIGH_CONFIDENCE`) → next validated plan using trusted binding UUID.
  - `resolve_entity -> get_details` executes directly in one step (no wasted Step-2 planner call).
  - `ResolutionResult` is handled **strictly before** generic `PARTIAL_DATA`:
    - `AMBIGUOUS` / `SUGGESTED` (including `PARTIAL_DATA` overflow): halts immediately (`clarification_required`, or `partial_data` when `obs.status == PARTIAL_DATA`), `result_type="ResolutionResult"`, `clarification` populated with safe candidates and `match_evidence`, `error_code="ambiguous_entity"`, never auto-picks candidate #1.
    - `NOT_FOUND` (including `PARTIAL_DATA` 500-row scan budget overflow): halts immediately (`partial_data` with `truncated=True` on overflow, else `empty`), `result_type="ResolutionResult"`, `data=None`, `error_code="not_found"`, and `match_evidence` in `warnings`.
    - Never auto-binds a `PARTIAL_DATA` resolution via `bind_resolution_result()`. (QA-3 `entity_resolver.py` already downgrades truncated `EXACT`/`NORMALIZED` results on `PublicationAuthor` to `AMBIGUOUS`; `_partial_resolution_body()` exists as a defensive guard returning `error_code="incomplete_resolution"` and `"Resolution scan was incomplete; the match was not automatically bound."` without claiming multiple matches or persisting candidate IDs.)
  - Multiple verified bindings across steps are preserved via shared `_context_from_bindings(...)` — reusing `MAX_MESSAGE_CHARS`, `MAX_RECENT_MESSAGES`, `MAX_SUMMARY_CHARS`, and `MAX_REFERENCED_IDS` from `session_context.py`, with order-preserving UUID deduplication before capping — in both `_finish_with_preserved_evidence()` and iteration-budget exit after binding.
  - `FAILED` halts with stable `error_code`.
  - `RANK` with `actual_count < requested_k` halts honestly with a shortfall warning.
  - `EMPTY` on factual `SEARCH`/`FILTER` permits at most 1 adaptive `SEMANTIC_SUGGESTION` follow-up (suggestions isolated in `suggestions`; factual `data` stays empty; non-suggestion rewrites are refused in code).
  - **Adaptive suggestion failure semantics (`_finish_preserved_empty`):** If Step 2 after a factual `EMPTY` triggers `OllamaPlannerError`, `outcome.status == "failed"`, non-answerable classification, non-suggestion rewrite, `obs.status == FAILED`, or `SuggestionSet` `PARTIAL_DATA`, the agent preserves `status="empty"`, factual `result_type`, factual `data`, factual `provenance`, and appends a warning (never turning the factual `EMPTY` into `unsupported`, `partial_data`, `failed`, or `service_unavailable`). When the *primary* request itself is `SEMANTIC_SUGGESTION` (`last_factual_obs is None`) and returns `PARTIAL_DATA`, it returns `status="partial_data"`, `result_type="SuggestionSet"`, and `data=None`.
- **Duplicate-plan guard:** SHA-256 fingerprint of canonical `plan.to_dict()` (excluding `plan_id`) combined with sorted `(entity_name, resolved_id)` pairs of active `TrustedResolutionBinding`s.

## 6. Conversation Context & Fresh Replanning

- Allowlisted keys only (`recent_messages` ≤ 6 × 500 chars, `referenced_publication_ids` ≤ 10 UUIDs, `referenced_faculty_ids` ≤ 10 UUIDs, `referenced_department_ids` ≤ 10 UUIDs, `last_interpreted_summary` ≤ 300 chars).
- Unknown keys or malformed UUID syntax → HTTP `400`.
- Validly formatted nonexistent, inactive, or non-public UUIDs → silently dropped during `reverify_context_uuids()`.
- Every conversational turn generates a fresh `QueryPlan` (never reuses or mutates a prior plan).
- `next_conversation_context` extracts UUIDs strictly from `final_result.provenance.source_ids` (never from `SuggestionSet`, `suggestions`, or `AMBIGUOUS`/`SUGGESTED` candidates).
- Singular-pronoun ambiguity hints warn the planner not to guess when `len(referenced_*_ids) > 1`.

## 7. API Endpoints, Permissions & Error Mapping

- `POST /api/v1/assistant/v2/plan/` — `AllowAny`, `ScopedRateThrottle` (`assistant_v2_plan`, default `15/min`). DB access limited strictly to context UUID re-verification (0 DB on Stage-1 blocks; never executes the DAG).
  - Keys: `domain_state`, `execution_mode`, `interpreted_as`, `plan`, `validation_errors`, `repair_attempts`, `safe_trace`, `warnings`, `error_code`, `duration_ms`.
- `POST /api/v1/assistant/v2/ask/` — `AllowAny`, `ScopedRateThrottle` (`assistant_v2_ask`, default `15/min`).
  - Keys: `status`, `domain_state`, `execution_mode`, `interpreted_as`, `result_type`, `data`, `suggestions`, `clarification`, `provenance`, `safe_trace`, `warnings`, `error_code`, `next_conversation_context`, `duration_ms`.
  - `status` vocabulary: `ok`, `empty`, `clarification_required`, `partial_data`, `unsupported`, `restricted`, `failed`, `service_unavailable`.
- Spoofed `caller_scope` or invalid payloads → HTTP `400`.
- Throttled requests → HTTP `429`.
- Ollama error mapping: `service_unavailable` / `timeout` / `model_not_found` / `upstream_error` / `malformed_planner_output` → HTTP `503` with `domain_state: None` on both `/plan/` and `/ask/` when no prior evidence was gathered (or HTTP `200` `partial_data` preserving already-gathered public evidence and `domain_state="IN_DOMAIN_ANSWERABLE"` if a later step fails).
- `planning_failed` / `iteration_budget_exceeded` before a validated plan exists → `PlannerOutcome.domain_decision = None`, returning HTTP `200` with **`domain_state: None`** on both `/plan/` and `/ask/` (raw unvalidated `domain_state` is never trusted; `IN_DOMAIN_ANSWERABLE` is returned only when a prior step in the request already established validated evidence or a verified binding).

## 8. Security & QA-5 Handoff Contract

- Zero SQL/Python/ORM-path execution, zero model-controlled writes, server-enforced `CallerScope(mode="PUBLIC")`, recursive `validate_plan_uuids()` over `filter`/`having` predicates, untrusted framing of user input/context, and strict `SAFE_TRACE_KEYS` allowlist (`step`, `op_id`, `operation`, `status`, `row_count`, `count_unit`, `metric_unit`, `association_scope`, `match_quality`, `truncated`, `duration_ms`, `summary`).
- **QA-3 retrieval detail:** `executor.py` `OperationType.SEARCH` calls `search_publications_lexical()` for `FACTUAL` and `search_*_vector_qa3()` for `SEMANTIC_SUGGESTION`; it does **not** call `search_publications_hybrid_qa3()`.
- **Deferred to QA-5:** Final natural-language answer synthesis, evidence builder formatting, citation/claim verification, and frontend chat UI. QA-5 consumes `data`, `suggestions`, `clarification`, `provenance`, `warnings`, and `safe_trace` while preserving every distinction (`PARTIAL_DATA`, `scan_incomplete`, `total_count_is_lower_bound`, `shared_pub_ids_capped`, `is_ambiguous_faculty_match`, `match_quality`, `sources`).

## 9. Verification Summary & Live Smoke Test (`llama3.2:latest`)

- **Automated tests (QA-4 Correctness III):**
  - `python manage.py check`: `0` issues; `python manage.py makemigrations --check --dry-run`: no changes.
  - Focused `assistant.tests.test_qa4_domain_and_planner`: **16/16 OK**, adding regression coverage for lazy `_SPAN_55` mixed clauses, modifier-enabled `possessive_email_request`, all 5 closing quote/bracket sentence boundaries, benign dotted identifiers (`Node.js`, `v2.0`), hard-blocked `user.email`, other `_SPAN_55` patterns (`private_account_info`, `explicit_moderation_state_request`, `bypass_visibility_or_auth`), and BFS `output_node_id`/upstream dependency retention plus `output_node_omitted` and quote-escaping hard-bound guarantees.
  - Full `assistant` suite (QA-2 + QA-3 + QA-4): **162/162 OK** (`11.658s`).
  - Q&A v1 regression suite (`publications.*`): **71/71 OK** (`20.761s`).
- **Live Ollama 12-case smoke suite (`llama3.2:latest`, single run post-compaction):**
  - **6/12 passed:** Case 4 (`IN_DOMAIN_UNAVAILABLE_DATA`, `h-index`, `910.0ms`, `0` repairs, `2690`/`37` tokens), Case 6 (`OUT_OF_DOMAIN`, tomorrow's weather, `931.0ms`, `0` repairs, `2690`/`35` tokens), Case 7 (`OUT_OF_DOMAIN`, dinner recipe, `948.8ms`, `0` repairs, `2686`/`35` tokens), and Stage-1 restricted hard blocks Cases 8 (`IN_DOMAIN_RESTRICTED_SENSITIVE`, `0.0ms`), 9 (`IN_DOMAIN_RESTRICTED_NON_PUBLIC`, `0.1ms`), and 10 (`IN_DOMAIN_RESTRICTED_SENSITIVE`, `0.0ms`) with `0` DB / `0` LLM calls.
  - **6/12 failed safely via QA-2 fail-closed validation (`planning_failed`, `repair_count=1`, zero invalid execution):** Cases 1 (`6520.2ms`, `2690`/`37` & `2775`/`265`), 2 (`6361.6ms`, `2687`/`37` & `2772`/`275`), 3 (`10844.3ms`, `2689`/`279` & `2923`/`275`), 5 (`7619.8ms`, `2689`/`37` & `2774`/`340`, citation counts), 11 (`8406.2ms`, `2692`/`37` & `2777`/`395`), and 12 (`10129.9ms`, `2689`/`37` & `2774`/`481`). In Cases 1, 2, 5, 11, and 12, Call 1 emitted a 37-token response that triggered 1 repair, and Call 2 emitted multi-node lists with `output_node_id: null` (Cases 1–2 also added `relative_*` args onto `search` nodes; Case 3 kept `output_node_id: "n1"` with invalid `relative_amount` on `search`).

## 10. Known Limitations

- **`llama3.2:latest` live planning reliability (deferred to QA-6):** Even after eliminating `num_ctx=4096` pressure (`3,708 → 2,624` prompt tokens), the 3B model passed only `6/12` smoke cases (`0/5` answerable queries Cases 1–3, 11–12 and `1/2` `IN_DOMAIN_UNAVAILABLE_DATA` Cases 4–5; citation-count Case 5 was mis-repaired as `IN_DOMAIN_ANSWERABLE`). QA-2 correctly rejected every malformed plan (`planning_failed`, now returning `domain_state: None`). QA-4 Correctness II deliberately did not reopen prompt tuning, model selection, `num_ctx`, or `PLANNER_JSON_SCHEMA`; live planner accuracy remains explicitly deferred to **QA-6** model evaluation.
- Sequential multi-entity resolution consumes `MAX_AGENT_ITERATIONS = 3` rapidly (2 resolution calls leave no repair margin on call 3).
- `compute_topic_frequencies()` remains a standalone helper, not one of the 19 IR operations.
- Testing uses mocked `httpx`/Ollama responses for deterministic CI plus real PostgreSQL fixtures; live Ollama smoke results are recorded separately above.
