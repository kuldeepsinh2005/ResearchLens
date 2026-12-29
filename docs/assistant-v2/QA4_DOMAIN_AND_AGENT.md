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
   - Uses tight, intent-bearing compound patterns (account passwords/hashes/tokens/API keys, private/institutional email requests, explicit moderation/internal-state requests, SQL mutation statements like `DROP TABLE`/`DELETE FROM`/`UPDATE ... SET`, denied internal table/field names, and visibility/authorization bypasses).
   - Does **not** block bare nouns (`password`, `email`, `pending`, `drop`, `weather`, `citation`) and allows research-topic questions such as *"Show papers on password security"* or *"What faculty members research weather forecasting or epidemic prediction?"* to proceed to Stage 2.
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
- System prompt strictly excludes all untrusted text; `question`, `conversation_context`, `previous_step_summary`, `local_today`, and `trusted_bindings` are passed strictly in the `user` message as structured JSON data.
- Includes 5 compact general structural few-shot examples (all validated against `compile_plan()`), none copied from QA-1 evaluation questions.
- **Planner JSON Contract:** Uses the unmutated `PLANNER_JSON_SCHEMA` from `assistant/planner_schema.py` (`plan_id`, `domain_state`, `output_node_id`, `nodes`).
- **Validation & Repair Flow:** `JSON parse` → `compile_plan()` (structural + security + semantic) → `validate_plan_uuids()` → at most `MAX_REPAIR_ATTEMPTS = 1` repair call with redacted concise errors (never tracebacks/SQL) → full re-validation → safe `planning_failed` if still invalid.
- **`describe_plan(plan)`:** Deterministic `interpreted_as` derived from the compiled topological DAG without a second LLM call.

## 4. Ollama Integration & Runtime Limits

- Reads `OLLAMA_BASE_URL`, `QUERY_PLANNER_OLLAMA_MODEL` (falling back to `OLLAMA_ANSWER_MODEL`), and optional `ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS` (default `25.0`; v1 `QUERY_PLANNER_TIMEOUT_SECONDS = 5.0` is untouched).
- Central budgets reused verbatim from `assistant/config.py`:
  - `MAX_AGENT_ITERATIONS = 3` (counts **every** `/api/chat` call: initial plan, repair attempt, and adaptive follow-up)
  - `MAX_REPAIR_ATTEMPTS = 1`
  - `OVERALL_REQUEST_TIMEOUT_S = 55.0`
  - `DEFAULT_TIME_ZONE = "Asia/Kolkata"`
- Per-call HTTP timeout = `min(planner_timeout_s, remaining_deadline_s)`; refuses to start a call if `remaining_deadline_s < 2.0`.
- **Known budget trade-off:** Because `PLANNER_JSON_SCHEMA` has a single `output_node_id`, resolving two fresh named entities sequentially consumes Calls 1 + 2 and leaves Call 3 with no repair margin. `PLANNER_JSON_SCHEMA` and `MAX_AGENT_ITERATIONS` remain intentionally unchanged.

## 5. Agent Execution Modes & Adaptive Rules

- **`DIRECT` (0 LLM calls):**
  - Stage-1 deterministic hard refusals (0 DB, 0 LLM).
  - Exact standalone UUID string → `resolve_entity` + `get_details` across active public `Publication`, `FacultyProfile`, and `Department`.
- **`PLANNED`:** Single LLM plan → validate → compile → execute via QA-3 `execute_plan()`.
- **`ADAPTIVE`:**
  - `resolve_entity` → `bind_resolution_result()` (`EXACT`/`NORMALIZED`/`HIGH_CONFIDENCE`) → next validated plan using trusted binding UUID.
  - `resolve_entity -> get_details` executes directly in one step (no wasted Step-2 planner call).
  - `AMBIGUOUS` / `SUGGESTED` halts immediately with `status="clarification_required"` (never picks candidate #1).
  - `NOT_FOUND` halts immediately (`partial_data` on budget overflow, else `empty` with `error_code="not_found"`).
  - `PARTIAL_DATA` halts immediately preserving all flags/warnings (never retries, never coerces to `EMPTY`).
  - `FAILED` halts with stable `error_code`.
  - `RANK` with `actual_count < requested_k` halts honestly with a shortfall warning.
  - `EMPTY` on factual `SEARCH`/`FILTER` permits at most 1 adaptive `SEMANTIC_SUGGESTION` follow-up (suggestions isolated in `suggestions`; factual `data` stays empty; non-suggestion rewrites are refused in code).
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
- Ollama error mapping: `service_unavailable` / `timeout` / `model_not_found` / `upstream_error` / `malformed_planner_output` → HTTP `503` (or HTTP `200` `partial_data` preserving already-gathered public evidence if a later step fails).
- `planning_failed` after 1 repair → HTTP `200` (`status="failed"` on `/ask/`, `validation_errors` populated on `/plan/`).

## 8. Security & QA-5 Handoff Contract

- Zero SQL/Python/ORM-path execution, zero model-controlled writes, server-enforced `CallerScope(mode="PUBLIC")`, recursive `validate_plan_uuids()` over `filter`/`having` predicates, untrusted framing of user input/context, and strict `SAFE_TRACE_KEYS` allowlist (`step`, `op_id`, `operation`, `status`, `row_count`, `count_unit`, `metric_unit`, `association_scope`, `match_quality`, `truncated`, `duration_ms`, `summary`).
- **QA-3 retrieval detail:** `executor.py` `OperationType.SEARCH` calls `search_publications_lexical()` for `FACTUAL` and `search_*_vector_qa3()` for `SEMANTIC_SUGGESTION`; it does **not** call `search_publications_hybrid_qa3()`.
- **Deferred to QA-5:** Final natural-language answer synthesis, evidence builder formatting, citation/claim verification, and frontend chat UI. QA-5 consumes `data`, `suggestions`, `clarification`, `provenance`, `warnings`, and `safe_trace` while preserving every distinction (`PARTIAL_DATA`, `scan_incomplete`, `total_count_is_lower_bound`, `shared_pub_ids_capped`, `is_ambiguous_faculty_match`, `match_quality`, `sources`).

## 9. Known Limitations

- `llama3.2:latest` semantic planning accuracy requires empirical benchmarking in QA-6; schema-valid JSON alone does not guarantee semantic correctness.
- Sequential multi-entity resolution consumes `MAX_AGENT_ITERATIONS = 3` rapidly (2 resolution calls leave no repair margin on call 3).
- `compute_topic_frequencies()` remains a standalone helper, not one of the 19 IR operations.
- Testing uses mocked `httpx`/Ollama responses for deterministic CI plus real PostgreSQL fixtures; optional live Ollama smoke tests are reported separately from mocked tests.
