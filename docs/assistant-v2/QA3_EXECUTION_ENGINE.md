# ResearchLens Q&A v2 — QA-3: Entity Resolution, Retrieval and Query Execution

> **Milestone:** QA-3 (runtime execution engine for compiled immutable QA-2 `QueryPlan` DAGs)  
> **Baseline:** `31b4705` (`QA-2 CORRECTNESS - VIII`)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md` (unchanged)  
> **Migrations / Schema Changes:** None (uses existing 5 core + 4 approved tables)

---

## 1. Module Architecture (`core-backend/assistant/`)

| Module | Responsibility |
|---|---|
| `runtime_types.py` | `ExecutionContext`, `TrustedResolutionBinding`, `ResolutionCandidate`, `ResolutionResultData`, `RuntimeResult`, `ExecutionObservation`, error hierarchy (`ExecutionError`, `QueryTimeoutError`, `RuntimeContractError`). |
| `db_safety.py` | `read_only_timeout_block()` savepoint-safe `SET LOCAL statement_timeout` wrapper using `SHOW statement_timeout` + `set_config('statement_timeout', ..., true)` with rollback/restore and SQLSTATE `57014` → `QueryTimeoutError`. |
| `date_eval.py` | Stdlib timezone-aware `RelativeDateWindow` resolver (`django.utils.timezone.localdate()`, `Asia/Kolkata`, never `date.today()`). |
| `entity_resolver.py` | Confidence-gated resolution for all 4 allowlisted entities and all 6 `ResolutionOutcome` values, honorific/conversational-suffix stripping, explicit margin thresholds, and `bind_resolution_result()`. |
| `predicates_exec.py` | Safe allowlisted ORM `Q` builder (strictly separating `is_null` vs. `is_blank` for strings/text/JSON lists) and in-memory predicate evaluation for `HAVING`. |
| `relationships_exec.py` | Public-visibility execution for all 6 registered relationships (`listed_authors`, `approved_faculty`, `raw_matched_faculty`, `faculty_department`, `coauthored_with`, `coauthored_with_listed`). |
| `retrieval_adapter.py` | QA-3 wrapper around `publications.retrieval`: author-name `Exists()` FTS, CS acronym expansion, strict vs. relaxed `PARTIAL_LEXICAL` fallback, vector threshold handling, `EmbeddingClientError` `PARTIAL_DATA` fallback, `TopicMatchBasis` faculty search, and standalone `compute_topic_frequencies()`. |
| `executor.py` | Deterministic topological executor for all 19 QA-2 operations, exact SQL totals, intermediate/output caps, `ProvenanceEnvelope` population, and safe error isolation. |

## 2. RelativeDateWindow Math & Operator Mapping

Resolved with `django.utils.timezone.localdate()` (`TIME_ZONE = "Asia/Kolkata"`):

- `direction="current_calendar_year"`: requires `unit=YEARS` and `amount=1`.
  - `INTEGER(year)`: `[today.year, today.year]`.
  - `DATE`: `[date(today.year, 1, 1), date(today.year, 12, 31)]`.
- `direction="past"`:
  - `INTEGER(year)` (`YEARS` only): inclusive rolling range `[today.year - (amount - 1), today.year]` (e.g., 5 years in 2026 = `2022..2026`).
  - `DATE`: `end = today`; `start` computed with `timedelta` (`DAYS`) or `calendar.monthrange` clamping (`MONTHS`/`YEARS`, including Feb 29 → Feb 28).
- Operator mapping for inclusive `[start, end]`:
  - `eq`: `field >= start AND field <= end`
  - `neq`: `field < start OR field > end`
  - `gte`: `field >= start AND field <= end`
  - `gt`: `field > end`
  - `lte`: `field <= start`
  - `lt`: `field < start`

Nullable `publication_date` completeness is evaluated over the entire queryset produced by all other scoped non-date filters **before** applying the date predicate. Incomplete coverage returns `ObservationStatus.PARTIAL_DATA` with exact `available`, `total`, and `missing` counts.

## 3. Retrieval & Embedding Safety

- `publications.embedding_client.generate_embeddings()` (using `settings.EMBEDDING_MODEL` and `settings.EMBEDDING_DIMENSIONS`) executes strictly **outside** `transaction.atomic()` and `read_only_timeout_block()`.
- `PUBLICATION_VECTOR_MIN_SIMILARITY` and `FACULTY_VECTOR_MIN_SIMILARITY` default to `None` in `assistant/config.py`.
  - When `None`: no numeric cutoff is applied; bounded top-K results are returned strictly inside `SuggestionSet` with `"threshold_uncalibrated"` in provenance notes.
  - When set to a float in `[0.0, 1.0]`: filters by `distance <= 1.0 - min_similarity`, ordered deterministically by `("distance", "id")`.
- Publication FTS searches `title`, `keywords`, `abstract`, `venue_name`, and `PublicationAuthor.author_name` via `Exists()` (preserving exact distinct canonical publication counts).
- Bidirectional CS acronym expansion covers short queries (`ml`, `dl`, `ai`, `nlp`, `cnn`, `rnn`, `llm`, `rag`, `tcp`, `iot`, `svm`, `gan`).
- Relaxed OR `PARTIAL_LEXICAL` fallback runs only when strict matching returns zero factual results.
- `EmbeddingClientError` preserves usable lexical results, returns `PARTIAL_DATA`, and records an explicit lexical-fallback warning.

## 4. Entity Resolution Thresholds

- `HIGH_CONFIDENCE_MIN_SCORE = 0.88`
- `HIGH_CONFIDENCE_MIN_MARGIN = 0.08` (top-1 minus top-2 score; smaller margins stay `AMBIGUOUS`)
- `SUGGESTED_MIN_SCORE = 0.65` (returned as suggestions only; never silently selected; `fuzzy_person_name` typo matches are capped below `HIGH_CONFIDENCE_MIN_SCORE` so typos are never silently promoted to `HIGH_CONFIDENCE`)
- Strips honorific prefixes via `normalize_person_name()` and conversational suffixes (`Sir`, `Ma'am`, `Madam`, `Ji`).
- `TrustedResolutionBinding` accepts only `EXACT`, `NORMALIZED`, or `HIGH_CONFIDENCE` outcomes with non-empty `resolved_id`.

## 5. Budgets, Exact Counts & Known Limitations

- `AGGREGATE` and `GROUP` compute exact SQL totals over the **full** filtered queryset before any materialization cap.
- `MAX_INTERMEDIATE_RECORDS = 500` caps materialized intermediate row lists (recording `truncated=True` and exact `total_count`).
- `MAX_OUTPUT_PUBLICATIONS = 20`, `MAX_OUTPUT_FACULTY = 10`, and `MAX_OUTPUT_TABLE_ROWS = 25` apply only to final hydrated outputs.
- **Explicitly unsupported / deferred seams:**
  - `set_operation` on `RelationshipSet` fails closed cleanly (`code="unsupported_relationship_set_op"`) without bypassing QA-2 semantic validation.
  - `Publication.keywords` and `FacultyProfile.research_interests` remain `aggregatable=False` in `FIELD_REGISTRY`; normalized token counts are exposed through standalone `compute_topic_frequencies()`.
  - `aggregate` with `metric_unit="DURATION_YEARS"` without explicit `aggregate_fn` and `field` fails closed.
  - `compute` division by zero (`division`, `ratio`, `percentage_change`) returns `value=None` and `ObservationStatus.PARTIAL_DATA` with an explanation.
  - `get_details` on unresolved `ResolutionResult` returns safe candidates with `AMBIGUOUS` (or `EMPTY` for `NOT_FOUND`), never auto-selecting candidate #1.
  - Note on PostgreSQL read-only mode inside `TestCase` savepoints: `SET LOCAL transaction_read_only` cannot be toggled inside a subtransaction after writes in Django `TestCase`, so `read_only_timeout_block()` enforces `SET LOCAL statement_timeout` and executes strictly read-only ORM `SELECT` queries.

## 6. QA-1 Zero-Publication Faculty Reconciliation (Read-Only Dev DB)

Read-only inspection of the live dev DB explained the `14` vs. `15` discrepancy:
- Total `FacultyProfile` rows: `25` (`24` active public, `1` inactive: `Temporary Inactive Test Faculty`).
- Total public publications: `63`.
- Active public faculty with **any** `publication_links` row: `10` (`24 - 10 = 14` with zero rows — matches `eval/qa1/report.md`).
- Active public faculty with **`APPROVED`, non-removed** `publication_links`: `9` (`24 - 9 = 15` with zero approved public publications — matches `SET-01`).
- The single difference is `Prof. Niyati J. Buch`, who has 1 `PENDING` (`is_removed=False`) link and 0 `APPROVED` links. `eval/qa1/` artifacts were not modified.
