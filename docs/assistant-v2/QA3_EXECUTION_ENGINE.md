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
- `SUGGESTED_MIN_SCORE = 0.65` (returned as suggestions only; never silently selected; fuzzy typo and first-initial-only matches are capped below `HIGH_CONFIDENCE_MIN_SCORE` across all 4 entities so they are never silently promoted to `HIGH_CONFIDENCE`).
- `PublicationAuthor` resolution SQL pre-filters by query substring/tokens before materializing `501` rows to detect overflow cleanly without skipping `R–Z` authors past row 500 or asserting uniqueness when truncated.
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

## 7. Public Visibility, Identity & Collaboration Guarantees (Correctness Pass)

- **Non-approved FK redaction:** `_serialize_model_row()`, `_safe_author_dict()`, `listed_authors`, and `_resolve_publication_author()` redact any `PublicationAuthor` row whose link is not `APPROVED`, `is_removed=False`, and linked to an active faculty/user/department (`faculty_id=None`, omitting `is_external=False`, `author_type="DDU_FACULTY"`, and `"non_approved_linked"`).
- **Unified public identity:** Inside `raw_matched_faculty`, `coauthored_with`, and `coauthored_with_listed`, non-approved or inactive-faculty FK rows are treated strictly as if `faculty_id` were `NULL` (conservative `author_names_match_for_slot()` matching on public `author_name`). Ambiguous unlinked matches (`>=2` active faculty) remain unlinked with `is_ambiguous_faculty_match=True` and non-merging per-slot keys.
- **Duplicate-slot dedup & collaboration hop-2:** `raw_matched_faculty` merges `(publication_id, faculty_id)` order-independently so an approved active link always wins over a raw name match. Hop-2 expansion in both `coauthored_with` and `coauthored_with_listed` expands strictly across approved hop-1 edges and reports only approved hop-2 edges/counts. `author_role` (`FIRST`/`LAST`/`ANY`) filters the **partner's** author position against each publication's actual `Max(author_position)`.
- **Count-unit allowlist & grouped aggregates:** `_count_queryset_exact()` enforces an explicit `(entity_name, count_unit)` allowlist; `FACULTY_ASSOCIATIONS` under `PUBLIC` scope allows only `APPROVED_FACULTY` (or omitted, strictly filtered to approved active rows). `EXTERNAL_AUTHORS` counts unique conservative `_external_partner_key()` identities excluding unlinked slots uniquely matching active public DDU faculty. `GROUP -> AGGREGATE` computes exact SQL per-group `count`, `count_distinct`, `sum`, `average`, `minimum`, and `maximum` (and bucket aggregates for non-queryset inputs).
- **Hybrid retrieval & JSON keywords:** `search_publications_hybrid_qa3()` keeps vector-only hits isolated in `suggestions` with `items=[]` and `status=EMPTY` (or `PARTIAL_DATA` on embedding failure) when lexical search returns 0 factual hits. JSON `keywords` `contains` filters refine SQL `icontains` supersets with exact-element / word-boundary token matching so `"ai"` never matches `"training"`.
- **Database safety:** `read_only_timeout_block()` restores `statement_timeout` only on normal exit (no doomed restoration query inside an aborted PostgreSQL subtransaction); savepoint rollback handles SQLSTATE `57014` cleanly.
- **Hybrid retrieval provenance & QA-4/QA-5 integration contracts (deferred):**
  - Every fused row returned by `search_publications_hybrid_qa3()` preserves `sources` (`["fts"]`, `["vector"]`, or both) and carries row-level `match_quality` (`"SEMANTIC_SUGGESTION"` when `sources == ["vector"]`, else the lexical match quality). When vector hits are present, `total_count` and `truncated` reflect the combined unique fused pool.
  - QA-4/QA-5 must inspect `sources` and row-level `match_quality` before constructing direct lexical evidence; vector-only similarity must never be represented as a direct lexical match or factual claim.
  - QA-5 must inspect `is_ambiguous_faculty_match` before labeling an `EXTERNAL_AUTHOR` enum row as a verified external author (no third `AuthorType` enum value was added).
  - Single-word typo recall in `_resolve_publication_author()` uses a single bounded (`[:501]`) prefix/suffix word-boundary anchor fallback (`istartswith`/`icontains " <pfx>"`/`iendswith`/`icontains "<sfx> "`) after `normalize_faculty_query(raw_query)` when primary `icontains` returns zero rows (no `pg_trgm`, no unbounded scans). When budget is exceeded and no candidates qualify, it returns `ResolutionOutcome.NOT_FOUND` (not `AMBIGUOUS` with `candidates=()`) with explicit non-definitive `match_evidence`, and `executor.py` `RESOLVE_ENTITY` emits `ObservationStatus.PARTIAL_DATA` with `truncated=True`.
  - Grouped author-based `count_unit` values (`LISTED_AUTHOR_SLOTS`, `EXTERNAL_AUTHORS`, `DISTINCT_AUTHORS`, `FACULTY_ASSOCIATIONS`) fail closed on `GROUP -> AGGREGATE` rather than substituting `Count("id", distinct=True)`.
  - Both scalar (`_count_queryset_exact()`) and grouped Case A validate entity count-units (`UNIQUE_PUBLICATIONS`, `FACULTY_MEMBERS`): any non-null `field` other than that entity's primary key (`id` / `Publication.id` or `id` / `FacultyProfile.id`) is rejected with `code="incompatible_count_unit_field"`. Under unchanged QA-2 (`validators/semantic.py`), `count` / `count_distinct` must use `count_unit`, not `metric_unit`.
  - `FACULTY_ASSOCIATIONS` explicitly filters `publication_id__in=get_public_publications_queryset().values("id")` across all 3 entity paths (`Publication`, `FacultyProfile`, `PublicationAuthor`) as defense-in-depth.
  - **Bounded relationship traversal & completeness:** `relationships_exec.py` removes full `public_pub_ids = set(...)` and `all_authors = list(...)` materialization, using `Publication.id` keyset-batched chunks (`PUB_BATCH_SIZE = 100`) so all author slots of any single publication remain together (preserving `Max(author_position)`, `seed_slots`, duplicate-slot merge, and self-slot exclusion). All six relationships bound Python accumulation to `max_intermediate` (`MAX_INTERMEDIATE_RECORDS = 500`): `listed_authors`/`approved_faculty` use per-publication or streaming `O(1)` dedup (plus `_BoundedTopK` heap for `approved_faculty`/`raw_matched_faculty` reverse), `raw_matched_faculty` merges per publication, and `coauthored_with`/`coauthored_with_listed` maintain exact `int` `raw_count`/`approved_count` counters with bounded partner maps, bounded per-row `shared_publication_ids`/`approved_publication_ids`/`author_ids` lists, a `_BoundedTopK` final-output heap (preserving stable insertion-order tie-breaking via monotonic sequence key without materializing an unbounded `out_rows` list), and fail-closed skipping of hop-2 when the hop-1 exclusion set overflows. `TraversalOutput.scan_incomplete` is distinct from output slicing `truncated`: complete batched traversals with `<= max_intermediate` partners emit `OK` (with exact `total_count` and `truncated=True` if output was sliced), while incomplete scans (`max_scanned_pubs` early stop or partner-budget overflow) emit `PARTIAL_DATA`, `truncated=True`, and notes `scan_incomplete` / `total_count_is_lower_bound` (plus `intermediate_partner_budget_exceeded` / `hop2_skipped_incomplete_hop1_exclusion` as applicable). `executor.py` passes `source_queryset` directly into `TRAVERSE` and uses `.iterator(chunk_size=200)` in `EXTERNAL_AUTHORS`/`DISTINCT_AUTHORS`.
  - **Factual vs. semantic separation & truncation propagation:** `executor.py` `OperationType.SEARCH` calls `search_publications_lexical()` for `FACTUAL` and `search_*_vector_qa3()` for `SEMANTIC_SUGGESTION` (it does not call `search_publications_hybrid_qa3()`). Inside `search_publications_hybrid_qa3()`, only rows with `"fts" in sources` remain in factual `items` (retaining RRF ranking boosts), while all vector-only rows (`sources == ["vector"]`) are isolated in `suggestions` with `match_quality="SEMANTIC_SUGGESTION"`. `truncated = lex.truncated or vec_truncated or fusion_capped`, `suggestions_truncated = vec_truncated or len(vector_only_suggestions) > len(sliced_suggestions)`, and notes record `lexical_truncated`, `vector_truncated`, `fusion_capped`, `suggestions_truncated`, and `total_count_is_lower_bound`.
  - QA-5 must preserve distinct semantics for empty results, bounded candidate-search results, ambiguous identities, semantic suggestions, factual lexical matches, and partial data.

## 6. QA-1 Zero-Publication Faculty Reconciliation (Read-Only Dev DB)

Read-only inspection of the live dev DB explained the `14` vs. `15` discrepancy:
- Total `FacultyProfile` rows: `25` (`24` active public, `1` inactive: `Temporary Inactive Test Faculty`).
- Total public publications: `63`.
- Active public faculty with **any** `publication_links` row: `10` (`24 - 10 = 14` with zero rows — matches `eval/qa1/report.md`).
- Active public faculty with **`APPROVED`, non-removed** `publication_links`: `9` (`24 - 9 = 15` with zero approved public publications — matches `SET-01`).
- The single difference is `Prof. Niyati J. Buch`, who has 1 `PENDING` (`is_removed=False`) link and 0 `APPROVED` links. `eval/qa1/` artifacts were not modified.
