# ResearchLens — Architectural Decisions Log

This log records architectural and implementation decisions for ResearchLens. Newer explicit decisions supersede older entries without deleting historical context.

| Date | Decision | Rationale / Consequence |
|---|---|---|
| 2026-12-09 | Django + DRF is the sole canonical backend and schema owner. No general-purpose secondary backend. (Clarified 2026-12-14 for stateless NLP helper.) | Keeps schema, auth, RBAC, and business logic centralized in Django. |
| 2026-12-09 | PostgreSQL 16 with exactly five core tables: `departments`, `users`, `faculty_profiles`, `publications`, `publication_authors`. | Keeps the domain model focused and avoids extra workflow/audit tables. |
| 2026-12-09 | Email/password JWT authentication with `djangorestframework-simplejwt`. | Single authentication authority in Django. |
| 2026-12-09 | Stored roles are `FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN`; public access is unauthenticated read-only. | Keeps public visitors out of the stored role model. |
| 2026-12-09 | One canonical `Publication` record shared across DDU co-authors with independent `PublicationAuthor` associations. | Prevents duplicated metadata and lets each faculty member control their own profile visibility. |
| 2026-12-09 | Association states are `PENDING`, `APPROVED`, `REJECTED`, plus `is_removed`. | No `LEGACY_IMPORTED` state. Public profile visibility strictly requires `APPROVED` and `is_removed = False`. |
| 2026-12-09 | *(Superseded 2026-12-17)* Associated faculty may directly edit shared publication metadata. | Superseded in Batch 2: canonical metadata editing is now restricted to `DEPT_ADMIN` (department-exclusive) and `SUPER_ADMIN`. |
| 2026-12-09 | Google Scholar is primary discovery source (permitted exports/imports or official URLs only); OpenAlex and Crossref are secondary metadata sources. | Compliant access without CAPTCHA or auth-control bypass. |
| 2026-12-09 | Keep `source_url`, `paper_url`, and `metadata_source` distinct. | Separates discovery provenance, paper destination, and source type. |
| 2026-12-10 | Store `normalized_doi` (partial unique) and `normalized_title` (`(normalized_title, publication_year)` index). | Supports exact DOI and title+year candidate matching without extra tables. |
| 2026-12-10 | Discovery must preserve `is_removed = TRUE`; only the faculty member can restore a hidden association. | Rediscovery must not override an explicit profile-hide decision. |
| 2026-12-10 | Orphaned publication cleanup is deferred; retain publications with no active/visible faculty associations. | Preserves central records without premature deletion rules. |
| 2026-12-10 | *(Partially superseded 2026-12-26)* Defer Redis/Celery, `pgvector`, `pg_trgm`, embeddings, semantic search, LLM Q&A/RAG, citation metrics, and extra workflow/audit tables. | Historical initial deferral to protect core repository focus. **`pgvector`, embeddings, semantic search, and local Ollama-based LLM Q&A were subsequently approved and implemented in Steps 1–7 (`3bb1029`–`a3378e7`).** Redis/Celery, `pg_trgm`, citation metrics, dynamic Text-to-SQL, and unapproved workflow/audit tables remain deferred. |
| 2026-12-11 | Implement 4-tier deduplication classifier and `SUPER_ADMIN`-confirmed `POST /api/v1/publications/merge/` within the 5-table schema. | Enables safe, state-preserving merges while prohibiting automatic fuzzy merging. |
| 2026-12-14 | Permit a stateless, optional FastAPI NLP helper (`nlp-service`, internal port `8001`) called by Django over HTTP with deterministic fallback. | Provides advisory author-matching and topic-extraction suggestions with zero DB credentials or canonical DB access. |
| 2026-12-16 | Separate Unclaim/Reject (release slot + record structured `unclaimed_faculty_ids` suppression) from Hide (`is_removed=True`), with original-position-only `re-add/` and unclaimed-slot `correct-position/`. | Prevents discovery from re-attributing rejected/unclaimed papers while keeping hidden papers owned; avoids extra tables (`PublicationAuthor.unclaimed_faculty_ids` + `updated_by` only). |
| 2026-12-17 | Restrict canonical publication metadata edits (`PATCH /api/v1/publications/<pk>/` and `/admin/<pk>/`) to `DEPT_ADMIN` (department-exclusive: ≥1 linked faculty in admin's dept, 0 in other depts) and `SUPER_ADMIN` (supersedes 2026-12-09 faculty metadata editing). | Protects shared canonical metadata and author lists from conflicting co-author edits; faculty retain self-service association lifecycle actions (`approve`, `reject`, `remove`, `restore`, `unclaim`, `re-add`, `correct-position`). |
| 2026-12-17 | Admin release, reassign, and swap record `UNCLAIMED` suppression on vacated source slots, while `get_faculty_dismissed_queryset()` excludes publications where the faculty already holds another association (`Exists`/`OuterRef`). | Prevents discovery from restoring old vacated slots while avoiding misleading "Rejected & Unclaimed" entries after admin position corrections. |
| 2026-12-22 | Phase 4A.5.3 repository-wide duplicate scan accepts the existing `MAX_CANDIDATES = 100` per-source DB cap as an MVP trade-off with deterministic lower-UUID pair ownership and signed stateless `continuation_token` binding `scan_run_id`, `scan_started_at`, `updated_after`, and `dry_run`. | Avoids a scan-state table or background queue; discovery is bounded and best-effort rather than mathematically exhaustive if a publication exceeds 100 asymmetric candidate hits. |
| 2026-12-26 | **Hybrid Search + LLM Q&A — Step 1 (Embedding Infrastructure & Service Integration):** Explicitly enable `pgvector` on PostgreSQL 16 (`pgvector/pgvector:pg16`, preserving `pgdata`), add `PublicationEmbedding` (`publication_embeddings`) and `FacultyEmbedding` (`faculty_embeddings`) with 384-dim `VectorField` and `content_hash`, add deterministic text builders (`publications/embedding_text.py`), add FastAPI `POST /nlp/embeddings/generate/` + `GET /health/ready/` using `BAAI/bge-small-en-v1.5` (CPU default, cached in `nlp_model_cache:/models`), and add Django HTTP client (`publications/embedding_client.py`). | Keeps FastAPI stateless with zero DB credentials/Django imports; keeps Django as sole schema/auth/business-logic owner. No vector indexes, backfill, sync, hybrid search, Ollama, or UI yet (subsequent steps). |

## Step 1 Embedding Infrastructure Notes

- **Dependencies:** `core-backend/requirements.txt` adds `pgvector>=0.3.6,<0.4`. `nlp-service/requirements.txt` adds `sentence-transformers>=3.3,<4.0` and `torch>=2.5,<2.7` (installed from the CPU wheel index in `nlp-service/Dockerfile`).
- **PostgreSQL & backup precaution:** `docker-compose.yml` uses `pgvector/pgvector:pg16` with the existing `pgdata` volume, credentials, and `5433:5432` port mapping unchanged. Always back up before recreating `db`:
  ```powershell
  docker compose exec -T db pg_dump -U rl_admin -d researchlens --format=custom --file=/tmp/researchlens_pre_pgvector.dump
  docker compose cp db:/tmp/researchlens_pre_pgvector.dump ./researchlens_pre_pgvector.dump
  ```
  Never run `docker compose down -v`.
- **Environment variables (`nlp` service):** `EMBEDDING_MODEL=BAAI/bge-small-en-v1.5`, `EMBEDDING_DIMENSIONS=384`, `MODEL_CACHE_DIR=/models` (backed by named volume `nlp_model_cache`). Optional `EMBEDDING_LOAD_ON_STARTUP=false` disables startup model loading for unit tests.
- **FastAPI contract:**
  - `GET /health/` → `{"service": "nlp", "status": "ok"}` (process health, always 200 when running).
  - `GET /health/ready/` → `200` when model is loaded (`ready: true`), `503` otherwise (`ready: false`).
  - `POST /nlp/embeddings/generate/` → Request: `{"texts": ["..."]}` (1–64 non-empty strings, max 8192 chars each). Response: `{"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [[...]]}`.
- **Django client:** `publications.embedding_client.generate_embeddings(texts, ...)` uses `settings.NLP_SERVICE_URL`, validates dimensions/count/finite floats, applies connect/read timeouts, and raises `EmbeddingClientError` on failure. Never call inside model `save()` or open DB transactions.
- **Test commands:**
  - Django: `docker compose exec -T backend python manage.py test publications.tests_embeddings --noinput -v 2`
  - FastAPI: `docker compose exec -T -e EMBEDDING_LOAD_ON_STARTUP=false nlp pytest -v`

## Step 2 Initial Embedding Generation & Backfill Notes

- **Management command:** `core-backend/publications/management/commands/backfill_embeddings.py` (`python manage.py backfill_embeddings`).
- **Arguments:**
  - `--batch-size <N>` (default `32`, valid range `1..64`, matching FastAPI `MAX_BATCH_SIZE`).
  - `--publications-only` / `--faculty-only` (mutually exclusive; both processed by default).
  - `--force` (regenerate even when content hash and model name match; off by default).
  - `--dry-run` (read-only preview: no FastAPI calls and no DB writes).
- **Idempotency & scope:** Processes **all** `Publication` and `FacultyProfile` records (independent of public visibility/approval state). Computes SHA-256 hash using `embedding_text.py`; generates when missing, skips when hash and `model_name` match, regenerates when hash or configured `EMBEDDING_MODEL` changes or `--force` is set.
- **Batching, retries, & isolation:** Keyset-paginated bounded batches calling `embedding_client.generate_embeddings()` (never holding DB transactions/locks open during HTTP calls). Retries transient failures (`connection_error`, `timeout`, HTTP 5xx/429) up to 3 attempts with short backoff (`0.5s`, `1.0s`). Permanent errors are never retried. Failing batches fall back to per-record isolation so healthy records continue.
- **Concurrency safety:** Re-reads and locks each source record (`select_for_update()`) inside `transaction.atomic()` before saving; skips stale writes if source text hash changed during inference and preserves existing embeddings on failure.
- **Failure reporting & exit codes:** Prints separate Publications/Faculty summaries (`examined`, `generated`, `updated`, `skipped`, `changed_during_processing`, `failed`, `retry_attempts`) with failed IDs/reasons. Returns `0` on clean success, non-zero (`CommandError`) if any record failed. Rerunning retries only missing/outdated/failed/changed records.
- **Scope boundary:** Automatic embedding synchronization (signals/API hooks/background workers) is **not** included in Step 2; it is reserved for Step 3.

## Step 3 Automatic Embedding Synchronization Notes

- **Mechanism:** `post_save` signal receivers ([publications/signals.py](core-backend/publications/signals.py)) registered in `PublicationsConfig.ready()` scheduling post-commit callbacks via `transaction.on_commit()` into [publications/embedding_sync.py](core-backend/publications/embedding_sync.py).
- **Why chosen:** Single centralized hook covers DRF views/serializers, `ingestion.py`, `deduplication.py` (both merge workflows), `import_faculty.py`, Django Admin, and direct ORM creates/saves without duplicating sync logic or holding DB transactions open during FastAPI HTTP calls. Zero production `QuerySet.update()`/`bulk_create()`/`bulk_update()` write paths exist for `Publication` or `FacultyProfile`.
- **Relevant-field & hash gating:** Immediately skips saves whose `update_fields` do not intersect `PUBLICATION_EMBEDDING_FIELDS` (`title`, `abstract`, `keywords`, `venue_name`) or `FACULTY_EMBEDDING_FIELDS` (`full_name`, `designation`, `qualifications`, `research_interests`). Also skips when computed SHA-256 `content_hash` and `model_name` already match the stored embedding.
- **Duplicate merge handling:** Both Super Admin workflows (`confirm-duplicate/` Duplicate Review Queue and `POST /api/v1/publications/merge/` direct merge) call `merge_publications()`. Clearing `source_pub.doi` does not trigger sync; `source_pub.delete()` removes its embedding via `on_delete=CASCADE` with zero HTTP calls; `target_pub.save()` triggers post-commit sync only if embedding-relevant fields changed.
- **Failure & concurrency safety:** Rolled-back transactions never fire callbacks. FastAPI failures are caught, logged with record ID/error code, and never fail canonical writes; existing valid embeddings are preserved and can be repaired via `backfill_embeddings`. Captures `expected_hash` at save time and re-verifies under `select_for_update()` before saving so stale callbacks or concurrent edits cannot overwrite newer embeddings.
- **Scope boundary:** No Redis, Celery, background workers, search/RRF, Ollama, Q&A API, or UI changes.

## Step 4 Retrieval Implementation Notes

- **Endpoints (all read-only, `AllowAny`):**
  - `GET /api/v1/publications/search/fts/?q=<query>&limit=<1..50>` (default `limit=10`).
  - `GET /api/v1/publications/search/vector/?q=<query>&limit=<1..50>` (default `limit=10`).
  - `GET /api/v1/faculty/search/vector/?q=<query>&limit=<1..50>` (default `limit=10`).
- **PostgreSQL FTS:** Weighted `SearchVector` (`english` config, `websearch` query type) across `title` (`A`), `keywords` JSONField cast safely to text (`B`), `abstract` (`C`), and `venue_name` (`D`), ranked with `SearchRank`. Existing `idx_pub_norm_title_fts` GIN index on `normalized_title` (`simple`) is preserved untouched; no new migration/index was added because `jsonb::text` is `STABLE` (not `IMMUTABLE`) in PG16 and sequential scan is sub-millisecond at current scale.
- **pgvector similarity retrieval:** Generates query embeddings via existing `embedding_client.generate_embeddings(..., is_query=True)` (backward-compatible BGE query instruction prefix added to FastAPI `GenerateEmbeddingsRequest`). Executes `CosineDistance` strictly inside PostgreSQL against `PublicationEmbedding` / `FacultyEmbedding` rows matching `settings.EMBEDDING_MODEL`. Never exposes raw 384-dim vectors and never regenerates stored embeddings during search.
- **Visibility enforcement:** Publication FTS and vector queries both start from `get_public_publications_queryset()` (`APPROVED`, `is_removed=False`, active faculty/user/department). Faculty vector queries start from `get_active_public_faculty_queryset()` (active profile/user/department) and serialize via `PublicFacultySerializer`.
- **Live evaluation (56 pubs, 24 faculty; 25 abstracts, 35 keyword arrays, 53 venues; 6 curated queries):**
  - FTS avg: `P@3=0.278`, `R@3=0.667`, `MRR=0.667` (exact precision on title/keyword/abstract; `0` hits on conceptual queries using different wording).
  - Vector avg: `P@3=0.444`, `R@3=1.000`, `MRR=0.917` (strong recall on conceptual queries, noisier tail on exact queries).
- **Scope boundary:** Hybrid retrieval (RRF), query planning, Ollama Q&A, citation validation, and React assistant UI are deferred to subsequent steps.

## Step 5 Hybrid Retrieval + Reciprocal Rank Fusion (RRF) Notes

- **Endpoints (all read-only, `AllowAny`):**
  - `GET /api/v1/publications/search/hybrid/?q=<query>&limit=<1..50>` (default `limit=10`).
  - `GET /api/v1/faculty/search/hybrid/?q=<query>&limit=<1..50>` (default `limit=10`).
  - Existing `/publications/search/fts/`, `/publications/search/vector/`, and `/faculty/search/vector/` endpoints remain unchanged.
- **RRF fusion (`reciprocal_rank_fusion` in `publications/retrieval.py`):**
  - Standard formula `RRF_score(d) = Σ 1 / (k + rank_i(d))` with `RRF_K = 60` and 1-based rankings.
  - Bounded per-source candidate pool: `min(max(limit * 3, 20), 50)`.
  - Deduplicates by canonical record UUID, exposes `rank`, `id`, `rrf_score`, `sources`, `source_ranks`, `fts_score`, `vector_similarity`, and `vector_distance`, never raw embedding vectors.
  - Deterministic tie-breaking: `(-round(rrf_score, 12), -len(sources), best_rank, canonical_id)`.
- **Faculty lexical + semantic hybrid:** Added `search_faculty_fts()` (`full_name` A, `research_interests` B, `qualifications` C, `designation` D, `english` config, `websearch`) fused with `search_faculty_vector()` via RRF. Did **not** alter `build_faculty_embedding_text()` so existing 24 faculty embeddings remain valid without re-backfill.
- **Missing faculty metadata:** `19/24` active faculty profiles currently lack `research_interests`; they are NOT excluded from search, and dual-source hits (`sources: ["fts", "vector"]`) naturally score ~2× higher (`~0.0328`) than vector-only tail matches (`~0.0161`).
- **Partial failure handling:** If FastAPI vector retrieval fails (`EmbeddingClientError`), hybrid endpoints return HTTP `200` with FTS-only results, `degraded: true`, and explicit `warnings` rather than silently omitting vector failures.
- **Live evaluation (`k=3`):**
  - Publications (6 queries): FTS `P@3=0.278, R@3=0.667, MRR=0.667` | Vector `P@3=0.444, R@3=1.000, MRR=0.917` | Hybrid `P@3=0.444, R@3=1.000, MRR=0.917` (clear ~2× RRF separation for dual-source matches).
  - Faculty (4 queries): FTS `P@3=0.417, R@3=0.688, MRR=0.750` | Vector `P@3=0.500, R@3=0.938, MRR=1.000` | Hybrid `P@3=0.500, R@3=0.938, MRR=1.000`.
- **Known limitations:** `websearch` AND-semantics return empty FTS results for `"cybersecurity and cryptography"` when a faculty profile lists only `"cryptography"`; duplicate publication records remain separate until explicitly merged.
- **Scope boundary:** Query planning (Step 6), Ollama Q&A, citation validation, and React assistant UI remain deferred.

## Step 5A Expanded PostgreSQL FTS Audit & Completion Notes (`a26b22f`)

- **Audit result:** Publication FTS (`title` A, `keywords` B, `abstract` C, `venue_name` D) and Faculty FTS (`full_name` A, `research_interests` B, `qualifications` C, `designation` D) already used PostgreSQL `english` configuration, `websearch` parsing, `SearchRank`, and strict public visibility filtering.
- **Minimal gaps fixed:**
  - Exposed standalone read-only `GET /api/v1/faculty/search/fts/?q=<query>&limit=<1..50>` (`FacultyFTSSearchView`) mirroring publication FTS.
  - Added `"id"` as final deterministic tie-breaker to both `search_publications_fts()` and `search_faculty_fts()` ordering.
  - Added focused tests for faculty FTS, punctuation/websearch safety, privacy, visibility, and deterministic tie-breaking.
- **No schema/index change:** Existing `idx_pub_norm_title_fts` GIN index preserved; dynamic multi-field `SearchVector` remains appropriate at current scale because `jsonb::text` is `STABLE` (not `IMMUTABLE`) in PG16.
- **Evaluation note:** Small manually curated dataset (6 publication queries, 4 faculty queries); Pub FTS avg `P@3=0.278, R@3=0.667, MRR=0.667`, Fac FTS avg `P@3=0.417, R@3=0.688, MRR=0.750`. Ranking behaviour is unchanged by the surgical fixes (only tie-breaking determinism and HTTP exposure of faculty FTS were added). Not proof of general retrieval quality.

## Step 6 Query Planning and Context Preparation Notes

- **Endpoint:** `POST /api/v1/assistant/plan/` (`AllowAny`, read-only). Accepts `{"question": "...", "max_publications": 1..20 (default 8), "max_faculty": 1..10 (default 5)}` and returns `{"plan": {...}, "context": {...}}`.
- **Deterministic-first planning (`publications/query_planner.py`):** Rule-based intent classification across 7 allowlisted intents (`PUBLICATION_DISCOVERY`, `FACULTY_DISCOVERY`, `COMBINED_DISCOVERY`, `ANALYTICS`, `PUBLICATION_EXPLAIN`, `PUBLICATION_COMPARE`, `UNSUPPORTED`).
- **Optional local Ollama fallback:** Disabled by default (`QUERY_PLANNER_LLM_FALLBACK_ENABLED=False`). When enabled and rules cannot classify, calls `OLLAMA_BASE_URL/api/generate` with JSON format, validates strictly against allowlisted intents/filters/UUIDs (rejects arbitrary keys/SQL and derives execution flags strictly from intent), and degrades gracefully to `UNSUPPORTED` + `requires_clarification` on timeout, error, or malformed output. No new Docker container or paid API added.
- **Orchestration & context (`publications/context_builder.py`):** Reuses Step 4/5/5A hybrid/FTS retrieval and `get_public_publications_queryset()` / `get_active_public_faculty_queryset()`. Executes allowlisted ORM analytics (`total_publications`, `publications_by_year`, `publications_in_year`, `faculty_publication_count`, `publications_by_topic`) using `.distinct()` to prevent double-counting shared publications. Combined queries run faculty and publication branches independently so partial failure preserves surviving evidence.
- **Privacy & evidence rules:** Exposes compact normalized records, marks missing abstracts/keywords/`research_interests`, labels `evidence_strength` (`exact_id`, `strong`, `lexical`, `semantic_only`) rather than treating scores as probabilities, and never exposes raw vectors or `institutional_email`.
- **Temporary conversation context (page-session only):** React in-memory `AssistantProvider` (`frontend/src/context/AssistantContext.jsx`, mounted inside `AuthProvider`) tracks recent messages (max `6`, `500` chars) and referenced publication/faculty UUIDs (max `10` each) across SPA navigation only — zero `localStorage`, `sessionStorage`, cookies, or DB persistence. Automatically clears on logout, login, or account change, and resets on full page refresh. Django `validate_conversation_context()` strictly validates UUIDs/limits/roles (`user`/`assistant`), never treats previous assistant text as authoritative evidence, and independently re-enforces public visibility on every referenced ID.
- **Scope boundary:** Final Ollama answer generation, streaming, persistent chat history, citation UI, and React assistant UI remain deferred to Step 7+.

## Step 6A Query Planner and Context Validation Corrections Notes

- **Corrections implemented (no schema/migration/FastAPI changes):**
  - **Faculty analytics classification:** Added `faculty_by_topic` and `total_faculty` metrics using exact DB `.distinct().count()` over active public faculty (`count_faculty_fts()`), fixing `"How many faculty members work on NLP?"` which previously fell through to `total_publications`.
  - **Exact topic counts:** Added `count_publications_fts()` using PostgreSQL `.distinct().count()` directly (removing the 50-row cap on `publications_by_topic`).
  - **Malformed role validation:** Checked `isinstance(role, str)` before `frozenset` membership so `role: []`, `{}`, numbers, booleans, `null`, and unsupported strings all return HTTP `400` instead of `500`.
  - **Consistent year-range filters:** Applied `year`/`year_from`/`year_to` consistently before grouping in `publications_by_year` and in `faculty_publication_count` and `publications_by_topic`.
  - **Faculty-reference follow-up resolution:** Pronoun-based publication follow-ups (`"What publications have they written?"`) resolve strictly from validated `referenced_faculty_ids` against active public faculty and `APPROVED`/`is_removed=False` associations; without usable faculty references, returns `UNSUPPORTED` + `requires_clarification: true` (never generic retrieval).
  - **`recent_messages` clarified:** Structured reference IDs are authoritative for resolution; `recent_messages` text is validated and retained only for future Step 7 answer generation and is never parsed as evidence.
  - **Tighter Ollama fallback validation:** `QUERY_PLANNER_LLM_FALLBACK_ENABLED` remains `False` by default. `validate_and_normalize_plan()` now rejects `ANALYTICS` without an allowlisted metric, `PUBLICATION_EXPLAIN` without ≥1 UUID, `PUBLICATION_COMPARE` without ≥2 UUIDs, discovery without `search_query`, conflicting `year`+`year_from`/`year_to`, and inverted year ranges.
- **Step 6A.1 final validation corrections (no schema/migration/FastAPI/UI changes):**
  - **Zero-resolved faculty references:** Sets `requires_clarification=True` and emits an explicit warning when none of the supplied `referenced_faculty_ids` resolve to active public faculty (mixed valid/invalid continues with valid IDs + warnings).
  - **Strict unknown-key & metric validation:** `validate_and_normalize_plan()` rejects unknown keys at top level, `filters`, and `entities`; enforces metric-specific requirements (`total_publications`/`total_faculty`/`faculty_by_topic` reject year filters, `publications_in_year` requires year/range, `publications_by_topic`/`faculty_by_topic` require `search_query`, `faculty_publication_count` requires `faculty_name`), rejects `FACULTY_DISCOVERY` with only `faculty_ids`, and rejects `UNSUPPORTED` with filters/entities.
  - **Topic-count precedence with year filters:** Checks `_TOPIC_COUNT_RE` (now stripping trailing year clauses) before generic `if year_filters:` so `"How many publications are related to quantum computing between 2020 and 2024?"` classifies as `publications_by_topic` with `year_from=2020, year_to=2024`.
  - **Faculty-topic verb variants:** Expanded `_FACULTY_COUNT_TOPIC_RE` for natural forms (`research NLP`, `specialize in`, `focus on`, `are working in`).

## Step 7 Ollama Answer Generation & Citation Validation Notes

- **Endpoint:** `POST /api/v1/assistant/ask/` (`AllowAny`, strictly read-only). Consumes the exact validated Step 6 `plan` + `context` pipeline without duplicating planning/retrieval. Existing `POST /api/v1/assistant/plan/` remains unchanged.
- **Ollama integration (`publications/answer_generator.py`):**
  - Calls local Ollama directly from Django via `httpx.Client` (`OLLAMA_BASE_URL/api/generate`, `format: "json"`, `stream: false`, `temperature: 0.1`).
  - Default model updated to `llama3.2:latest` (2.0 GB, installed locally on Ollama `0.31.2`). Timeout configurable via `OLLAMA_ANSWER_TIMEOUT_SECONDS` (default `60.0s`).
  - Short-circuits without calling Ollama on `UNSUPPORTED`, `requires_clarification`, or `insufficient_evidence` / zero-evidence contexts.
- **Citation validation:** Request-scoped labels (`P1..`, `F1..`, `A1..`) are assigned by Django before calling Ollama. Both the JSON `citations` list and inline `[P#]`/`[F#]`/`[A#]` markers are strictly validated against the current request's `evidence_map` only (never queried directly from DB). Fabricated/unauthorized/malformed IDs are removed and reported in `warnings`/`rejected_citations`. Valid citations are hydrated from authoritative Django evidence objects.
- **Grounding & security:** Analytics remain strictly database-authoritative (always returned in `evidence.analytics` regardless of LLM phrasing). User queries, `recent_messages`, and retrieved text are explicitly treated as untrusted data. No SQL generation, no DB credentials exposed to Ollama, no DB writes.
- **Error handling:** Connection failure, timeout, HTTP 404 (`model_not_found`) return HTTP `503` while preserving retrieved `evidence` and `plan`; malformed/empty LLM output returns safe `status="error"` (`invalid_model_output`).
- **Frontend:** Added minimal [AssistantPage.jsx](frontend/src/pages/AssistantPage.jsx) (`/assistant`, linked in `Layout.jsx`) backed by existing in-memory `<AssistantContext>` and `assistantApi` (`frontend/src/api/client.js`). Displays answer, status badge, authoritative analytics, validated clickable citations, warnings, and graceful errors.
- **Deferred:** Dynamic Text-to-SQL, streaming responses, persistent chat history, Redis/Celery, and full-paper PDF parsing remain explicitly excluded.

## Step 7 Correction — Evidence Integrity, Conversational Retrieval & Reliability Notes

- **Rate limiting:** Added DRF `ScopedRateThrottle` (`assistant_ask`, default `15/min` via `ASSISTANT_ASK_THROTTLE_RATE`) strictly to `POST /api/v1/assistant/ask/` (`AllowAny` preserved). `POST /api/v1/assistant/plan/` remains unthrottled.
- **Deterministic relationship retrieval (`publications/relationships.py`):** Reuses `author_names_match_for_slot()` and public visibility querysets to keep **raw listed authorship** (`raw_only`) strictly distinct from **approved faculty associations** (`approved_and_raw` / `approved_only`). Never promotes raw authorship to approved associations.
- **Exact co-author analytics:** Added `faculty_coauthors` and `shared_publications_count` allowlisted metrics computing exact ORM intersections (`approved_shared_count`, `raw_shared_count`, `shared_publications` with `match_type`), preventing fallback to `total_publications`.
- **Conversational follow-up resolution:** Expanded `_PRONOUN_FACULTY_PUBS_RE` (`that co-author`, `this professor`, `the same faculty member`, `the other author`, `which other papers have they written`) and ordered identified co-authors first in `evidence_ids.faculty` so follow-ups resolve deterministically to the intended faculty ID.
- **Deterministic claim consistency checks (`answer_generator.py`):** Separates `raw_listed_authors` from `approved_faculty_associations` in the LLM prompt; flags mismatched scalar counts and unsupported `"approved/verified association"` claims deterministically without adding a second LLM call.
- **Frontend fallback evidence (`AssistantPage.jsx`):** On HTTP `503` / `status === "error"` from Ollama, displays retrieved public **Publications**, **Faculty**, authoritative **Analytics** (including `shared_publications` titles & match type), and distinct error labels (`Ollama unavailable`, `Ollama timeout`, `Model unavailable`, `Inference failed`) with zero extra retrieval calls.

## Step 7 Follow-up Correction — Query Understanding, Analytics, Entity Resolution, Retrieval & Answer Reliability (`13027ef`)

- **Query planner & analytics expansion:** Added `publications_by_venue_type`, `publications_missing_year`, `publications_missing_venue`, `publications_missing_metadata`, `publications_multiple_faculty_coauthors`, and `department_research_areas`. Added `since YYYY` grouped yearly ranges, hyphenated ranges, and clarification on ambiguous shorthand ranges (`2025–26`), undefined rankings, and incomplete follow-ups.
- **Deterministic answer integrity:** Added `_build_authoritative_analytics_summary()` in `answer_generator.py` to replace contradicted LLM counts (including qualifier words such as `"99 journal papers"`) and qualify unsupported approved-association claims.
- **Entity resolution & context lifecycle:** Added prefix honorific stripping (`Dr.`, `Prof.`, etc.) in `relationships.py`, wired `resolve_active_faculty_by_name()` into `faculty_publication_count`, added `match_tier` (`direct` vs `related`), and added `replaceRefs` mode in `AssistantContext.jsx` so stale faculty/publication references do not override follow-ups.
- **Frontend analytics rendering:** Updated `AssistantPage.jsx` with explicit renderers for every analytics shape (eliminating `undefined: undefined` rendering for `faculty_coauthors`).

## Step 7 Follow-up Correction — Query Planning, Analytics, Evidence Integrity & Visibility (`d00dfa5`)

- **Analytics & trend metrics:** Added `year_comparison`, `most_productive_year`, `journal_share`, `most_common_venue`, `faculty_venue_comparison`, `faculty_topic_comparison`, `half_year_publication_count`, and `faculty_first_publication` (all computed deterministically via Django ORM over public querysets).
- **Date granularity rule:** `half_year_publication_count` verifies `publication_date` completeness for the requested year before computing half-year counts; when partial (e.g., 5/7 public 2025 records), returns `count=None` and `insufficient_evidence` rather than fabricating zero.
- **Title resolution, summaries & follow-up precedence:** Enabled UUID-free unique title resolution for `PUBLICATION_EXPLAIN`, routed faculty research summaries to approved publication sets, excluded department terms from faculty name capture, and moved singular pronoun follow-ups ahead of `COMBINED_DISCOVERY`.
- **Moderation & privacy refusals:** Explicitly refuses pending/rejected/removed/hidden status queries and private credential/email requests as `UNSUPPORTED`, preserving the rule that absence from public querysets does not imply absence from the database.

## Step 7 Follow-up Correction — Year-Range Enforcement, Semantic Evidence Isolation & Test Reliability (`a3378e7`)

- **Strict exclusive year boundaries:** Added `after`/`later than` (`year_from = Y + 1`) and `before`/`earlier than` (`year_to = Y - 1`) parsing with contradictory-range rejection (never silently swapped) and year-phrase cleanup for pure year-filtered listings.
- **End-to-end DB year enforcement:** Added optional `year`, `year_from`, and `year_to` queryset filters across `search_publications_fts()`, `search_publications_vector()`, and `search_publications_hybrid()`.
- **Semantic evidence isolation:** Separated factual evidence (`context.publications` and `evidence_ids.publications`) from semantic-only hits (`context.related_suggestions`). Semantic-only suggestions never satisfy `evidence_sufficient`, never enter the Ollama factual evidence payload, and cannot be accepted by citation validation.
- **UI & regression script:** Added a distinct `"Related suggestions — not direct evidence"` section in `AssistantPage.jsx` and normalized token matching (handling titles/middle initials while checking approved faculty UUIDs) in `test_script.ps1`.

## Step 8 — Password Reset, Current-Year Discovery & Discovery Error UI

- **Password reset:** Uses Django's built-in `default_token_generator` (time-limited via `PASSWORD_RESET_TIMEOUT`, automatically single-use upon password hash change), `ScopedRateThrottle` (`password_reset_request`, `password_reset_confirm`), and `POST`-only token validation so reset tokens are not placed in query-string logs. Returns a generic HTTP `200` message on `/password-reset/request/` regardless of account existence or active status. Default `EMAIL_BACKEND` is `console.EmailBackend` for local dev. Zero DB migrations or background workers.
- **Current-year discovery:** Optional `current_year_only=true` on `POST /api/v1/discovery/faculty-works/` calculates `timezone.localdate().year` dynamically on the backend and filters upstream in OpenAlex (`publication_year:<Y>`) with defensive post-enrichment checks. Default **Discover My Works** remains unchanged.
- **Discovery error UI:** Frontend maps backend error payloads via `formatDiscoveryError()` into safe, dismissible alerts. Exact DOI duplicates display a message-only warning with no linking action and no raw classification, evidence JSON, UUIDs, or `[object Object]` output. Backend diagnostics remain intact server-side.

## Superseded Proposals

Earlier proposals describing FastAPI with direct read-only PostgreSQL access, asymmetric JWT sharing with FastAPI, `LEGACY_IMPORTED`, `PublicationChangeRequest`, `AuditLog`, `pg_trgm`, and additional ingestion/provenance tables remain superseded and must not be implemented without explicit approval.

> Note: `pgvector`, `PublicationEmbedding`/`FacultyEmbedding` (`0011`), `PublicationDuplicateDecision` (`0008`–`0009`), `EnrichmentRetryState` (`0010`), and local Ollama answer generation (`llama3.2:latest`) are now **approved and implemented** under the current architecture (Django remains the sole canonical backend and schema owner; FastAPI remains stateless with zero PostgreSQL credentials).
