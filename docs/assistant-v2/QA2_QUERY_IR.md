# ResearchLens Q&A v2 — QA-2: General Query IR and Domain Model

> **Milestone:** QA-2 (contracts, registries, validation, and DAG compiler only — zero query execution, zero migrations, zero LLM orchestration)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md` (unchanged)  
> **Package Root:** `core-backend/assistant/`

---

## 1. Two-Layer IR Architecture

1. **Layer 1 — Planner-facing JSON Contract (`assistant/planner_schema.py`)**
   - Flat, shallow, Ollama/llama.cpp-friendly schema (`additionalProperties: false` on every object).
   - Avoids `oneOf`, `not`, `if/then/else`, recursive schemas, and JSON Schema numeric/length keywords (`minimum`, `maximum`, `minLength`).
   - Optional arguments are explicitly nullable (`["<type>", "null"]`).
2. **Layer 2 — Internal Typed Query IR (`assistant/ir.py`, `assistant/compiler.py`)**
   - Immutable `QueryPlan` containing topologically ordered `QueryNode` instances compiled strictly after structural, security, and semantic validation pass.

## 2. Operation & Result-Type Contracts (`assistant/types.py`, `assistant/ir.py`)

- **19 Operations (verbatim from Section 4.2):**
  - Source (3): `scan`, `resolve_entity`, `search`
  - Relational (7): `filter`, `traverse`, `join`, `project`, `distinct`, `group`, `set_operation`
  - Analytical (7): `aggregate`, `having`, `rank`, `compare`, `compute`, `sort`, `limit`
  - Evidence (2): `get_details`, `explain_result`
- **10 Result Types (verbatim from Section 4.4):**
  `EntitySet`, `RecordSet`, `RelationshipSet`, `GroupedResult`, `AggregateResult`, `RankedResult`, `ScalarResult`, `ComparisonResult`, `SuggestionSet`, `ResolutionResult`
- **6 Resolution Outcomes (verbatim from Section 4.7):**
  `EXACT`, `NORMALIZED`, `HIGH_CONFIDENCE`, `AMBIGUOUS`, `SUGGESTED`, `NOT_FOUND`
- **5 Domain States:** `IN_DOMAIN_ANSWERABLE`, `IN_DOMAIN_RESTRICTED_NON_PUBLIC`, `IN_DOMAIN_RESTRICTED_SENSITIVE`, `IN_DOMAIN_UNAVAILABLE_DATA`, `OUT_OF_DOMAIN`
- **5 Observation Statuses:** `OK`, `EMPTY`, `AMBIGUOUS`, `PARTIAL_DATA`, `FAILED`

## 3. Expressions (`assistant/expressions.py`)

- Predicates: `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in` (`<= 50` items), `not_in` (`<= 50` items), `between` (ordered 2-element list, no bools), `contains`, `starts_with`, `is_null`, `is_not_null`, plus explicit blank semantics `is_blank` / `is_not_blank`.
- Relative date windows (`RelativeDateWindow`) are declarative and resolve later via `django.utils.timezone.localdate()` (`TIME_ZONE = "Asia/Kolkata"`).

## 4. Domain, Field & Relationship Registries (`assistant/registries/`)

- **Allowlisted entities:** `Department`, `FacultyProfile`, `Publication`, `PublicationAuthor`.
- **Explicitly denied entities:** `User`, `Group`, `Permission`, `Session`, `PublicationDuplicateDecision`, `EnrichmentRetryState`, `PublicationEmbedding`, `FacultyEmbedding`.
- **Verified schema nullability:** `Publication.publication_year` is non-nullable (`IntegerField`); `Publication.publication_date` is nullable (`DateField`).
- **Denied fields:** private `User` fields (incl. `email`, `password`, `groups`, `user_permissions`), `FacultyProfile.institutional_email`, `Publication.last_updated_by` / `normalized_doi` / `normalized_title`, `PublicationAuthor.unclaimed_faculty_ids` / `updated_by`, and raw embedding vectors.
- **Authorship paths:** `listed_authors`, `approved_faculty`, `raw_matched_faculty` (strictly separated; never promote raw matches to approved associations), plus `faculty_department` and 2-hop `coauthored_with`.
- **Defaults (`assistant/config.py`):** `DEFAULT_AUTHOR_SCOPE = "ALL"`, `DEFAULT_RANK_BY = "RAW_WITH_APPROVED"`.

## 5. Complexity & Planned Runtime Budgets (`assistant/config.py`)

- Enforced structurally in QA-2: `MAX_DAG_NODES = 8`, `MAX_TRAVERSAL_DEPTH = 2`, `MAX_IN_LIST_ITEMS = 50`, `MAX_GROUP_BY_FIELDS = 3`, `MAX_PROJECT_FIELDS = 20`.
- Declarative only (enforced in QA-3 / QA-4): `MAX_REPAIR_ATTEMPTS = 1`, `MAX_INTERMEDIATE_RECORDS = 500`, `MAX_OUTPUT_PUBLICATIONS = 20`, `MAX_OUTPUT_FACULTY = 10`, `MAX_OUTPUT_TABLE_ROWS = 25`, `MAX_AGENT_ITERATIONS = 3`, `DB_STATEMENT_TIMEOUT_MS = 3000`, `OVERALL_REQUEST_TIMEOUT_S = 55.0`, `MAX_EVIDENCE_CHARS = 10000`, plus uncalibrated `PUBLICATION_VECTOR_MIN_SIMILARITY = None` and `FACULTY_VECTOR_MIN_SIMILARITY = None`.

## 6. Final Validation Corrections (Post-`409864e`)

1. **Centralized field-level security (`validate_field_access`)**: Enforces capabilities (`filterable`, `projectable`, `aggregatable`, `sortable`) across all operations and blocks moderation fields (`PublicationAuthor.approval_status`, `PublicationAuthor.is_removed`) from public factual operations.
2. **Strict nullability enforcement**: Non-nullable fields reject `is_null` and `is_not_null`; `is_blank` / `is_not_blank` apply strictly to string/text/string-list fields with no operand value.
3. **Factual vs semantic search (`SearchMode`)**: `SEARCH` accepts `FACTUAL` (`EntitySet`) or `SEMANTIC_SUGGESTION` (`SuggestionSet`); `SuggestionSet` cannot enter any factual operation.
4. **Complete 19-operation argument validation**: Explicit contracts added for `join`, `having`, `compare`, `sort`, `get_details`, `explain_result`, and all remaining operations.
5. **Deep immutability (`deep_freeze` / `deep_thaw`)**: Compiled `QueryPlan` and `QueryNode` freeze nested mappings/collections via `MappingProxyType` and `tuple`.
6. **Strict `CountUnit` vs `MetricUnit` provenance typing**: `ProvenanceEnvelope` and `MetricSpec` separate `count_unit: CountUnit | None` from `metric_unit: MetricUnit | None` and reject cross-type assignment.

## 7. Final Correctness Hardening

1. **Exclusive unit contract**: `MetricSpec`, `ProvenanceEnvelope`, and `aggregate` enforce mutually exclusive `count_unit` vs `metric_unit` (never both or neither on `MetricSpec`/`aggregate`).
2. **Typed upstream aliases (`having` / `rank` / `sort`)**: `_upstream_produced_metrics()` derives actual `{alias: FieldDataType}` (incl. `FieldDataType.FLOAT` for `average`, `ratio`, `percentage`). Unproduced aliases and fractional values on integer counts are rejected.
3. **Relationship endpoint checks**: `traverse` and `join` validate input/output entities against `RelationshipSpec.source_entity` / `target_entity` for the requested direction.
4. **Visibility enforcement**: `validate_field_access()` enforces `FieldSpec.visibility_requirement` against trusted `CallerScope` (never read from planner JSON). Runtime row-level filtering remains deferred to QA-3.
5. **Dataclass immutability invariant**: `QueryNode.__post_init__` and `QueryPlan.__post_init__` normalize `inputs`, `input_types`, `nodes`, and `topological_order` to `tuple` and deep-freeze `args`/`metadata`.

## 8. Deferred to Later Milestones

- **QA-3:** Entity resolution, Django ORM query execution, runtime timeouts/budgets, hybrid retrieval threshold calibration.
- **QA-4:** Domain gate agent, LLM planner, adaptive orchestration, conversational replanning, v2 APIs.
- **QA-5:** Evidence builder, answer generator, answer verifier, generic frontend rendering.
