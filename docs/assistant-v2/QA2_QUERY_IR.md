# ResearchLens Q&A v2 — QA-2: General Query IR and Domain Model

> **Milestone:** QA-2 (contracts, registries, validation, and DAG compiler only — zero query execution, zero migrations, zero LLM orchestration)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md` (unchanged)  
> **Package Root:** `core-backend/assistant/`

---

## 1. Two-Layer IR Architecture

1. **Layer 1 — Planner-facing JSON Contract (`assistant/planner_schema.py`)**
   - Flat, shallow, Ollama/llama.cpp-friendly schema (`additionalProperties: false` on every object).
   - Avoids `oneOf`, `not`, `if/then/else`, recursive schemas, and JSON Schema numeric/length keywords (`minimum`, `maximum`, `minLength`).
   - Optional arguments are explicitly nullable (`["<type>", "null"]`). `output_node_id` is nullable (`["string", "null"]`) to support zero-node plans for non-answerable `DomainState` values.
2. **Layer 2 — Internal Typed Query IR (`assistant/ir.py`, `assistant/compiler.py`)**
   - Immutable `QueryPlan` containing topologically ordered `QueryNode` instances compiled strictly after structural, security, and semantic validation pass.
   - Non-answerable `DomainState` values (`OUT_OF_DOMAIN`, `IN_DOMAIN_UNAVAILABLE_DATA`, `IN_DOMAIN_RESTRICTED_NON_PUBLIC`, `IN_DOMAIN_RESTRICTED_SENSITIVE`) require `nodes=[]` and `output_node_id=None`.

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

- Predicates: `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in` (`<= 50` items), `not_in` (`<= 50` items), `between` (ordered 2-element list, no bools), `contains`, `starts_with`, `is_null`, `is_not_null`, plus explicit blank semantics `is_blank` / `is_not_blank` (strings, text, and string lists only; `ENUM` does not support `is_blank` / `is_not_blank`).
- Scalar type checks require finite numeric values for `FLOAT` and numeric `COMPUTE` constants (Python `int` values excluding `bool` are always finite and are not passed through `math.isfinite()`; `float` values must satisfy `math.isfinite()`, rejecting `NaN`, `Infinity`, and `-Infinity`) and valid UUID syntax via `uuid.UUID()` for `UUID` fields.
- Relative date windows (`RelativeDateWindow`) are declarative and resolve later via `django.utils.timezone.localdate()` (`TIME_ZONE = "Asia/Kolkata"`). In `FILTER`, supplying any of `relative_amount`, `relative_unit`, or `relative_direction` requires all three, rejects simultaneous non-null literal `value`, validates through `RelativeDateWindow`/`RelativeDateUnit` (requiring `amount == 1` when `direction="current_calendar_year"`), allows only `DATE` fields (any supported unit) or `INTEGER` fields with `granularity="year"` (`relative_unit="years"` only), rejects incompatible operators (`between` — Layer 1 represents only a single relative window, not two boundaries — plus `is_null`, `is_not_null`, `is_blank`, `is_not_blank`, `contains`, `starts_with`, `in`, `not_in`), and skips ordinary literal operand validation whenever a relative-date expression was supplied so invalid windows do not emit redundant operand errors.

## 4. Domain, Field & Relationship Registries (`assistant/registries/`)

- **Allowlisted entities:** `Department`, `FacultyProfile`, `Publication`, `PublicationAuthor`.
- **Explicitly denied entities:** `User`, `Group`, `Permission`, `Session`, `PublicationDuplicateDecision`, `EnrichmentRetryState`, `PublicationEmbedding`, `FacultyEmbedding`.
- **Verified schema nullability:** `Publication.publication_year` is non-nullable (`IntegerField`); `Publication.publication_date` is nullable (`DateField`).
- **Denied fields:** private `User` fields (incl. `email`, `password`, `groups`, `user_permissions`), `FacultyProfile.institutional_email`, `Publication.last_updated_by` / `normalized_doi` / `normalized_title`, `PublicationAuthor.unclaimed_faculty_ids` / `updated_by`, and raw embedding vectors.
- **Authorship paths:** `listed_authors`, `approved_faculty`, `raw_matched_faculty` (strictly separated; never promote raw matches to approved associations), `faculty_department`, internal DDU collaboration `coauthored_with` (`FacultyProfile -> FacultyProfile`, `default_author_scope="DDU_FACULTY"`), and all-listed co-author collaboration `coauthored_with_listed` (`FacultyProfile -> PublicationAuthor`, `RAW_LISTED_ALL`, `DDU_FACULTY` + `EXTERNAL_AUTHOR`, `default_author_scope="ALL"`, conservative normalized full-name grouping without silently merging ambiguous initial-only names).
- **Aggregation capabilities:** `Publication.publisher` and `FacultyProfile.designation` are `aggregatable=True` (categorical `STRING` fields; `sum`/`average` remain rejected). `Publication.keywords` (JSON list) and `FacultyProfile.research_interests` (sparse comma-separated free text) remain `aggregatable=False` to avoid misleading direct `GROUP BY` buckets.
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

## 8. Complete 19-Operation Contract Matrix

| Operation | Required args | Optional args | Accepted inputs | Output type | Key semantic constraints |
|---|---|---|---|---|---|
| `scan` | `entity` | — | none | `EntitySet` | Allowlisted entity only; denied entities rejected |
| `resolve_entity` | `entity` | `query` | none | `ResolutionResult` | Non-empty `query` if provided; cannot enter factual ops directly |
| `search` | `entity` or non-empty `query` | `search_mode`, `topic_match_basis`, `match_quality` | none / `EntitySet` / `RecordSet` | `EntitySet` (`FACTUAL`) or `SuggestionSet` (`SEMANTIC_SUGGESTION`) | Strict mode/output match; `SuggestionSet` isolated from factual ops |
| `filter` | `field`, `predicate_op` | `value`, `relative_amount`, `relative_unit`, `relative_direction` | `EntitySet`, `RecordSet`, `RelationshipSet` | `RecordSet` | `filterable`, `visibility_requirement`, strict null/blank & operand types |
| `traverse` | `relationship` | `direction`, `depth`, `author_role` | `EntitySet`, `RecordSet`, `RelationshipSet` | `RelationshipSet` | Fail-closed endpoint check; `depth` in `1..min(max_depth, 2)` |
| `join` | `relationship` | `join_mode`, `direction` | 2× (`EntitySet` / `RecordSet` / `RelationshipSet`) | `RecordSet` | Fail-closed endpoint check on both inputs; preserves composite entity context |
| `project` | `fields` | — | `EntitySet`, `RecordSet`, `RelationshipSet` | `RecordSet` | `projectable`, visibility, ambiguous unqualified fields rejected |
| `distinct` | — | `fields` | `EntitySet`, `RecordSet`, `RelationshipSet` | `RecordSet` | Optional `fields` checked for `projectable` + visibility |
| `group` | `group_by` | `include_zero_entities` | `EntitySet`, `RecordSet`, `RelationshipSet` | `GroupedResult` | `aggregatable` + visibility; exposes `count: INTEGER` |
| `set_operation` | `set_op` | — | 2× (`EntitySet` / `RecordSet` / `RelationshipSet`) | `RecordSet` | Fail-closed entity context equality across both inputs |
| `aggregate` | EXACTLY ONE of `count_unit` or `metric_unit` | `aggregate_fn`, `field`, `association_scope`, `include_zero_entities` | `EntitySet`, `RecordSet`, `RelationshipSet`, `GroupedResult` | `AggregateResult` | `sum`/`average` require numeric field; `min`/`max` require ordered field |
| `having` | `field` (or produced alias), `predicate_op` | `value` | `GroupedResult`, `AggregateResult` | `GroupedResult` | Resolves exact upstream alias & derived type (`INTEGER`/`FLOAT`/`DATE`) |
| `rank` | `ranking_basis` | `secondary_sort`, `requested_k`, `include_ties` | `GroupedResult`, `AggregateResult`, `RecordSet`, `EntitySet` | `RankedResult` | `sortable` or produced alias; `requested_k >= 1` |
| `compare` | `comparison_mode` | — | 2× (`AggregateResult` / `ScalarResult` / `GroupedResult` / `RankedResult`) | `ComparisonResult` | Compatible units & association scopes |
| `compute` | `derived_op`, `left_ref`, `metric_unit` | `right_ref`, `constant` | 1–2× (`AggregateResult` / `ScalarResult` / `GroupedResult`) | `ScalarResult` | Explicit `metric_unit` mandatory for all 6 ops (`count_unit` rejected); binary ops require **exactly one** of `right_ref` or numeric non-bool `constant`; `ComparisonResult` excluded |
| `sort` | `field` (or produced alias) | `descending` | `EntitySet`, `RecordSet`, `RelationshipSet`, `GroupedResult`, `RankedResult` | `RecordSet` | `sortable` or produced alias; visibility enforced |
| `limit` | `limit` | — | `EntitySet`, `RecordSet`, `RelationshipSet`, `RankedResult`, `GroupedResult` | `RecordSet` | Strict integer `>= 1` |
| `get_details` | — | `fields`, `limit` | `EntitySet`, `RecordSet`, `RelationshipSet`, `RankedResult`, `ResolutionResult` | `RecordSet` | Per-field `projectable` + visibility; `limit` in `1..20` |
| `explain_result` | — | `explain_target` | any `ResultType` | `RecordSet` | Allowlisted target only (`provenance`, `filters`, `visibility`, `completeness`, `interpretation`) |

## 9. Final Validation Closure Guarantees

1. **Qualified-field context check**: Empty entity context rejects both unqualified and qualified field references (fail-closed).
2. **Aggregate function ↔ unit compatibility**: `count` / `count_distinct` require `count_unit` (`count_distinct` also requires `field`); `sum` / `average` require `metric_unit` and numeric fields (`INTEGER`/`FLOAT`); `minimum` / `maximum` require `metric_unit` and ordered fields (`INTEGER`/`FLOAT`/`DATE`). Unresolved source fields produce NO invented aliases.
3. **Compute reference validation**: `left_ref` and `right_ref` must reference actual upstream nodes/aliases (`node_id` or `node_id.alias`) with numeric types; boolean constants are rejected. Zero-denominator handling (`None` / `PARTIAL_DATA`) is a QA-3 runtime responsibility.
4. **Set-operation schema compatibility**: Enforces matching entity contexts and identical projected `fields` lists when inputs are `project` nodes. Dynamic runtime column-shape checks remain deferred to QA-3.
5. **Factual vs semantic search**: `FACTUAL` search requires an allowlisted searchable `entity`; query-only `entity=None` is permitted only for `SEMANTIC_SUGGESTION` (`SuggestionSet`).

## 10. Final Acceptance Corrections

1. **Compute operand exclusivity**: Binary derived ops (`addition`, `subtraction`, `multiplication`, `division`, `ratio`, `percentage_change`) require **EXACTLY ONE** of `right_ref` or numeric non-bool `constant` (never both or neither).
2. **Typed compute input support**: References resolve against direct upstream `aggregate`, `group`, `rank`, and `compute` outputs. `ComparisonResult` currently exposes no static typed alias and is rejected if referenced by `compute`.
3. **Set-operation schema propagation**: `_infer_projected_schema()` propagates projected schemas through `filter`, `sort`, `limit`, and unprojected `distinct`. Transforming ops (`traverse`, `join`, etc.) yield unknown schema (`None`) and fail closed on `set_operation`.
4. **Metric-unit compatibility (QA2-FINAL-01)**: Explicit `_FIELD_ALLOWED_METRIC_UNITS` allowlist restricts `Publication.publication_year`, `Publication.publication_date`, and `PublicationAuthor.author_position` to `SCALAR_VALUE` (rejecting `PERCENTAGE`, `RATIO`, and `DURATION_YEARS`). Undeclared fields fail closed on those units.
5. **Association-scope policy (QA2-FINAL-02)**: `FACULTY_ASSOCIATIONS`, `COLLABORATION_PAIRS`, and `SHARED_PUBLICATIONS` require explicit matching `association_scope` in `compare`/`compute`. `UNIQUE_PUBLICATIONS`, `LISTED_AUTHOR_SLOTS`, `DISTINCT_AUTHORS`, `FACULTY_MEMBERS`, and `EXTERNAL_AUTHORS` are scope-optional (but must match when supplied).
6. **RANK output type preservation (QA2-12)**: `rank` derives its `value` alias type strictly from `ranking_basis` (preserving `INTEGER`, `DATE`, `FLOAT`, etc.; omitting `value` if unresolved).
7. **DISTINCT & SORT schema validation (QA2-13, QA2-FINAL-04)**: Explicit `DISTINCT` fields and non-alias `SORT` fields must exist in the upstream propagated schema; unknown upstream schema (`None`) fails closed.
8. **COMPUTE semantic & output-unit contracts (QA2-11, QA2-15, QA2-FINAL-05/07/08/10/11/12/13)**: `ComparisonResult` is excluded from `OPERATION_SPECS[COMPUTE].accepted_inputs`. Explicit `metric_unit` is **mandatory** for all 6 `derived_op` values (`addition`, `subtraction`, `multiplication`, `division`, `ratio`, `percentage_change`); missing or invalid `metric_unit` fails closed. Binary ops require **exactly one** of `right_ref` or non-bool numeric `constant`. Missing or conflicting upstream provenance fails closed.
   - **Two node references (`left_ref` + `right_ref`):**
     - `addition` / `subtraction`: matching known units (never count vs metric) + `_validate_scope_pair()`; `metric_unit` must equal the operand unit.
     - `percentage_change`: matching known units (never count vs metric) + `_validate_scope_pair()`; `metric_unit` must be `PERCENTAGE`.
     - `multiplication` (symmetric, all unlisted pairs fail closed):
       - `CountUnit` X × dimensionless `MetricUnit` (or reversed) → `metric_unit` equals X; validates mandatory scope on the count operand (`_validate_single_scope()`) without forcing scope on dimensionless scalars, while rejecting conflicting non-null scopes.
       - Dimensionless `MetricUnit` × dimensionless `MetricUnit` (`SCALAR_VALUE`, `RATIO`, `PERCENTAGE`) → `metric_unit` must be in `_DIMENSIONLESS_METRIC_UNITS`; rejects conflicting non-null scopes.
       - Non-dimensionless `MetricUnit` X × dimensionless `MetricUnit` (or reversed) → `metric_unit` must equal X; does not require scope on dimensionless scalars, while rejecting conflicting non-null scopes.
       - Two `CountUnit`s, `CountUnit` × non-dimensionless `MetricUnit`, or two non-dimensionless `MetricUnit`s → **rejected (fail closed)**.
     - `division` (complete matrix, all unlisted pairs fail closed):
       - Same `CountUnit` / same `CountUnit` → `metric_unit` in `{RATIO, PERCENTAGE}`; `_validate_scope_pair()`.
       - Same `MetricUnit` / same `MetricUnit` → `metric_unit` in `{RATIO, PERCENTAGE}`; `_validate_scope_pair()`.
       - `CountUnit` / dimensionless `MetricUnit` (`SCALAR_VALUE`, `RATIO`, `PERCENTAGE`) → `metric_unit` equals the `CountUnit`; `_validate_single_scope(left)` + reject conflicting non-null `right.association_scope`.
       - Dimensionless `MetricUnit` / `CountUnit`, different `CountUnit`s, `CountUnit` / non-dimensionless `MetricUnit`, different `MetricUnit`s, non-dimensionless `MetricUnit` / `CountUnit` → **rejected (fail closed)**.
     - `ratio` (complete matrix, all unlisted pairs fail closed):
       - Same `CountUnit` / same `CountUnit` → `metric_unit="RATIO"`; `_validate_scope_pair()`.
       - Same `MetricUnit` / same `MetricUnit` → `metric_unit="RATIO"`; `_validate_scope_pair()`.
       - Different `CountUnit`s, different `MetricUnit`s, `CountUnit` vs `MetricUnit`, missing/conflicting provenance → **rejected (fail closed)** even when `metric_unit="RATIO"`.
   - **Constant-based (`left_ref` + numeric non-bool `constant`):**
     - `addition` / `subtraction` / `multiplication` / `division`: requires known, non-conflicting `left_ref` provenance, `_validate_single_scope(left)`, and `metric_unit` equal to the operand's unit (`left.count_unit or left.metric_unit`). Zero-denominator handling for `division` remains a QA-3 runtime responsibility.
     - `ratio` / `percentage_change`: **explicitly rejected (fail closed)** because a numeric constant carries no unit provenance or comparison baseline.
   - `left_ref`/`right_ref` are also checked by `security.py` against SQL/ORM/call syntax.
9. **COMPARE provenance resolution (QA2-16, QA2-FINAL-03/09)**: `_resolve_unit_metadata()` resolves `count_unit`, `metric_unit`, and `association_scope` **independently** across pass-through ops (`rank`, `sort`, `limit`, `having`), preserving inherited components and rejecting conflicts, missing units, count-vs-metric comparisons, and mismatched/missing required scopes. End-to-end 8-node chain `SCAN -> AGGREGATE A -> HAVING -> LIMIT -> SORT -> RANK -> COMPARE <- AGGREGATE B` verified via `compile_plan()`.

## 11. Final Contract Cleanup (Post-`3181526`)

1. **GROUP schema propagation**: `_infer_projected_schema()` returns `tuple(group_by)` for valid non-empty `GROUP` lists (allowing `SORT` on grouped fields while rejecting discarded non-grouped fields).
2. **Per-operation allowed args (`OP_ALLOWED_ARG_KEYS`)**: `validators/structural.py` rejects non-null arguments not belonging to the node's operation while preserving explicit `null` unused keys for flat Ollama JSON Schema compatibility.
3. **Cumulative traversal depth**: `_infer_traversal_depth()` sums `TRAVERSE` depths across upstream DAG dependencies, adds `+1` for each relationship-based `JOIN` over the maximum upstream branch depth (without blindly summing independent branches), propagates unchanged through other non-`TRAVERSE` nodes, and rejects cumulative depth `> MAX_TRAVERSAL_DEPTH` (`2`) on both `TRAVERSE` and `JOIN`.
4. **Non-answerable empty plans**: `OUT_OF_DOMAIN`, `IN_DOMAIN_UNAVAILABLE_DATA`, `IN_DOMAIN_RESTRICTED_NON_PUBLIC`, and `IN_DOMAIN_RESTRICTED_SENSITIVE` require `nodes=[]` and `output_node_id=None`.
5. **RelativeDateWindow, finite floats, UUIDs, blank semantics, relationship & field cleanup**: Enforced as documented in Sections 3 and 4.

## 12. Deferred to Later Milestones

- **QA-3:** Entity resolution, Django ORM query execution, runtime timeouts/budgets, hybrid retrieval threshold calibration.
- **QA-4:** Domain gate agent, LLM planner, adaptive orchestration, conversational replanning, v2 APIs.
- **QA-5:** Evidence builder, answer generator, answer verifier, generic frontend rendering.
