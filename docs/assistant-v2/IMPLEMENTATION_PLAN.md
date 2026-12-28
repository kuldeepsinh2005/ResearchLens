# ResearchLens Q&A v2 — Authoritative Implementation Plan

**Project:** ResearchLens  
**Feature:** General-purpose Natural Language Question Answering  
**Plan Version:** 1.0  
**Status:** Approved architectural direction; implementation pending  
**Implementation Packages:** QA-0 through QA-7

---

# 1. Project Objective

ResearchLens Q&A v2 aims to build a general-purpose natural-language question-answering system over the ResearchLens domain.

The system must handle arbitrary, previously unseen natural-language questions that can be answered using available ResearchLens data.

This is NOT a collection of predefined question handlers, regex-based question templates, hardcoded analytics patterns, or patches for individual failed questions.

The system must understand natural language, construct composable query plans, execute reusable operations against ResearchLens data, and generate evidence-grounded answers.

Examples of questions are evaluation cases, not the complete definition of supported functionality.

The system should support unfamiliar wording, complex combinations of conditions, relational queries, analytical queries, comparisons, rankings, multi-hop relationships and conversational follow-ups.

When information is unavailable, ambiguous, restricted or outside the domain, the system must communicate that accurately rather than fabricate answers.

# 2. Architectural Principles

1. LLM handles natural-language understanding, planning and answer synthesis.
2. Django is the authority for business logic, permissions, data access and execution.
3. PostgreSQL is the canonical source of truth.
4. Query IR must be composable and sufficiently expressive for unseen question combinations.
5. Operations must be reusable rather than tied to individual question types.
6. All model-generated plans must undergo strict structural and semantic validation.
7. No arbitrary SQL, Python execution or unrestricted ORM access from model output.
8. All factual answers must be grounded in database evidence.
9. Semantic suggestions must remain separate from factual evidence.
10. Existing v1 must remain operational during v2 development.
11. Local Ollama inference is the initial model strategy.
12. No unnecessary infrastructure, dependencies or migrations.

# 3. High-Level Architecture

React frontend
    |
Django Assistant API
    |
Session Context and Domain Understanding
    |
LLM Planner / Agent Orchestrator
    |
Query IR Schema and Semantic Validator
    |
Query IR Compiler
    |
General Query Execution Engine
    |
    +-- Entity Resolution
    +-- Relationship Registry
    +-- Relational Operations
    +-- Analytics Operations
    +-- Hybrid Retrieval
    |
PostgreSQL / Django ORM
    |
Typed Results and Provenance
    |
Evidence Builder
    |
Answer Generator
    |
Answer Verifier
    |
Grounded Natural-Language Response

Ollama provides inference. Django controls all database execution, visibility, permissions and result validation.

FastAPI may be reused for stateless NLP inference where appropriate, but must not become a separate database execution authority.

# 4. Query IR Design

## 4.1 Objective

The Query Intermediate Representation is the central contract between natural-language planning and deterministic execution.

It must represent what needs to be computed, not which predefined question category was detected.

It should use a typed declarative DAG with:

- Unique operation IDs.
- Operation names.
- Explicit input dependencies.
- Typed arguments.
- Output types.
- Result semantics.
- Execution metadata.
- Provenance.

Plans must support independent branches and explicit dependencies.

## 4.2 General Operation Vocabulary

The initial operation vocabulary should include:

### Source operations
- scan
- resolve_entity
- search

### Relational operations
- filter
- traverse
- join
- project
- distinct
- group
- set_operation

### Analytical operations
- aggregate
- having
- rank
- compare
- compute
- sort
- limit

### Evidence operations
- get_details
- explain_result

These are general reusable primitives, not predefined question handlers.

Their contracts must support composition into previously unseen combinations.

## 4.3 Expression System

Support typed predicate expressions:

- eq, neq
- gt, gte
- lt, lte
- in, not_in
- between
- contains
- starts_with
- is_null, is_not_null
- AND, OR, NOT

Support aggregation expressions:

- count
- count_distinct
- sum
- average
- minimum
- maximum

Support derived expressions:

- addition
- subtraction
- multiplication
- division
- ratio
- percentage_change

Only approved fields, operators and expressions may be used.

No arbitrary Python expressions or SQL fragments.

## 4.4 Type System

Initial result types:

- EntitySet
- RecordSet
- RelationshipSet
- GroupedResult
- AggregateResult
- RankedResult
- ScalarResult
- ComparisonResult
- SuggestionSet
- ResolutionResult

Every operation must declare accepted input types and output type.

Invalid type combinations must be rejected before execution.

Semantic suggestions must never be treated as factual records for aggregations or relationship claims.

## 4.5 Relationship Registry

Relationship traversal uses a hybrid approach:

- LLM specifies the intended relationship.
- Executor resolves the relationship path using the domain registry.
- Executor validates the complete traversal.
- Only registered relationships can be traversed.

Each relationship definition must describe:

- Source entity.
- Target entity.
- Direction.
- Cardinality.
- ORM implementation.
- Visibility requirements.
- Identity semantics.
- Deduplication rules.
- Traversal restrictions.

The planner must never provide arbitrary ORM lookup paths.

## 4.6 Count and Ranking Semantics

Every count must have an explicit unit.

Examples:

- Unique publications.
- Listed author slots.
- Distinct authors.
- Faculty members.
- Faculty associations.
- Collaboration pairs.
- Shared publications.

Ranking must preserve genuine ties.

Use deterministic secondary ordering for display only, never to break genuine ties.

Unknown publication years must be excluded from year-based calculations, with the excluded count disclosed when available.

## 4.7 Entity Resolution Policy

Use best-match resolution with confidence safeguards.

Resolution outcomes:

- EXACT
- NORMALIZED
- HIGH_CONFIDENCE
- AMBIGUOUS
- SUGGESTED
- NOT_FOUND

Consider name normalization, honorifics, initials, token ordering, aliases, fuzzy matching and contextual evidence.

Automatically select a candidate only when confidence and candidate separation are sufficient.

Disclose interpretations when a non-exact best match is selected.

Ask for clarification when candidates are similarly likely or confidence is insufficient.

Thresholds must be calibrated empirically.

## 4.8 Provenance

Every executed operation must produce a provenance envelope containing:

- Operation ID.
- Operation type.
- Result type.
- Status.
- Source record IDs.
- Applied filters.
- Visibility scope.
- Count unit.
- Association scope.
- Match quality.
- Data completeness.
- Requested and actual record counts.
- Truncation information.
- Execution duration.

Provenance supports evidence construction, answer verification, evaluation and debugging.

# 5. ResearchLens Domain and Visibility

The implementation must inspect and follow the actual existing Django models.

The established logical entities include:

- User
- Department
- FacultyProfile
- Publication
- PublicationAuthor
- Other relevant domain entities supported by the repository.

Important semantic distinctions:

1. A listed author is not necessarily a DDU faculty member.
2. A faculty association is distinct from a listed authorship entry.
3. External authors on already-public publications remain visible without a DDU faculty account.
4. Pending, rejected and removed faculty associations must not be represented as approved public associations.
5. Public publication visibility must follow the actual active, approved and non-removed association rules.
6. Every operation must independently enforce the caller's permitted visibility.

Do not assume model fields or database semantics without inspecting the repository.

# 6. Execution Strategy

The agent supports three strategies:

### Direct execution
For genuinely simple deterministic operations that do not require language interpretation.

### Planned execution
The LLM constructs one complete composable Query IR plan, which is validated and executed.

### Adaptive execution
Intermediate results determine whether further planning or execution is necessary.

Adaptive execution must not be limited to error cases. It should support legitimate data-dependent planning.

Conversational replanning and within-request adaptive replanning are separate mechanisms.

For every new conversational question:

1. Interpret the new question using relevant conversation history.
2. Generate a fresh Query IR plan.
3. Revalidate referenced entities and UUIDs.
4. Recheck authorization and visibility.
5. Execute the new plan.

Previous query state must not automatically become the next execution plan.

# 7. Module Responsibilities

The new implementation should use `core-backend/assistant/` as its package root.

The exact file structure may be refined after repository inspection without changing the approved architecture.

### Configuration
Centralize model configuration, timeouts, budgets and runtime settings.

### Core IR
Define query plans, expressions, result types and provenance contracts.

### Schema and validation
Validate JSON structure, semantic types, node references, relationships, fields and execution budgets.

### Compiler
Compile validated IR into an internal execution graph.

### Domain gate
Distinguish answerable, restricted, unavailable and out-of-domain requests.

### Planner
Interpret natural language and construct composable query plans using the operation and domain registries.

### Agent
Orchestrate direct, planned and adaptive execution with bounded retries and budgets.

### Domain registry
Define allowed entities, fields and relationships.

### Entity resolver
Resolve faculty, publication, author, venue and other supported entity references.

### Query engine
Execute validated operations through Django ORM.

### Relational engine
Implement filtering, joins, traversal, projection, grouping, distinct and set operations.

### Analytics engine
Implement aggregation, ranking, comparison and derived calculations.

### Retrieval engine
Integrate PostgreSQL FTS, pgvector and existing hybrid retrieval.

### Result system
Return typed results with explicit statuses and provenance.

### Evidence builder
Convert factual execution results into bounded evidence.

### Answer generator
Generate understandable answers using only supplied evidence.

### Answer verifier
Validate citations, numbers, relationships, names, rankings, comparisons and other factual claims.

### Session management
Validate conversation context and references while preserving fresh replanning for each turn.

### API
Provide v2 plan and ask endpoints without disrupting v1.

### Frontend
Support generic answers, citations, tables, interpretation, clarification, completeness notices and safe execution traces.

# 8. Error Handling

Keep these states distinct:

- OK
- EMPTY
- AMBIGUOUS
- PARTIAL_DATA
- FAILED

Do not treat execution failures as empty results.

Do not use semantic suggestions to fabricate factual answers.

Do not expose restricted records through error messages or clarification responses.

# 9. Security Requirements

- No LLM-generated SQL execution.
- No arbitrary Python execution.
- No unrestricted ORM field paths.
- No unrestricted relationship traversal.
- No model-controlled writes.
- No bypass of Django permissions.
- Revalidate carried-over identifiers.
- Protect against prompt injection in retrieved content.
- Keep private account information and credentials restricted.
- Bound execution time, records, context and agent iterations.
- Keep internal prompts and stack traces out of public API responses.

# 10. Frontend and API

Proposed endpoints:

- POST /api/v1/assistant/v2/plan/
- POST /api/v1/assistant/v2/ask/

Preserve existing v1 endpoints during development.

The frontend must use generic response rendering rather than question-specific UI components.

Session context remains in-memory unless a separately approved requirement changes this.

# 11. Evaluation

Establish the v1 baseline before evaluating v2.

Initial evaluation dataset: 60–70 carefully constructed questions.

Expand towards 150–200 diverse questions.

Test:

- Unseen natural-language formulations.
- Complex conditions.
- Relational questions.
- Multi-hop relationships.
- Aggregations.
- Rankings and ties.
- Comparisons.
- Derived metrics.
- Ambiguous entities.
- Typographical errors.
- Follow-ups.
- Unavailable information.
- Restricted information.
- Out-of-domain questions.
- Adversarial requests.
- Unseen combinations of operations.

Measure separately:

- Intent accuracy.
- Entity resolution accuracy.
- Plan structural validity.
- Plan semantic correctness.
- Execution accuracy.
- Retrieval recall.
- Aggregation accuracy.
- Relationship accuracy.
- Citation precision.
- Answer correctness.
- Follow-up accuracy.
- Security correctness.
- Latency.

A structurally valid but semantically incorrect plan is a failure.

# 12. Implementation Roadmap

These work packages are nested inside the existing ResearchLens Q&A milestone. They do not replace or renumber the established project roadmap.

## QA-0 — Architecture and Runtime Foundation

Repository audit only.

Inspect v1, Django models, relationships, visibility, retrieval, embeddings, Ollama, Docker, frontend, tests and configuration.

No implementation changes.

Exit: evidence-based repository and architecture audit.

## QA-1 — Evaluation Harness and v1 Baseline

Create evaluation dataset, reference-result checks and v1 accuracy/latency report.

Exit: reproducible baseline.

## QA-2 — General Query IR and Domain Model

Implement typed IR, expressions, relationship registry, entity/field registry, schemas, validation, compiler and budgets.

Exit: complex unseen operation combinations can be represented and validated.

## QA-3 — Entity Resolution, Retrieval and Query Execution

Implement entity resolution, generic relational operations, analytics, retrieval integration and typed provenance-aware results.

Exit: reusable operations execute correctly against ResearchLens data.

## QA-4 — Domain Understanding and Adaptive Agent

Implement domain classification, natural-language planning, agent orchestration, adaptive execution, conversational replanning and v2 APIs.

Exit: unseen natural-language questions produce semantically appropriate plans.

## QA-5 — Evidence, Verification and Frontend

Implement evidence construction, answer synthesis, claim verification and generic frontend rendering.

Exit: answers are grounded and correctly presented.

## QA-6 — Benchmarking and Hardening

Evaluate generalization, retrieval, local models, security and latency.

Exit: evidence-backed quality report.

## QA-7 — Cutover and Documentation

Promote v2 only after acceptance, retain rollback, run regression tests and update documentation.

Exit: reliable v2 implementation and full regression success.

# 13. Implementation Governance

The following rules apply to every QA work package.

1. Read this implementation plan before beginning work.
2. Implement only the explicitly authorized work package.
3. Do not silently change the approved architecture.
4. Do not skip or renumber work packages.
5. Do not introduce question-specific handlers.
6. Do not expand scope without approval.
7. Inspect existing code before modifying it.
8. Preserve existing user changes and v1 functionality.
9. Provide evidence for repository-specific claims.
10. Run targeted tests and report exact outcomes.
11. Report architectural conflicts rather than independently redesigning the plan.
12. Wait for explicit approval before starting the next work package.

If a genuine technical blocker requires an architectural change, explain the evidence, impact and smallest necessary correction, then wait for approval.

The implementation plan may be revised only through an explicitly approved change.

---

**End of authoritative implementation plan.**