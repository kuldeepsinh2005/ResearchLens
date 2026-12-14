# ResearchLens — Architectural Decisions Log

This log records decisions agreed for the initial ResearchLens implementation. Newer explicit decisions supersede older entries.

| Date | Decision | Rationale / consequence |
|---|---|---|
| 2026-12-09 | Django + DRF is the sole backend and schema owner. No FastAPI service in the initial architecture (clarified/superseded for the stateless NLP helper on 2026-12-14). | Avoided service and deployment overhead while core repository functionality was built; general-purpose secondary backends remain excluded. |
| 2026-12-09 | PostgreSQL 16 with exactly five core tables: `departments`, `users`, `faculty_profiles`, `publications`, `publication_authors`. | Keeps the initial domain model small and aligned with the agreed workflows. |
| 2026-12-09 | JWT authentication with `djangorestframework-simplejwt`. | Uses the Django backend as the single authentication authority. |
| 2026-12-09 | Roles are `FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN`; public access is unauthenticated read-only. | Keeps public visitors out of the stored role model. |
| 2026-12-09 | One canonical publication record with independent faculty associations. | Prevents duplicated publication metadata and allows each co-author to control their own profile visibility. |
| 2026-12-09 | Association states are `PENDING`, `APPROVED`, `REJECTED`, plus `is_removed`. | No `LEGACY_IMPORTED` state in the agreed initial workflow. Only `APPROVED` and not removed is publicly visible. |
| 2026-12-09 | Associated faculty may directly edit shared publication metadata. | No `PublicationChangeRequest` or admin-approval workflow in the initial version. |
| 2026-12-09 | Google Scholar is the primary publication discovery source; OpenAlex and Crossref are secondary metadata enrichment sources. | Reflects faculty's common use of Google Scholar while keeping provider access compliant. |
| 2026-12-09 | Keep `source_url`, `paper_url`, and `metadata_source` distinct. | Separates discovery provenance, actual paper destination, and metadata-source type. |
| 2026-12-10 | Add `normalized_doi` and `normalized_title` to publication matching support. | Enables exact DOI matching and normalized title/year candidate matching without adding tables. |
| 2026-12-10 | Defer full deduplication workflow implementation. | Document the expected behavior now; implement it when scheduled after core functionality. |
| 2026-12-10 | `publication_year` is required (`INTEGER NOT NULL`). | Every central publication record must have a publication year. |
| 2026-12-10 | `source_url` is required (`VARCHAR(1000) NOT NULL`) with default `''`. | Empty string represents records with no external discovery/source URL. |
| 2026-12-10 | `venue_type` uses Django choices: `JOURNAL`, `CONFERENCE`, `BOOK_CHAPTER`, `PATENT`, `OTHER`. | Keeps the allowed venue categories consistent in application validation. |
| 2026-12-10 | Discovery must preserve `is_removed = TRUE`; only the faculty member can restore their association. | Rediscovery must not override a faculty member's explicit profile-removal decision. |
| 2026-12-10 | Orphaned publication cleanup is deferred; retain publications with no active/visible faculty associations. | Preserve central publication records and avoid premature cleanup rules. No extra tables are needed. |
| 2026-12-10 | Defer Redis/Celery, vector search, embeddings, citation metrics, audit/change-request/ingestion tables. | Avoids premature infrastructure and scope expansion. |
| 2026-12-11 | Implement Batch 2 4-tier deduplication classifier (read-only) and `SUPER_ADMIN`-confirmed `POST /api/v1/publications/merge/` within the 5-table schema (supersedes the 2026-12-10 deferral of deduplication). | Enables duplicate detection and state-preserving merges without adding tables or permitting automatic merging of uncertain/fuzzy matches. |
| 2026-12-14 | Permit a stateless, optional FastAPI NLP helper service (`nlp-service`, internal port `8001`) alongside Django + DRF (clarifies/supersedes the 2026-12-09 blanket FastAPI prohibition for this bounded NLP helper only). | Provides lightweight author-matching and topic-extraction suggestions via Django's HTTP client with strict validation and deterministic fallback. Django remains the sole canonical backend, auth/RBAC authority, and PostgreSQL owner (5 tables unchanged); FastAPI has no DB credentials, no canonical DB access, no persistent state, and no Redis/Celery/pgvector/separate NLP DB. |

## Superseded decisions

The earlier proposal describing FastAPI with direct read-only PostgreSQL access, asymmetric JWT sharing with FastAPI, `LEGACY_IMPORTED`, `PublicationChangeRequest`, `AuditLog`, `pgvector`, `pg_trgm`, and additional ingestion/provenance tables remains superseded and is not part of the architecture (whereas the stateless, DB-free FastAPI NLP helper on port `8001` is approved as of 2026-12-14). Do not implement those superseded items unless they are explicitly reconsidered and approved.
