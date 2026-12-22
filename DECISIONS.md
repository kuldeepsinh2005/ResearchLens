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
| 2026-12-10 | Defer Redis/Celery, `pgvector`, `pg_trgm`, embeddings, semantic search, LLM Q&A/RAG, citation metrics, and extra workflow/audit tables. | Avoids premature infrastructure and keeps focus on core repository correctness. |
| 2026-12-11 | Implement 4-tier deduplication classifier and `SUPER_ADMIN`-confirmed `POST /api/v1/publications/merge/` within the 5-table schema. | Enables safe, state-preserving merges while prohibiting automatic fuzzy merging. |
| 2026-12-14 | Permit a stateless, optional FastAPI NLP helper (`nlp-service`, internal port `8001`) called by Django over HTTP with deterministic fallback. | Provides advisory author-matching and topic-extraction suggestions with zero DB credentials or canonical DB access. |
| 2026-12-16 | Separate Unclaim/Reject (release slot + record structured `unclaimed_faculty_ids` suppression) from Hide (`is_removed=True`), with original-position-only `re-add/` and unclaimed-slot `correct-position/`. | Prevents discovery from re-attributing rejected/unclaimed papers while keeping hidden papers owned; avoids extra tables (`PublicationAuthor.unclaimed_faculty_ids` + `updated_by` only). |
| 2026-12-17 | Restrict canonical publication metadata edits (`PATCH /api/v1/publications/<pk>/` and `/admin/<pk>/`) to `DEPT_ADMIN` (department-exclusive: ≥1 linked faculty in admin's dept, 0 in other depts) and `SUPER_ADMIN` (supersedes 2026-12-09 faculty metadata editing). | Protects shared canonical metadata and author lists from conflicting co-author edits; faculty retain self-service association lifecycle actions (`approve`, `reject`, `remove`, `restore`, `unclaim`, `re-add`, `correct-position`). |
| 2026-12-17 | Admin release, reassign, and swap record `UNCLAIMED` suppression on vacated source slots, while `get_faculty_dismissed_queryset()` excludes publications where the faculty already holds another association (`Exists`/`OuterRef`). | Prevents discovery from restoring old vacated slots while avoiding misleading "Rejected & Unclaimed" entries after admin position corrections. |
| 2026-12-22 | Phase 4A.5.3 repository-wide duplicate scan accepts the existing `MAX_CANDIDATES = 100` per-source DB cap as an MVP trade-off with deterministic lower-UUID pair ownership and signed stateless `continuation_token` binding `scan_run_id`, `scan_started_at`, `updated_after`, and `dry_run`. | Avoids a scan-state table or background queue; discovery is bounded and best-effort rather than mathematically exhaustive if a publication exceeds 100 asymmetric candidate hits. |

## Superseded Proposals

Earlier proposals describing FastAPI with direct read-only PostgreSQL access, asymmetric JWT sharing with FastAPI, `LEGACY_IMPORTED`, `PublicationChangeRequest`, `AuditLog`, `pgvector`, `pg_trgm`, and additional ingestion/provenance tables remain superseded and must not be implemented without explicit approval.
