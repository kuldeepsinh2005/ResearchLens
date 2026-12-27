# ResearchLens — Project Context and Agreed Specification (v2.1)

## 1. Project purpose

ResearchLens is a centralized research-publication repository for Dharmsinh Desai University (DDU) faculty. The initial rollout targets Computer Engineering (CE), while department IDs allow the directory and repository to support additional departments.

The system maintains faculty profiles and publication metadata so users can discover research authored by DDU faculty. It is not a paper-hosting platform.

**Core principle:** one canonical publication record, with one independent faculty-publication association for each DDU faculty co-author.

## 2. Initial scope

### Included (current baseline `a3378e7`)
- Department directory and faculty profiles.
- Faculty onboarding and deactivation/reactivation by authorized administrators.
- Faculty self-service updates to permitted profile fields.
- Central publication repository containing metadata and external links.
- Manual publication submission.
- Publication discovery primarily through permitted Google Scholar exports/imports or authorized providers.
- OpenAlex and Crossref metadata retrieval/enrichment.
- Independent faculty approval/rejection of publication associations.
- Faculty removal/restoration of a publication from their own profile.
- Direct shared metadata editing by authorized users (admin-controlled for canonical edits in Batch 2).
- Duplicate detection, persistent duplicate decisions, and `SUPER_ADMIN`-confirmed merging.
- Search, filtering, and a React frontend.
- Approved Hybrid Search & LLM Q&A (Steps 1–7): `pgvector` embeddings (`BAAI/bge-small-en-v1.5`, 384 dims) stored in PostgreSQL, weighted PostgreSQL FTS, RRF hybrid retrieval, deterministic query planning, ORM analytics, local Ollama (`llama3.2:latest`) answer generation, request-scoped citation validation, semantic-suggestion isolation, and the `/assistant` React UI.

### Excluded / Deferred
- Storing PDFs or full research papers.
- Citation counts, H-index, and citation-metric history.
- Dynamic Text-to-SQL, streaming LLM responses, persistent chat history, and general-purpose chatbot capabilities.
- A general-purpose second backend, direct PostgreSQL access from FastAPI, or a separate NLP database.
- Redis, Celery, background workers.
- `pg_trgm` and automatic fuzzy publication merging.
- `PublicationChangeRequest`, `AuditLog`, `LEGACY_IMPORTED`, and other unapproved workflow tables.

Do not add excluded capabilities without explicit approval.

## 3. Technology stack

- **Frontend:** React + JavaScript + Vite + Tailwind CSS.
- **Backend:** Python + Django + Django REST Framework. This is the only canonical backend (alongside the optional, stateless FastAPI NLP helper documented below).
- **Database:** PostgreSQL 16 with `pgvector` (canonical database). Core 5 domain tables (`departments`, `users`, `faculty_profiles`, `publications`, `publication_authors`) plus approved implementation tables managed solely by Django migrations (`publication_duplicate_decisions` / `0008`–`0009`, `enrichment_retry_states` / `0010`, and `publication_embeddings` / `faculty_embeddings` / `0011`).
- **Local LLM inference:** Ollama (`llama3.2:latest`) called directly from Django with strict JSON validation, evidence grounding, and citation checks.
- **Authentication:** email/password + `djangorestframework-simplejwt`.
- **Containers:** Docker Compose with `db`, `backend`, `nlp`, and `frontend`.
- **NLP assistance (optional):** Stateless FastAPI helper (`nlp-service`, internal port `8001`) with no PostgreSQL credentials, no canonical DB writes, and strict Django validation/fallback (including embedding generation via `BAAI/bge-small-en-v1.5`).
- **Publication discovery:** Google Scholar is the primary discovery source, using permitted faculty exports/imports or authorized providers only.
- **Metadata enrichment:** OpenAlex and Crossref are secondary sources.

Django owns all models, migrations, writes, business rules, query orchestration, analytics, citation validation, and authorization; the FastAPI NLP helper is strictly stateless, optional, and has no PostgreSQL credentials or canonical business-logic ownership. Deployment optimization is not a current priority.

## 4. Roles and permissions

Stored roles:
- `FACULTY`
- `DEPT_ADMIN`
- `SUPER_ADMIN`

Public visitors are unauthenticated read-only users, not a stored role.

### Faculty
Can:
- View their own profile.
- Update permitted personal information, initially qualifications and research interests.
- View their approved, pending, and rejected publication associations.
- Submit a publication manually.
- Approve or reject their own pending publication association.
- Remove a publication from their own profile and restore it later.
- Edit shared metadata for a publication with which they are associated.

Cannot:
- Change designation, department, or account activation.
- Modify another faculty member's profile or association.
- Delete a central publication record.

### Department administrator
Can:
- Create faculty accounts and profiles in their department.
- Update designation and department assignment within authorized scope.
- Activate, deactivate, and reactivate faculty in their department.

### Super administrator
Can:
- Manage departments and institution-wide administrative operations.

All authorization must be enforced server-side. Never rely on frontend visibility or client-supplied ownership identifiers.

## 5. Faculty lifecycle

- A faculty profile belongs to one user and one department.
- Faculty controls only the permitted personal fields.
- Admin-controlled fields include designation, department assignment, and activation.
- On departure, deactivate both the user account and faculty profile.
- Do not delete the profile, publication, or publication-author associations.
- Never guess institutional email addresses.

## 6. Publication model and ownership

The initial database contains exactly five core tables:
1. `departments`
2. `users`
3. `faculty_profiles`
4. `publications`
5. `publication_authors`

See `.agents/rules/database-schema.md` for the authoritative fields, constraints, and indexes.

### Canonical publication
The `publications` table stores one shared record per publication:
- Bibliographic metadata such as title, DOI, abstract, year/date, venue, publisher, and keywords.
- `paper_url`: link to the actual paper or publisher landing page.
- `source_url`: required (`VARCHAR(1000) NOT NULL`), link to the page/source from which the record was discovered, often Google Scholar; use an empty string (`''`) when no external source URL applies.
- `metadata_source`: source type, such as `GOOGLE_SCHOLAR`, `OPENALEX`, `CROSSREF`, or `MANUAL`.
- `last_updated_by` and timestamps.

Store metadata and external links only; no paper files.

### Publication authors and faculty associations
`publication_authors` stores the ordered author list:
- External authors have `faculty_id = NULL` and `approval_status = NULL`.
- DDU faculty associations have `PENDING`, `APPROVED`, or `REJECTED`.
- `is_removed` records whether that faculty member removed the publication from their own profile.
- One faculty association exists per publication/faculty pair.

A publication is visible on a faculty member's public profile if and only if that association is `APPROVED` and `is_removed = FALSE`.

One faculty member's decision never changes another co-author's association or visibility.

## 7. Publication workflows

### Automatic discovery
1. Discover publication records primarily through permitted Google Scholar imports/exports.
2. Use DOI and title/year matching to look for an existing canonical record.
3. Reuse a confirmed existing record or create one central record.
4. Identify possible DDU faculty co-authors.
5. Create independent `PENDING` associations for identified DDU faculty.
6. Each faculty member confirms their own association.
7. A name match alone never makes a paper visible.

### Manual submission
1. Faculty searches the central repository.
2. If the publication exists, they confirm their association and reuse it.
3. Otherwise, attempt Crossref/OpenAlex enrichment where possible.
4. Faculty supplies metadata that is unavailable.
5. Create one canonical publication.
6. The submitting faculty association is `APPROVED` because the faculty member explicitly submitted/confirmed it.
7. Other identified DDU co-authors receive `PENDING` associations.

### Shared metadata editing
Any faculty member associated with a publication may directly edit its shared metadata. The change updates the central publication record and is visible to all associated faculty. Update `last_updated_by` and `updated_at`. The initial version has no change-request or admin-approval workflow for ordinary metadata edits.

### Remove and restore
Removing a paper sets `is_removed = TRUE` only on the requesting faculty member's association. The faculty member may later restore it. Never delete the canonical publication or modify another co-author's association.

## 8. Discovery source rules

- Google Scholar is the primary publication discovery source because it is commonly used by DDU faculty.
- Use faculty-provided exports/imports or authorized providers. Do not perform unauthorized scraping, bypass CAPTCHA, or evade access controls.
- OpenAlex and Crossref are secondary metadata retrieval and enrichment sources.
- Keep the following fields separate:
  - `source_url`: discovery/source page, often Google Scholar.
  - `paper_url`: actual paper or publisher landing page.
  - `metadata_source`: source type used to create/enrich the record.
- A Google Scholar profile match does not by itself prove that every listed paper belongs to the faculty member. Publication-level author matching and faculty confirmation remain necessary.

## 9. Duplicate prevention

The schema includes `normalized_doi` and `normalized_title`:
1. Exact normalized DOI match first.
2. If DOI is unavailable, normalized title + publication year is a candidate for user confirmation.
3. Do not automatically merge uncertain matches.
4. Preserve distinct preprint, conference, and journal versions.
5. Do not create duplicate faculty associations.
6. Rediscovery must preserve existing approval and removal state.

The detailed deduplication feature is documented separately. Its full implementation is deferred until scheduled. Do not implement fuzzy matching or automatic merging as part of unrelated modules.

## 10. Publication lifecycle edge cases

- Orphaned central publication behavior is deferred. Do not clean up or delete orphaned central publication records in the initial build.
- A publication with no remaining active/visible faculty associations remains in the central repository. Current rule: retain it.
- These lifecycle rules do not require additional tables. Do not add tables without explicit user approval.

## 11. Implementation priorities

Follow this order and the live checklist in `IMPLEMENTATION_STATUS.md`:
1. Core foundation, schema, authentication, and RBAC (completed).
2. Department and faculty administration APIs.
3. Faculty profile and directory APIs.
4. Central publication and association APIs.
5. Manual publication submission and metadata enrichment.
6. Google Scholar permitted import/discovery and faculty confirmation.
7. Search, filtering, and frontend integration.

Core functionality takes priority over advanced analytics or AI. Implement one module at a time, with focused tests. Avoid unnecessary abstractions, services, dependencies, and infrastructure.

## 12. Conflict-resolution rule

This specification supersedes older, genuinely superseded proposals that introduced direct read-only PostgreSQL access in FastAPI, asymmetric JWT sharing between services, `LEGACY_IMPORTED`, `PublicationChangeRequest`, `AuditLog`, `pg_trgm`, or other unapproved provenance/ingestion/workflow tables.

Subsequently approved and implemented capabilities — the stateless, DB-free FastAPI NLP helper on port `8001` (Batch 4), `pgvector`, publication and faculty embeddings (`BAAI/bge-small-en-v1.5`, 384 dims), hybrid semantic/FTS retrieval, and local Ollama-based LLM Q&A (`llama3.2:latest`) with request-scoped citation validation (Steps 1–7 through `a3378e7`) — are **no longer superseded proposals** and are part of the current approved architecture. Django remains the sole canonical backend and schema owner.

If a future requirement calls for any genuinely superseded or excluded capability (e.g., direct PostgreSQL access in FastAPI, Redis/Celery, Text-to-SQL, citation metrics, or additional unapproved tables), discuss and approve it explicitly before changing the architecture or schema.
