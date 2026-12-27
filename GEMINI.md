# ResearchLens — Coding Agent Instructions (v2.1)

You are working on ResearchLens, a B.Tech final-year project: a centralized research-publication repository for Dharmsinh Desai University (DDU) faculty.

## 1. Source of truth and conflict handling

Follow these project files:
1. `PROJECT_CONTEXT.md` — product purpose, agreed scope, workflows, and priorities.
2. `.agents/rules/database-schema.md` — authoritative initial five-table logical schema.
3. `.agents/rules/service-boundaries.md` — mandatory backend, security, and domain rules.
4. `DECISIONS.md` — decision history and superseded proposals.
5. `IMPLEMENTATION_STATUS.md` — actual implementation progress.

If an older file, generated plan, code comment, or suggestion conflicts with these current rules, follow the current rules above. Do not silently resolve ambiguity by adding architecture or scope. Ask the user when a decision is genuinely missing.

## 2. Product scope

ResearchLens centralizes DDU faculty profiles and research publication metadata. It is not a paper-hosting platform. Store metadata and external links only; do not upload or store research-paper PDFs.

Core principles:
- One canonical publication row shared by co-authors.
- One independent faculty-publication association per DDU faculty co-author.
- Faculty approval and profile visibility are independent for each faculty member.
- Implement core repository functionality before advanced intelligence or analytics.

## 3. Current technology architecture (synchronized to `a3378e7`)

- Frontend: React, JavaScript, Vite, Tailwind CSS.
- Backend: Python, Django, Django REST Framework.
- Database: PostgreSQL 16 with `pgvector`.
- Authentication: email/password and `djangorestframework-simplejwt`.
- Containers: Docker Compose (`db`, `backend`, `nlp`, `frontend`).
- NLP assistance (optional): Stateless FastAPI helper (`nlp-service` on internal port `8001`), called by Django with strict response validation and deterministic fallback (including `BAAI/bge-small-en-v1.5` 384-dim embeddings); no PostgreSQL credentials or canonical database writes.
- Local LLM inference: Ollama (`llama3.2:latest`) called directly from Django for grounded answer generation with strict request-scoped citation validation.
- Publication discovery: Google Scholar as primary discovery source, through permitted exports/imports or authorized providers.
- Metadata enrichment: OpenAlex and Crossref.

Django remains the sole canonical backend and owns all models, migrations, authentication, authorization, query planning, ORM analytics, business rules, citation validation, and PostgreSQL writes. FastAPI must never have PostgreSQL credentials, direct database access, or canonical business-logic ownership. Do not add a second canonical backend, Redis, Celery, `pg_trgm`, Text-to-SQL, paid external LLM APIs, or additional unapproved containers without explicit user approval. Deployment optimization is not a current priority.

## 4. Database boundary

Core five domain tables (initial schema in `.agents/rules/database-schema.md`):
- `departments`
- `users`
- `faculty_profiles`
- `publications`
- `publication_authors`

Additional approved implementation tables managed solely by Django migrations:
- `PublicationDuplicateDecision` (`publications` migrations `0008`–`0009`)
- `EnrichmentRetryState` (`publications` migration `0010`)
- `PublicationEmbedding` & `FacultyEmbedding` (`publications` migration `0011`, using `pgvector`)

Django models and migrations are the sole schema authority. Do not create extra unapproved tables (e.g., audit logs, change requests, ingestion jobs, persistent chat history, or verification history) without explicit approval.

Refer to `.agents/rules/database-schema.md` for the initial five-table logical design, and inspect `core-backend/*/models.py` and migrations for the complete current schema. Do not revert approved tables/embeddings or independently redesign the schema.

## 5. Roles and authorization

Stored roles:
- `FACULTY`
- `DEPT_ADMIN`
- `SUPER_ADMIN`

Public visitors are unauthenticated read-only users, not a database role.

- Faculty users have `User.department_id = NULL`; department membership is on their faculty profile.
- Department admins require a department scope and must not access or modify other departments.
- Super admins have institution-wide scope.
- Enforce every permission on the backend. Never trust a client-provided role, faculty ID, or ownership claim.
- Faculty may update only permitted profile fields (`qualifications`, `research_interests` initially).
- Admins control designation, department assignment, and activation/deactivation.
- Deactivate rather than delete departing faculty; preserve publication history.

## 6. Publication and association rules

- One shared `Publication` stores metadata.
- `PublicationAuthor` stores ordered authors and DDU faculty associations.
- External authors have `faculty_id = NULL`, `approval_status = NULL`.
- DDU faculty association status is `PENDING`, `APPROVED`, or `REJECTED`.
- A publication is visible on a faculty profile only when `approval_status == APPROVED` and `is_removed == False`.
- A faculty member may approve/reject/remove/restore only their own association.
- Removing a publication never deletes the central record or affects another co-author.
- Any associated faculty member may edit shared publication metadata directly. Update `last_updated_by` and `updated_at`; do not implement an admin change-request workflow.
- Rediscovery must preserve existing approval and removal state.

## 7. Discovery and duplicate prevention

- Google Scholar is the primary discovery source. Use permitted faculty-provided exports/imports or authorized providers only. Never bypass CAPTCHA, access controls, or provider restrictions.
- OpenAlex and Crossref are secondary metadata enrichment sources.
- `source_url` is the discovery/source record URL; `paper_url` is the actual paper or publisher landing page; `metadata_source` records the source type (`GOOGLE_SCHOLAR`, `OPENALEX`, `CROSSREF`, `MANUAL`).
- The schema includes `normalized_doi` and `normalized_title`.
- Full deduplication implementation is deferred until explicitly scheduled. Do not add fuzzy matching, auto-merging, or extra tables as part of unrelated tasks.
- When implemented, DOI exact match comes first; normalized title + year is a candidate requiring confirmation. Never auto-merge uncertain or distinct versions.

## 8. Working style

- Core functionality first.
- Keep code simple, readable, and testable.
- Implement one module at a time.
- Add focused tests for permissions, ownership, lifecycle, and business rules.
- Do not introduce abstractions or dependencies without a concrete need.
- Do not change agreed requirements, schema, or architecture without asking.
- Before coding, inspect the existing repository and current implementation status. Avoid recreating completed work.
- When a task is ambiguous, ask one focused question rather than guessing.
