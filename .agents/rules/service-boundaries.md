---
trigger: always_on
---

# ResearchLens — Mandatory Service & Domain Rules (v2.1)

1. **Single Backend and Schema Owner**
   - Django + Django REST Framework (`core-backend`) is the only canonical backend and schema owner.
   - Django owns all PostgreSQL models, migrations, writes, business rules, query orchestration, ORM analytics, citation validation, authentication, and authorization.
   - Core five domain tables: `departments`, `users`, `faculty_profiles`, `publications`, and `publication_authors`. Additional approved implementation tables managed solely by Django migrations are `PublicationDuplicateDecision` (`0008`–`0009`), `EnrichmentRetryState` (`0010`), and `PublicationEmbedding`/`FacultyEmbedding` (`0011`, `pgvector`).
   - FastAPI is permitted only as a stateless, optional NLP helper service (`nlp-service`, internal port `8001`) called by Django with strict response validation and deterministic fallback (including `BAAI/bge-small-en-v1.5` embedding generation). FastAPI must never receive PostgreSQL credentials, access or write the canonical database directly, or own authentication, authorization, or canonical business logic.
   - Local Ollama (`llama3.2:latest`) is permitted only for grounded answer generation called by Django with strict validation and request-scoped citations.
   - Do not introduce a second canonical backend, Redis, Celery, `pg_trgm`, Text-to-SQL, citation metrics, or extra unapproved workflow tables without explicit approval.

2. **Authentication and RBAC**
   - Use email/password authentication with `djangorestframework-simplejwt`.
   - Stored roles are exactly `FACULTY`, `DEPT_ADMIN`, and `SUPER_ADMIN`. `PUBLIC` means unauthenticated read-only access and is never a database role.
   - `FACULTY` users have `User.department_id = NULL`; their department is on `FacultyProfile.department_id`.
   - `DEPT_ADMIN` users require `User.department_id` and are scoped to that department.
   - Never trust frontend-supplied `faculty_id` or `role`; enforce ownership against `request.user`.

3. **Faculty Profile and Departure Integrity**
   - Faculty may update only permitted personal fields, initially `qualifications` and `research_interests`.
   - Designation, department, and activation status are admin-controlled.
   - Never guess or synthesize institutional email addresses.
   - Deactivate departing faculty by setting both user and profile inactive. Do not delete profiles or publication associations.

4. **Canonical Publications and Independent Associations**
   - Each publication is stored once in `publications`; store metadata and external links only, never PDFs.
   - External co-authors have `faculty_id = NULL` and `approval_status = NULL`.
   - DDU faculty associations use `PENDING`, `APPROVED`, or `REJECTED`.
   - Public profile visibility is exactly `approval_status = 'APPROVED' AND is_removed = FALSE`.
   - Removing/restoring a publication changes only the requesting faculty member's association.
   - Rediscovery must not silently change approval or removal state.
   - Any associated faculty member may edit shared publication metadata directly; update `last_updated_by` and `updated_at`.

5. **Discovery and Metadata**
   - Google Scholar is the primary publication discovery source, using permitted faculty exports/imports or authorized providers only. No unauthorized scraping, CAPTCHA bypass, or access-control evasion.
   - OpenAlex and Crossref are secondary sources for metadata retrieval and enrichment.
   - Keep `source_url` (discovery/source page), `paper_url` (actual paper/publisher page), and `metadata_source` (source type) distinct.
   - Normalize DOI for exact matching; use normalized title + year as a confirmation-based fallback. Do not automatically merge uncertain or distinct publication versions.

6. **Implementation Discipline**
   - Implement the agreed requirements; do not silently add tables, services, workflows, or features.
   - Keep core functionality first, with small, testable increments.
   - The detailed deduplication implementation is deferred until explicitly scheduled.
