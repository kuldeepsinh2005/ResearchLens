# ResearchLens — Implementation Status (v2.1)

## Current phase

**Modules 1–7 + Batch 1 (Phases 0–3: Faculty Scraper, Idempotent Seeding, Researcher Identity) complete — Ready for Batch 2.**

This status reflects the current repository progress reported on 2026-12-11. Update this file whenever implementation work is completed.

## Completed

- [x] **Architecture alignment:** Django + DRF is the sole backend and schema owner; PostgreSQL 16; React + JavaScript + Vite + Tailwind; Docker Compose services `db`, `backend`, `frontend`.
- [x] **Module 1 — Five-table core schema, alignment, JWT auth & RBAC:**
  - `Department`, `User`, `FacultyProfile`, `Publication` (including `normalized_doi` partial uniqueness, `normalized_title`, `(normalized_title, publication_year)` index, bulk-safe normalization, and `GOOGLE_SCHOLAR` choice), and `PublicationAuthor`.
  - Applied incremental migration `publications.0003_publication_normalization_and_google_scholar` against PostgreSQL 16.
  - Authentication endpoints: `POST /api/v1/auth/login/`, `POST /api/v1/auth/refresh/`, `GET /api/v1/auth/me/`.
  - Server-side RBAC permission classes: `IsFaculty`, `IsDeptAdmin`, `IsSuperAdmin`, `IsDeptAdminOrSuperAdmin` (with `Publication` department resolution), `IsFacultyOwner`, `IsAssociatedFaculty`.
- [x] **Module 2 — Department and faculty administration APIs:**
  - Department management (`/api/v1/departments/`): `SUPER_ADMIN` CRUD/activate/deactivate; `DEPT_ADMIN` read-only for own department; `FACULTY` denied (`403`).
  - Faculty onboarding & administration (`/api/v1/admin/faculty/`): atomic `User` + `FacultyProfile` creation, `DEPT_ADMIN` department derivation from `request.user.department_id`, admin-controlled updates, and synchronized `deactivate`/`reactivate` preserving historical publications and associations.
- [x] **Module 3 — Faculty profile and directory APIs:**
  - Self-service profile (`GET`/`PATCH /api/v1/faculty/me/`): `request.user`-resolved, strict `qualifications` and `research_interests` allowlist (`400` atomic rejection on protected fields), `401`/`403`/`404` authorization matrix.
  - Public active directory (`GET /api/v1/faculty/`, `GET /api/v1/faculty/<uuid:pk>/`): `AllowAny`, strictly filtered by `FacultyProfile.is_active=True`, `User.is_active=True`, and `Department.is_active=True`, with `?department=` (code or UUID) filtering and public-safe department/profile fields only.
- [x] **Module 4 — Publication repository and association APIs:**
  - Public repository (`GET /api/v1/publications/`, `GET /api/v1/publications/<uuid:pk>/`): ordered by `-publication_year`, `-created_at` with ordered public-safe author names (`author_position` ascending, no private status/ID leakage; `DELETE` disallowed with `405`).
  - Shared metadata editing (`PATCH /api/v1/publications/<uuid:pk>/`): `IsAssociatedFaculty` (any existing `PublicationAuthor` association regardless of status/removal), strict editable allowlist, recalculates `normalized_doi` and `normalized_title`, sets `last_updated_by = request.user`.
  - Public faculty profile publications (`GET /api/v1/faculty/<uuid:pk>/` & `GET /api/v1/faculty/<uuid:pk>/publications/`): shared visibility helper filtering strictly to `approval_status == "APPROVED"` and `is_removed == False`.
  - Independent faculty association management (`GET /api/v1/faculty/me/publications/` and `POST /api/v1/publications/<uuid:pk>/association/{approve,reject,remove,restore}/`): atomic `select_for_update()` transitions affecting only the caller's association.
- [x] **Pre-Module 5 Audit Remediation (Modules 1–4):**
  - Scoped `DepartmentViewSet.get_queryset()` and `AdminFacultyViewSet.get_queryset()` by `request.user.department_id` for `DEPT_ADMIN` across all actions.
  - Updated `object_in_department()` in `accounts/permissions.py` to resolve `User.faculty_profile.department_id` safely and updated `IsAssociatedFaculty` docstring.
  - Normalized all 7 nullable `FacultyProfile` text fields (`""`/whitespace → `None`, lowercase `institutional_email`) in `FacultyProfile.clean()`.
  - Added `transaction.atomic()` + constraint-specific `IntegrityError` → `400 ValidationError` handling for department `code`, onboarding `email`, and publication `normalized_doi` collisions.
  - Added `publication_year >= 1` validation, global DRF `PageNumberPagination` (`PAGE_SIZE = 20`), direct `normalized_title`/`normalized_doi` write protection + `0004_alter_publication_normalized_title`, and omitted `metadata_source` from `PublicPublicationSerializer`.
- [x] **Module 5 — Manual publication submission & metadata enrichment:**
  - Metadata enrichment (`POST /api/v1/publications/enrichment/search/`): `IsFaculty`-protected Crossref and OpenAlex clients (`publications/providers.py`, `timeout=8.0`, polite `mailto` settings) normalizing candidates into the `Publication` vocabulary (`paper_url` preferring landing URL with `https://doi.org/<normalized_doi>` fallback for OpenAlex) without DB writes and isolating provider failures/timeouts.
  - Manual submission (`POST /api/v1/publications/manual-submit/`): `IsFaculty`-protected `request.user`-resolved submission routing non-null `existing_publication_id` to Workflow A (transactional `select_for_update()` reuse of existing canonical publications, external-slot linking, sequential append, and preservation of existing `approval_status`/`is_removed`) and null/omitted `existing_publication_id` to Workflow B (new canonical publication creation with `normalized_doi` and `normalized_title + publication_year` duplicate checks, ordered sequential `1..N` author validation, `APPROVED` for submitter / `PENDING` for DDU co-authors / `NULL` for external authors, and exact PostgreSQL `diag.constraint_name` `IntegrityError` handling).
- [x] **Module 6 — Publication discovery & faculty confirmation:**
  - Discovery preview (`POST /api/v1/discovery/preview/`) and import (`POST /api/v1/discovery/import/`): `IsFaculty`-protected, `request.user.faculty_profile`-resolved endpoints supporting mutually exclusive `bibtex` (via `bibtexparser` + brace-aware author splitting) and structured `records` JSON inputs.
  - Matching & classification (`publications/discovery.py`): reuses `normalize_doi()` and `normalize_title()` for `EXACT_DOI_MATCH`, `TITLE_YEAR_CANDIDATE` (requiring explicit `confirmed_matches`), `NEW`, and `INVALID` per-item validation without fuzzy matching, auto-merging, or DB writes during preview.
  - State preservation & per-record transactions: per-item `transaction.atomic()` + `select_for_update()` + exact `diag.constraint_name` `IntegrityError` handling, request-wide pre-validation of confirmation maps (`confirmed_matches`, `author_positions`) and UUID syntax before writes, model-aligned field-length validation (`author_name` ≤ 200, `publisher` ≤ 200, `venue_name` ≤ 350), explicit `faculty_profile_id` identity confirmation across `NEW`/`EXACT_DOI_MATCH`/`TITLE_YEAR_CANDIDATE`, and item-level `ValidationError` isolation. Creates new canonical records with `metadata_source = GOOGLE_SCHOLAR`, creates `PENDING` associations only when author position / faculty ID is explicitly confirmed (external authors `faculty=None, approval_status=None`), never infers faculty from names, and preserves existing `APPROVED`, `REJECTED`, `PENDING`, `is_removed`, author order, and canonical metadata on repeated imports.
- [x] **Module 7 — Search, filtering, and frontend integration:**
  - Public department listing (`GET /api/v1/departments/`): `AllowAny` read-only access returning `is_active=True` departments via `PublicDepartmentSerializer` (`id`, `code`, `name`), while `SUPER_ADMIN` and `DEPT_ADMIN` retain their full/department-scoped administrative views and write permissions remain strictly restricted.
  - Publication repository search (`GET /api/v1/publications/`): service-layer filtering via `filter_public_publications_queryset()` supporting `q` (`title`, `normalized_title`, `doi`, `normalized_doi`, `authors__author_name`), `year`, `year_from`, `year_to` (with HTTP `400` validation for invalid/conflicting year combinations), `venue_type` (validated against `VenueType`), `department` (UUID or code, requiring `APPROVED`, `is_removed=False`, active faculty/user/department), and `faculty` (validated UUID with same visibility/active enforcement).
  - Faculty directory search (`GET /api/v1/faculty/`): `q` partial search across `full_name`, `designation`, and `research_interests`, combined with `?department=` and active faculty/user/department exclusions.
  - React + Vite + Tailwind frontend (`frontend/src/`): centralized API client (`api/client.js` with `VITE_API_BASE_URL || VITE_API_URL` and single-flight JWT refresh), `AuthContext`, role-aware `Layout` & `ProtectedRoute`, Public Faculty Directory (`/`), Faculty Profile (`/faculty/:id`), Publications Repository (`/publications`), Publication Detail (`/publications/:id`), Login (`/login`), Faculty Workspace (`/faculty-workspace` for association actions, shared metadata editing, profile settings, Crossref/OpenAlex enrichment, manual submission, and BibTeX/JSON discovery preview & import), and Admin Workspace (`/admin` for `DEPT_ADMIN` and `SUPER_ADMIN`).
- [x] **Batch 1 — Phases 0–3 (Faculty Scraper, Initial Seeding & Researcher Identity):**
  - **Phase 0 (Audit):** Verified `core-backend/` structure (`accounts`, `departments`, `faculty`, `publications`, `config`), five-table schema, `UserManager`, and absence of `openalex_id` on `FacultyProfile`.
  - **Phase 1 (`scripts/faculty_scraper/`):** Implemented standalone DDU faculty scraper (`scraper.py`, `extractors.py`, `normalizers.py`, `validators.py`, `exporters.py`, `README.md`) exporting `faculty_seed.json`, `faculty_seed.csv`, and `faculty_seed_report.json` (recording `input_file` and `--base-url` traceability) with strict Google Scholar hostname validation, institutional-host-matched official profile URL classification (`www`/non-`www`), strict email boundary regex, ISO 7064 MOD 11-2 ORCID checksum validation, zero DB writes, and `9/9` offline `pytest` tests passing.
  - **Phase 2 (`faculty/management/commands/import_faculty.py`):** Implemented idempotent seeding command with `--dry-run`, `--default-password` (validated non-empty and >= 8 chars), per-record `transaction.atomic()`, `UserManager.create_user()` hashing, inactive department rejection, duplicate normalized email conflict exclusion within the seed file, password/role/department preservation on re-import, and safe optional metadata backfill.
  - **Phase 3 (`faculty/models.py`, `faculty/identifiers.py`, `faculty/serializers.py`, `faculty/views.py`, `faculty/urls.py` & frontend):** Added `FacultyProfile.openalex_id` via migration `faculty.0002_facultyprofile_openalex_id`, `full_name`/`designation` whitespace normalization in `FacultyProfile.clean()`, ORCID (ISO 7064 MOD 11-2 checksum), OpenAlex (`A<digits>`), and Google Scholar (`scholar.google.*/citations?user=`) normalizers/validators, self-service & admin identifier updates, non-mutating `POST /api/v1/faculty/me/identifiers/verify/` and `POST /api/v1/admin/faculty/<id>/verify-identifier/` (`VERIFIED_MATCH`, `UNCERTAIN_MATCH`, `NOT_FOUND`, `LOOKUP_FAILED`) for OpenAlex and ORCID, and frontend identifier editing/verification in `FacultyWorkspacePage.jsx`, `AdminWorkspacePage.jsx`, and `FacultyProfilePage.jsx`.
- [x] **Validation:** `manage.py check`, `makemigrations --check --dry-run`, `71/71` backend tests (`accounts`, `departments`, `faculty`, `publications`), `9/9` offline `pytest` scraper tests, and `frontend npm run build` passed.

## Upcoming modules
- Batch 2 — Automated Publication Discovery, Author Matching & Deduplication (planned).

## Explicitly deferred

- Full deduplication workflow (documented separately; implement when scheduled).
- Orphaned-publication cleanup (leave orphaned central records untouched; retain publications with no active/visible faculty associations).
- Any automatic restoration of a faculty-removed association (discovery must preserve `is_removed = TRUE`; only the faculty member can restore).
- Fuzzy title matching and automatic merging.
- FastAPI or a separate AI/NLP service.
- Redis, Celery, background workers.
- `pgvector`, `pg_trgm`, embeddings, semantic search, and LLM question answering.
- Citation counts, H-index, analytics dashboards, and advanced research insights.
- `PublicationChangeRequest`, `AuditLog`, `LEGACY_IMPORTED`, source-provenance/history tables, and other extra workflow tables.

Do not mark deferred work as completed or add it to a module without explicit agreement.
