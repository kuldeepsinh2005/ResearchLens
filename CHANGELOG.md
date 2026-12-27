# ResearchLens — Changelog

> **Historical Snapshot (through 2026-12-17, baseline `4a9b3a1`):** Entries after Batch 2 Remediation 2 (including Phase 4A.4/4A.5, enrichment retries, and LLM Q&A Steps 1–7 through `a3378e7`) are tracked in `git log`, `IMPLEMENTATION_STATUS.md`, and `DECISIONS.md`.

Chronological record of significant implementation milestones, remediations, and architectural updates.

---

## 2026-12-17 — Batch 2 Remediation 2 (`c15a073` + `4a9b3a1`)
- **Files/Modules:** `frontend/src/components/admin/AdminPublicationManagementPanel.jsx`, `core-backend/publications/services.py`, `core-backend/publications/tests_batch2_admin.py`.
- **Summary:**
  - Fixed `AdminPublicationManagementPanel.jsx` so the **Reject** button is shown only for `PENDING` (non-hidden) associations, matching backend `admin_update_association_status()`.
  - Updated `get_faculty_dismissed_queryset()` with `Exists(OuterRef(...))` to exclude publications where the faculty already holds an association at another position, preventing misleading "Rejected & Unclaimed" entries after admin swaps/reassignments without deleting suppression records.
  - Added regression test `test_status_rules_and_dismissed_visibility_after_swap_reassign_release`.
- **Verification:** `manage.py check` (0 issues), `makemigrations --check --dry-run` (no changes), `publications.tests_batch2_admin` (`7/7` OK), full backend suite (`166/166` OK), `frontend npm run build` (`53` modules), `git diff --check` (clean).

## 2026-12-17 — Batch 2 Targeted Remediation (`28e09cb`)
- **Files/Modules:** `core-backend/publications/serializers.py`, `core-backend/publications/services.py`, `core-backend/publications/tests_batch2_admin.py`.
- **Summary:**
  - Added flattened read-only fields (`faculty_id`, `faculty_name`, `department_id`, `department_code`, `faculty_is_active`) to `AdminAuthorSerializer` to match the frontend contract.
  - Preserved `UNCLAIMED` slot suppression on `admin_release_faculty_from_author()`, `admin_reassign_faculty_author()`, and `admin_swap_faculty_authors()`, clearing only the incoming faculty's suppression on destination slots inside `transaction.atomic()`.
  - Added `test_serializer_contract_and_admin_suppression_regression`.
- **Verification:** `manage.py check`, `makemigrations --check --dry-run`, `publications.tests_batch2_admin` (`6/6` OK), full backend suite (`165/165` OK), `frontend npm run build`, `git diff --check`.

## 2026-12-17 — Batch 2: Admin Publication & Author Management (`aee88d8`)
- **Files/Modules:** `core-backend/publications/{services,serializers,views,urls,tests,tests_e2e,tests_phase12,tests_batch2_admin}.py`, `frontend/src/api/client.js`, `frontend/src/components/admin/AdminPublicationManagementPanel.jsx`, `frontend/src/pages/AdminWorkspacePage.jsx`, `frontend/src/components/faculty/MyPublicationsTab.jsx`.
- **Summary:**
  - Implemented `DEPT_ADMIN` (department-exclusive) and `SUPER_ADMIN` canonical publication metadata editing, ordered author-list add/edit/delete/reorder, faculty assign/release/reassign/atomic swap, and admin status transitions (`APPROVE`/`REJECT`/`HIDE`/`RESTORE`).
  - Restricted `PATCH /api/v1/publications/<pk>/` to `IsDeptAdminOrSuperAdmin` and removed the faculty canonical metadata editor from `MyPublicationsTab.jsx`.
  - Mounted `AdminPublicationManagementPanel.jsx` in `AdminWorkspacePage.jsx`.
- **Verification:** `docker compose config --quiet`, `manage.py check`, `makemigrations --check --dry-run`, 5-table schema check, full backend suite (`164/164` OK), `frontend npm run build` (`53` modules), `git diff --check`.

## 2026-12-16 — Batch 1 Association Lifecycle, Follow-up & Remediations (`8c7c52b` .. `4b7b23b`)
- **Files/Modules:** `core-backend/publications/{models,migrations/0005-0006,services,serializers,views,urls,ingestion,tests*}.py`, `frontend/src/components/faculty/{MyPublicationsTab,CorrectAuthorPositionPanel}.jsx`, `frontend/src/pages/PublicationDetailPage.jsx`.
- **Summary:**
  - Separated `unclaim`, `reject` (slot release + structured `unclaimed_faculty_ids` suppression), `remove` (hide), and `restore`.
  - Added `GET /api/v1/publications/my-dismissed/`, original-position-only `POST /api/v1/publications/<id>/association/re-add/`, and unclaimed-slot `correct-position/`.
  - Fixed `MyPublicationsTab.jsx` tab-switching crash when switching from "Rejected & Unclaimed" to other tabs.
- **Verification:** Backend tests, migrations, and frontend build verified at commit time.

## 2026-12-14 — Researcher Identity Discovery, NLP Helper & E2E Acceptance (`e6792b2` .. `1fd2d56`)
- **Files/Modules:** `nlp-service/`, `core-backend/publications/{nlp_client,tests_nlp,tests_phase12,tests_e2e}.py`, `core-backend/faculty/{identifiers,views,serializers}.py`, `frontend/src/components/admin/DuplicateMergePanel.jsx`, `frontend/src/pages/{AdminWorkspacePage,FacultyWorkspacePage,PublicationDetailPage}.jsx`.
- **Summary:**
  - Added stateless FastAPI NLP helper (`nlp-service/` on port `8001`) with strict Django client validation and deterministic fallback.
  - Added `DuplicateMergePanel.jsx`, rich publication detail view, and OpenAlex/ORCID researcher identity discovery (`discover-identifiers/`).
  - Hardened admin publication filtering (`166b6db`) and rejected-while-removed association guards (`4b3bd32`).

## 2026-12-09 to 2026-12-13 — Foundational Modules 1–7, Faculty Scraper, Deduplication & Unified Ingestion
- **Summary:** Established the 5-table PostgreSQL schema, JWT + RBAC, department/faculty admin, public directory/repository, Crossref/OpenAlex enrichment, BibTeX/JSON/OpenAlex discovery, DDU faculty scraper (`scripts/faculty_scraper/`) & `import_faculty` seeder, 5-level author matching, 4-tier deduplication + `SUPER_ADMIN` merge, and unified `ingest_publication_candidate()` pipeline.
