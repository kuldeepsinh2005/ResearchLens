# ResearchLens — Testing Status

**Last Updated:** 2026-12-18

> Status labels: `NOT_STARTED`, `IN_PROGRESS`, `IMPLEMENTED`, `TESTED`, `DEFERRED`, `BLOCKED`.  
> No test is marked `TESTED` unless executed and observed passing.

---

## 1. Automated Backend Tests (Django + PostgreSQL 16)

| Scenario / Suite | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Full Django backend suite (`docker compose exec -T backend python manage.py test -v 2`) | All unit, API, RBAC, lifecycle, ingestion, NLP-client, E2E, and concurrency tests pass. | `Ran 166 tests in 73.570s` — `OK` (0 failures, 0 errors). | `TESTED` | 2026-12-17 | Executed after final edit of Batch 2 Remediation 2 (`c15a073`). |
| Batch 2 Admin suite (`publications.tests_batch2_admin`) | Authorization/scoping, metadata edit, author CRUD/reorder, assign/release/reassign/swap/status, serializer contract, suppression retention, dismissed exclusion, atomicity, and concurrency pass. | `Ran 7 tests in 5.159s` — `OK`. | `TESTED` | 2026-12-17 | Includes `Batch2AdminConcurrencyTests` (`TransactionTestCase`). |
| Standalone `nlp-service` `pytest` suite (`nlp-service/tests/test_nlp.py`) | `/health/`, `/nlp/author-match/`, `/nlp/extract-topics/` pass. | Not re-run in this documentation session (`6/6` reported passing on 2026-12-14). | `IMPLEMENTED` | — | Django-side `publications.tests_nlp` passed inside the 166-test run on 2026-12-17. |
| Standalone `scripts/faculty_scraper` `pytest` suite | Offline HTML extractor/normalizer/validator tests pass. | Not re-run in this session (`9/9` reported passing on 2026-12-12). | `IMPLEMENTED` | — | `import_faculty` Django management tests ran inside the 166-test suite. |

---

## 2. Frontend Build Verification

| Scenario | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Production Vite bundle (`docker compose exec -T frontend npm run build`) | Zero syntax/import/JSX/CSS build errors. | `✓ 53 modules transformed`, `✓ built in 1.76s` (exit code `0`). | `TESTED` | 2026-12-17 | Run after `AdminPublicationManagementPanel.jsx` fix. |
| Automated frontend unit/UI tests | Component rendering and interaction tests pass. | No test runner configured in `frontend/package.json`. | `NOT_STARTED` | — | UI behavior verified via code inspection + production build; manual browser testing required. |

---

## 3. Django Checks & Migration Consistency

| Check | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| `docker compose exec -T backend python manage.py check` | 0 system check issues. | `System check identified no issues (0 silenced).` | `TESTED` | 2026-12-17 | — |
| `docker compose exec -T backend python manage.py makemigrations --check --dry-run` | No pending model changes. | `No changes detected`. | `TESTED` | 2026-12-17 | Confirms 5-table schema is in sync with migrations. |
| Table inventory (`connection.introspection.table_names()`) | Exactly 5 core app tables (`departments`, `users`, `faculty_profiles`, `publications`, `publication_authors`) plus standard Django auth/session/migration tables. | Verified exact 5 app tables present. | `TESTED` | 2026-12-17 | — |
| `docker compose config --quiet` & `git diff --check` | Valid Compose config and clean diff whitespace. | Both exited `0`. | `TESTED` | 2026-12-17 | — |

---

## 4. Manual Functional Testing

| Scenario | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Admin Workspace -> Publication Management UI (metadata edit, author reorder/add/delete, assign/release/reassign/swap, status button visibility) | **Reject** only appears on `PENDING` non-hidden rows; unclaimed rows show **Assign Faculty**/**Delete** only; mutations update UI cleanly. | Not yet executed in live browser after `c15a073`. | `NOT_STARTED` | — | Pending manual QA walkthrough. |
| Faculty Workspace -> Rejected & Unclaimed after admin swap/reassignment vs full release | Swapped/reassigned faculty do not see false entry; released faculty can re-add original slot. | Automated API tests passed; live browser walkthrough pending. | `NOT_STARTED` | — | Pending manual QA walkthrough. |
| Live external provider smoke check (Crossref, OpenAlex, ORCID, DDU scraper) | Live HTTP responses parse cleanly without timeout errors. | Dependent on external network/API availability; not run in this session. | `NOT_STARTED` | — | Automated suite uses mocked provider responses. |

---

## 5. Permission Testing (Automated)

| Scenario | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Faculty attempting `PATCH /api/v1/publications/<pk>/` or `/api/v1/publications/admin/*` | HTTP `403 Forbidden`. | Verified in `tests.py`, `tests_e2e.py`, `tests_phase12.py`, and `tests_batch2_admin.py`. | `TESTED` | 2026-12-17 | Part of 166-test run. |
| `DEPT_ADMIN` cross-department or unlinked publication management | HTTP `403` / `404` as scoped; cross-dept publications read-only (`is_manageable=False`). | Verified in `test_authorization_and_department_scoping_matrix`. | `TESTED` | 2026-12-17 | Part of 166-test run. |
| Public visitor visibility | Only `APPROVED` & `is_removed=False` publications with active faculty/user/department visible. | Verified in `tests.py`, `tests_e2e.py`, `tests_phase12.py`. | `TESTED` | 2026-12-17 | Part of 166-test run. |

---

## 6. Data Integrity Testing (Automated)

| Scenario | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Normalized DOI uniqueness, `normalized_title` protection, `publication_year >= 1` | Collisions/invalid inputs return `400`/`409` atomically. | Verified in `tests.py` and `tests_batch2_admin.py`. | `TESTED` | 2026-12-17 | — |
| Release/reassign/swap suppression & transaction rollback on mid-flight error | `UNCLAIMED` suppression preserved; unrelated suppressions untouched; DB rolls back on error. | Verified in `test_serializer_contract_and_admin_suppression_regression` & `test_status_rules_and_dismissed_visibility_after_swap_reassign_release`. | `TESTED` | 2026-12-17 | — |
| Concurrent claim / unclaim / re-add / admin assign (`TransactionTestCase`) | One succeeds (`200`), concurrent collision returns `409`, zero duplicate associations. | 4 concurrency tests passed in 166-test run. | `TESTED` | 2026-12-17 | — |

---

## 7. Deferred Testing

| Area | Status | Notes |
|---|---|---|
| Batch 3 extended concurrency stress & admin UI polish testing | `DEFERRED` | Deferred with Batch 3. |
| Semantic search / `pgvector` / LLM Q&A / Redis-Celery testing | `DEFERRED` | Features are out of scope / deferred. |
