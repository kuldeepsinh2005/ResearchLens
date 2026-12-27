# ResearchLens — Project Status

> **Historical Snapshot (2026-12-18, baseline `4a9b3a1`):** This document reflects the earlier Batch 2 cycle prior to Phase 4A.4/4A.5, enrichment retries, and Hybrid Search / LLM Q&A Steps 1–7. For current status at `a3378e7`, use `IMPLEMENTATION_STATUS.md`, `DECISIONS.md`, and `TESTING_STATUS.md`.

**Last Updated:** 2026-12-18  
**Repository Baseline:** Commit `4a9b3a1` (`small fix`, following `c15a073` Batch 2 Remediation 2)

> This document is the primary source of truth for the current state of ResearchLens.  
> Status labels used across this document: `NOT_STARTED`, `IN_PROGRESS`, `IMPLEMENTED`, `TESTED`, `DEFERRED`, `BLOCKED`.

---

## 1. Project Overview

ResearchLens is a B.Tech final-year project for **Dharmsinh Desai University (DDU)**: a centralized research-publication repository and faculty profile management platform, initially targeting the Computer Engineering (`CE`) department while supporting additional departments (`IT`, `EC`, `MECH`, `CIVIL`, `CHEM`, etc.).

Core principles:
- Metadata and external links only (never stores research paper PDFs).
- One canonical `Publication` record shared across all co-authors.
- Independent `PublicationAuthor` associations per DDU faculty member (`PENDING`, `APPROVED`, `REJECTED`, plus `is_removed`).
- Public profile visibility strictly requires `approval_status == "APPROVED"` and `is_removed == False` (plus active faculty, user, and department).

---

## 2. Current Architecture & Technology Stack

- **Frontend:** React 18, JavaScript, Vite 5, Tailwind CSS 3 (`frontend/`).
- **Canonical Backend & Schema Owner:** Python, Django, Django REST Framework (`core-backend/`). Owns all models, migrations, PostgreSQL writes, authentication, RBAC, and business rules.
- **Database:** PostgreSQL 16 (`db` service) with **five canonical application tables**:
  1. `departments`
  2. `users`
  3. `faculty_profiles`
  4. `publications`
  5. `publication_authors`
- **Authentication:** Email/password with `djangorestframework-simplejwt` (`POST /api/v1/auth/login/`, `/refresh/`, `/me/`). Stored roles: `FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN` (`PUBLIC` is unauthenticated read-only).
- **Optional NLP Helper:** Stateless FastAPI service (`nlp-service/` on internal port `8001`), called by Django over HTTP with strict validation and deterministic fallback. Zero PostgreSQL credentials or canonical DB writes.
- **Containers:** Docker Compose (`db`, `backend`, `nlp`, `frontend`).
- **External Providers:** Google Scholar (primary discovery via permitted exports/imports or official URLs), OpenAlex and Crossref (metadata enrichment and researcher identity discovery/verification), ORCID public API (researcher identity discovery/verification).

---

## 3. Implemented Modules & Features

| Area | Status | Notes |
|---|---|---|
| Core 5-table schema & migrations (`accounts`, `departments`, `faculty`, `publications`) | `TESTED` | Verified against PostgreSQL 16; `makemigrations --check --dry-run` clean. |
| JWT Auth & Server-Side RBAC (`FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN`) | `TESTED` | Object-level department scoping and ownership enforced on backend. |
| Department Management (`/api/v1/departments/`) | `TESTED` | `SUPER_ADMIN` CRUD/toggle; `DEPT_ADMIN` read-only own dept; public active list. |
| Faculty Onboarding, Self-Service & Public Directory (`/api/v1/admin/faculty/`, `/api/v1/faculty/`) | `TESTED` | Synchronized deactivation; strict self-service field allowlist. |
| DDU Faculty Scraper (`scripts/faculty_scraper/`) & Seeding (`import_faculty`) | `IMPLEMENTED` | Scraper and idempotent importer implemented; `import_faculty` tested in Django suite, scraper `pytest` not re-run in this session. |
| Researcher Identity Discovery & Verification (ORCID, OpenAlex, Scholar URL/ID) | `TESTED` | Live verification + advisory admin candidate discovery (`discover-identifiers/`). |
| Public Publication Repository & Search (`/api/v1/publications/`) | `TESTED` | Ordered listing, detail view, `q`/`year`/`venue_type`/`department`/`faculty` filters, strict `APPROVED` + `is_removed=False` visibility. |
| Manual Submission & Metadata Enrichment (`manual-submit/`, `enrichment/search/`) | `TESTED` | Crossref/OpenAlex enrichment + unified ingestion (`ingest_publication_candidate()`). |
| Publication Discovery & Confirmation (`/api/v1/discovery/`) | `TESTED` | BibTeX, JSON, OpenAlex faculty works preview/import, 5-level author matching, post-commit onboarding discovery trigger. |
| Safe Deduplication & Admin Merge (`deduplication.py`, `POST /api/v1/publications/merge/`) | `TESTED` | 4-tier classifier + `SUPER_ADMIN`-only transactional merge with `DuplicateMergePanel.jsx`. |
| Stateless FastAPI NLP Helper (`nlp-service/` + `nlp_client.py`) | `IMPLEMENTED` | Django client & fallback `TESTED` (166-test suite); standalone `nlp-service` `pytest` not re-run in this session. |
| **Batch 1 (Follow-up) — Association Lifecycle & Suppression Recovery** | `TESTED` | Unclaim vs Reject vs Hide vs Restore, `unclaimed_faculty_ids` structured suppression, `my-dismissed/`, original-position-only `re-add/`, `correct-position/`. |
| **Batch 2 — Admin Publication & Author Management** | `TESTED` (Backend) / `IMPLEMENTED` (Frontend UI) | Backend APIs, scoping, flattened `AdminAuthorSerializer`, release/reassign/swap suppression, and `Exists` dismissed exclusion `TESTED`; `AdminPublicationManagementPanel.jsx` built (`npm run build` passed), awaiting manual browser verification. |

---

## 4. Development Batch Status

- **Batch 1 – Follow-up (Association Lifecycle & Suppression Recovery):** `TESTED` (Completed)
- **Batch 2 – Admin Publication Management:** `TESTED` (Backend) / `IMPLEMENTED` (Frontend UI) — Core implementation and two remediation passes completed (`aee88d8`, `28e09cb`, `c15a073`, `4a9b3a1`).
- **Batch 3 – Final Validation, Concurrency Hardening & Admin UI Improvements:** `DEFERRED`

---

## 5. Partially Implemented, Pending & Deferred Functionality

### Partially Implemented / Pending Verification
- **Manual Browser End-to-End Verification (`AdminPublicationManagementPanel.jsx` & full UI):** Code is implemented and `vite build` succeeds, but `frontend/` has no automated UI test runner; browser walkthrough of Batch 2 UI flows is `NOT_STARTED` / pending.

### Pending (Not Yet Started)
- **Batch 3** items (if/when scheduled): final system-wide validation pass, additional concurrency hardening, and admin UI polish.

### Explicitly Deferred
- Automated fuzzy publication merging (uncertain matches require explicit human confirmation).
- Background job queues (`Redis`, `Celery`) and persistent job/notification/audit/change-request tables.
- `pgvector`, `pg_trgm`, dense embeddings, semantic search, LLM Q&A / RAG.
- Citation metrics, H-index, and analytics dashboards.
- Google Scholar CAPTCHA/auth-control bypass or unauthorized scraping.
- Orphaned central publication cleanup.

---

## 6. Known Bugs & Limitations

- **No automated frontend unit/integration tests:** `frontend/package.json` only includes `dev`, `build`, and `preview` scripts; UI correctness relies on code inspection, `vite build`, and manual testing.
- **No persistent verification/audit columns:** Within the strict 5-table schema, ORCID/OpenAlex verification is checked live rather than stored as `*_verified` boolean flags, and there is no dedicated `AuditLog` table beyond `last_updated_by` / `updated_by`.
- **Synchronous onboarding discovery:** Post-commit discovery on faculty creation runs synchronously in `transaction.on_commit()` without a background worker queue.
- **Historical `LEGACY_IMPORTED` / `PublicationChangeRequest` concepts:** Removed from architecture; do not reintroduce.

---

## 7. Current Testing & Priorities

- **Automated Backend Suite:** `166` Django tests passing (`docker compose exec -T backend python manage.py test -v 2`, 2026-12-17).
- **Django & Migration Checks:** `manage.py check` (0 issues), `makemigrations --check --dry-run` (no changes).
- **Frontend Build:** `npm run build` passed (`53` modules transformed).
- **Current Priorities:**
  1. Perform manual browser verification of Batch 2 Admin Publication Management and Faculty Rejected & Unclaimed flows.
  2. Maintain stability and data integrity for B.Tech final-year project demonstration.
  3. Avoid scope creep into deferred Batch 3 or post-MVP AI/infrastructure features unless explicitly requested.
