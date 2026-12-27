# ResearchLens — Project Roadmap

> **Historical Snapshot (2026-12-18, baseline `4a9b3a1`):** This roadmap covers the earlier 3-batch cycle prior to Hybrid Search & LLM Q&A Steps 1–7 (`a3378e7`). No `Step 8` is currently defined or approved. For current implementation progress, see `IMPLEMENTATION_STATUS.md`.

**Last Updated:** 2026-12-18

---

## 1. Original Project Objectives

ResearchLens centralizes DDU faculty profiles and research publication metadata into a single institutional repository:
- Maintain one canonical publication record shared across DDU co-authors.
- Give each DDU faculty member independent control over attribution (`PENDING`, `APPROVED`, `REJECTED`) and profile visibility (`is_removed`).
- Support compliant publication discovery (Google Scholar exports/imports, OpenAlex, Crossref) and researcher identity verification (ORCID, OpenAlex).
- Enforce strict server-side RBAC (`FACULTY`, `DEPT_ADMIN`, `SUPER_ADMIN`) and department scoping within a clean 5-table PostgreSQL schema.

---

## 2. Foundational Modules (Completed)

The initial 7-module core platform and the earlier 13-phase buildout established the working system:
1. **Core Schema, Auth & RBAC:** 5-table PostgreSQL schema, SimpleJWT auth, role/department permission classes.
2. **Department & Faculty Admin:** Department CRUD, atomic faculty onboarding, synchronized deactivation.
3. **Faculty Self-Service & Public Directory:** Profile updates (`qualifications`, `research_interests`, researcher IDs) and active-only public directory.
4. **Canonical Publications & Associations:** Public repository, ordered authors, independent `approve`/`reject`/`remove`/`restore`.
5. **Manual Submission & Enrichment:** Crossref/OpenAlex enrichment and duplicate-checked manual submission.
6. **Discovery Preview & Import:** BibTeX/JSON parsing, exact DOI and title+year classification, state preservation.
7. **Search, Filtering & Frontend Integration:** React + Vite + Tailwind UI, search/filter endpoints, researcher identity discovery, 4-tier deduplication + `SUPER_ADMIN` merge, unified ingestion, and optional stateless FastAPI NLP helper (`nlp-service`).

---

## 3. Current Three-Batch Development Roadmap

Development following the foundational platform follows this three-batch structure:

### Batch 1 – Association Lifecycle & Follow-up (`TESTED` — Completed)
- Separate **Unclaim**, **Reject**, **Hide**, and **Restore** semantics on `PublicationAuthor`.
- Store structured slot-level suppression in `PublicationAuthor.unclaimed_faculty_ids` with `updated_by` tracking.
- Prevent automatic discovery/ingestion from recreating explicitly rejected or unclaimed associations.
- Provide faculty self-correction for unclaimed author positions (`POST /api/v1/publications/<id>/association/correct-position/`).
- Provide private **Rejected & Unclaimed** list (`GET /api/v1/publications/my-dismissed/`) and original-position-only recovery (`POST /api/v1/publications/<id>/association/re-add/`).
- Resolve `MyPublicationsTab.jsx` tab-switching crash and re-add workflow issues.

### Batch 2 – Admin Publication & Author Management (`TESTED` Backend / `IMPLEMENTED` UI — Core Completed)
- Restrict canonical publication metadata edits (`PATCH /api/v1/publications/<pk>/` and `/admin/<pk>/`) to `DEPT_ADMIN` (department-exclusive publications) and `SUPER_ADMIN`.
- Enable admin management of canonical author lists: add author, edit author name, delete unclaimed author, reorder authors with sequential `1..N` resequencing.
- Enable admin association management: assign faculty to unclaimed slots, release faculty (recording `UNCLAIMED` suppression), reassign faculty to unclaimed slots, atomic swap of two claimed slots, and `APPROVE`/`REJECT`/`HIDE`/`RESTORE` transitions.
- Expose flattened `AdminAuthorSerializer` contract and `Exists`-based `get_faculty_dismissed_queryset()` exclusion so admin swaps/reassignments do not create misleading faculty dismissed entries.
- Integrate `AdminPublicationManagementPanel.jsx` in `AdminWorkspacePage.jsx` with strict status-action visibility rules.

### Batch 3 – Final Validation, Concurrency Hardening & Admin UI Improvements (`DEFERRED`)
- Deferred for now. Scope (when scheduled):
  - Comprehensive end-to-end manual and automated validation pass across all UI and API flows.
  - Additional concurrency stress testing beyond existing `TransactionTestCase` coverage.
  - Admin UI ergonomics and UX refinements.

---

## 4. Explicitly Deferred Features & Future Enhancements

The following remain **DEFERRED** and are out of scope unless explicitly approved:
- Automatic merging of uncertain/fuzzy duplicate publications.
- Background task queues (`Redis`, `Celery`) and persistent job/notification/audit/change-request tables.
- `pgvector`, `pg_trgm`, semantic search, vector embeddings, and LLM-based Q&A / RAG.
- Citation counts, H-index, and research analytics dashboards.
- Orphaned central publication cleanup.
- Multi-institution federation or automated Google Scholar scraping bypassing provider controls.
