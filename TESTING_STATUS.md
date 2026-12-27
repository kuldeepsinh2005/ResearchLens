# ResearchLens — Testing Status

**Last Updated:** 2026-12-27
**Repository Baseline:** `a3378e7` (`main`)

> Status labels: `NOT_STARTED`, `IN_PROGRESS`, `IMPLEMENTED`, `TESTED`, `PARTIALLY_VERIFIED`, `DEFERRED`, `BLOCKED`.
> Automated Django test counts do **not** include FastAPI/NLP `pytest` tests or frontend UI tests.
> Individual live checks are recorded separately from comprehensive end-to-end verification.

---

## 1. Automated Backend Tests (Django + PostgreSQL 16)

| Scenario / Suite | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Full Django backend suite (`docker compose exec -T backend python manage.py test --noinput -v 1`) | All unit, API, RBAC, lifecycle, ingestion, duplicate-decision, enrichment, retrieval, planner, answer-generation, citation-validation, and concurrency tests pass. | `Ran 400 tests in 133.187s` — `OK` (0 failures, 0 errors). | `TESTED` | 2026-12-27 | Executed at `a3378e7`. Ollama answer-generation tests mock Ollama HTTP responses. |
| Focused assistant suite (`publications.tests_answer_generator`, `tests_query_planner`, `tests_retrieval`) | Query planning, year-range enforcement, analytics, semantic evidence isolation, citations, relationships, rate limiting, and retrieval pass. | `Ran 49 tests in 17.131s` — `OK`. | `TESTED` | 2026-12-27 | Subset of the 400-test run. |
| Historical Batch 2 baseline (`4a9b3a1`) | Earlier milestone verification before duplicate decisions, enrichment retry, and Steps 1–7. | `Ran 166 tests in 73.570s` — `OK`. | `TESTED` | 2026-12-17 | Historical record only (superseded by the 400-test run). |

---

## 2. Django Checks & Migration Consistency

| Check | Expected Result | Actual Result | Status | Date Tested |
|---|---|---|---|---|
| `docker compose exec -T backend python manage.py check` | 0 system check issues. | `System check identified no issues (0 silenced).` | `TESTED` | 2026-12-27 |
| `docker compose exec -T backend python manage.py makemigrations --check --dry-run` | No pending model changes. | `No changes detected`. | `TESTED` | 2026-12-27 |
| `docker compose exec -T backend python manage.py migrate --check` | All migrations applied cleanly. | Exited `0` (no unapplied migrations). | `TESTED` | 2026-12-27 |
| `git diff --check` | Clean diff whitespace. | Exited `0`. | `TESTED` | 2026-12-27 |

---

## 3. FastAPI / NLP & Scraper Tests

| Suite | Status | Notes |
|---|---|---|
| Standalone `nlp-service` `pytest` suite (`nlp-service/tests/test_nlp.py`) | Historical (`6/6` reported passing on 2026-12-14) | **Not freshly re-run at `a3378e7`.** No FastAPI files changed during Step 7 follow-up corrections. |
| Standalone `scripts/faculty_scraper` `pytest` suite | Historical (`9/9` reported passing on 2026-12-12) | **Not freshly re-run at `a3378e7`.** `import_faculty` Django tests remain in the 400-test suite. |

---

## 4. Frontend Build & Automated UI Tests

| Scenario | Expected Result | Actual Result | Status | Date Tested | Notes |
|---|---|---|---|---|---|
| Production Vite bundle (`docker compose exec -T frontend npm run build`) | Zero syntax/import/JSX/CSS build errors. | `vite v5.4.21`, `✓ 58 modules transformed`, `✓ built in 1.95s` (exit code `0`). | `TESTED` | 2026-12-27 | Run at `a3378e7` after adding the related-suggestions panel. |
| Automated frontend unit/UI test suite | Component rendering and interaction tests pass. | No test runner configured in `frontend/package.json`. | `NOT_STARTED` | — | UI correctness relies on code inspection, production build, and manual testing. |

---

## 5. Manual PowerShell API Regression (`/api/v1/assistant/plan/`)

Executed at `a3378e7` via `.\test_script.ps1 -FacultyName "Bhavika Gambhava" -OutputFile "test_results.json"` against live `http://localhost:8000/api/v1/assistant/plan/` (note: tests planning, retrieval, and evidence separation — **not** Ollama answer generation):

| Test | Actual Result | Status |
|---|---|---|
| Faculty summary — approved associations only | All 8 returned publications have an approved association with `Dr. Bhavika M. Gambhava`. | `TESTED` |
| Strict year range (`Show papers published after 2022 but before 2026.`) | Planner applied `2023–2025`; all returned publications with known years are within range. | `TESTED` |
| Mixed retrieval — evidence separation (`Which papers use deep learning for sign language?`) | Semantic-only results isolated in `related_suggestions` (`8`); factual `publications`: `0`; `evidence_sufficient`: `false`. | `TESTED` |

Raw responses saved to `test_results.json`.

---

## 6. Manual Assistant UI / Live Ollama Verification (Individual Scenarios)

User-provided live observations (classified as **individual live scenarios**, not comprehensive end-to-end verification):

| Question | Observed Behavior | Status |
|---|---|---|
| `Which papers use deep learning for sign language?` | Returned `insufficient_evidence`; semantic related suggestions appeared separately from direct evidence and were not presented as factual citations. | `PARTIALLY_VERIFIED` |
| `Show papers published after 2022 but before 2026.` | Returned a successful response using `llama3.2:latest`; citation `[P1]` was validated and rendered in the frontend alongside the answer. | `PARTIALLY_VERIFIED` |

### Outstanding Verification
- More varied live Ollama queries against `POST /api/v1/assistant/ask/` (analytics, comparisons, co-authors, follow-ups).
- Live verification of faculty research summaries.
- Questions requesting unsupported details such as experimental datasets and accuracy figures.
- Broader browser/UI regression across Assistant error handling, Ollama-unavailable fallback UI, and conversation reset on refresh/logout/login.
- Manual browser walkthrough of earlier Admin Publication Management and Faculty Rejected & Unclaimed UI flows (pending since Batch 2).

---

## 7. Deferred Testing

| Area | Status | Notes |
|---|---|---|
| Streaming LLM responses, persistent chat history, Text-to-SQL | `DEFERRED` | Out of scope / not approved. |
| Citation counts, H-index, full-paper PDF parsing | `DEFERRED` | Out of scope / not approved. |
| Extended concurrency stress testing beyond existing `TransactionTestCase` tests | `DEFERRED` | Not currently scheduled. |
