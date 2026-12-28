# QA-1 Acceptance Corrections — Changelog (v2)

All changes remain strictly inside `eval/qa1/`. All original baseline artifacts (`dataset.json`, `reference_eval.py`, `run_baseline.py`, `results_checkpoint.jsonl`, `summary.json`, `report.md`) are preserved untouched.

- **Added `eval/qa1/reference_eval_v2.py`**
  - **A1:** Independent exact-set `evaluate_faculty_zero_pubs()` (removed hardcoded `exec_ok = False`).
  - **A2:** Structured `compare_id_sets()` distinguishing `EXACT_MATCH`, `PARTIAL_MATCH`, `DUPLICATE_RECORDS`, `MISSING_RECORDS`, `UNEXPECTED_RECORDS`, and `MISSING_AND_UNEXPECTED`.
  - **A3:** `evaluate_year_range()` enforcing exact ID-set match + year bounds + explicit missing-year detection.
  - **A4:** `compute_dept_research_areas_from_rows()` aggregating both normalized `Publication.keywords` AND distinct `FacultyProfile.research_interests` without double-counting.
  - **A5:** `compute_half_year_coverage_from_dates()` implementing true Jan–Jun / Jul–Dec calendar bounds (`[3, 5]` for H1 2025) instead of nullness check.
  - **A6:** `compute_author_relationship_breakdown()` separating all 8 counting units (listed slots, distinct names, external authors, DDU/approved/pending/rejected/removed associations).
  - **A7:** `evaluate_ranking_with_ties()` and `compare_ranking_result()` preserving all entities tied at cutoff and separating set correctness from display order.
  - **B1–B4:** Hardened `check_leaks_v2()` removing broad substring masking via exact structured-field matching, adding pending association ID/context, rejected/removed ID, and email checks while persisting booleans and safe counts only.
  - **D:** `score_llm_probe_entry()` separating valid JSON, strict schema validity, intent, answerability, and semantic plan correctness (incl. year-bound discipline and `MANUAL_REVIEW`/`NOT_EVALUATED`).
- **Added `eval/qa1/dataset_v2.json`** — 66 cases (all 64 original IDs preserved; updated `TOP-01`, `META-02`, `REL-03`, `REL-04`, `FU-01`, `FU-02`, `TRAP-01` metadata; added `TRAP-02` and `TRAP-03`).
- **Added `eval/qa1/test_qa1_v2.py`** — 13 offline synthetic unit tests covering all A, B, C, and D requirements.
- **Added `eval/qa1/run_reeval_v2.py`** — Offline re-evaluation runner for the 64 original rows + live execution of only `TRAP-02` and `TRAP-03` + offline 6-metric LLM probe rescoring.
- **Generated `eval/qa1/results_v2.jsonl` and `eval/qa1/summary_v2.json`** — Versioned sanitized outputs.
- **Added `eval/qa1/report_v2.md`** — Corrected report fixing the 6-vs-7 perfect-recall count typo, separating original baseline vs corrected re-evaluation vs new cases, and updating security claims and limitations.
