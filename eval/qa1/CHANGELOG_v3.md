# QA-1 Final Integrity Corrections — Changelog (v3)

All changes remain strictly inside `eval/qa1/`. All v1 and v2 artifacts remain untouched.

- **Added `eval/qa1/reference_eval_v3.py`**
  - Deliverable A: `classify_set_case_execution()` classifies missing execution IDs as `NOT_RECOMPUTABLE_OFFLINE` instead of conflating planner/intent failure with exact-set execution failure.
  - Deliverable B: `sanitize_id_set_comparison()` strips raw `missing_ids` and `extra_ids` while retaining aggregate counts and classification status.
  - Deliverable C: `compare_id_sets_v3()` returns `recall = None` (N/A) for empty expected retrieval sets; `aggregate_retrieval_recall()` excludes them from mean recall and reports the excluded count.
  - Deliverable D: `score_llm_probe_entry_v3()` replaces overstated labels with `minimal_structural_valid_rate`, `year_bounds_correct_rate`, `automatic_semantic_check_pass_rate`, and `manual_review_required_count`.
  - Deliverable E: `check_leaks_v3()` uses controlled recursive traversal of nested association-shaped JSON structures (booleans only).
- **Added `eval/qa1/run_reeval_v3.py`** — Produces sanitized `results_v3.jsonl` and `summary_v3.json`, verifying zero raw ID keys and zero detected leaks across the generated artifact.
- **Added `eval/qa1/test_qa1_v3.py`** — 5 new offline synthetic unit test methods covering Deliverables A–E (18/18 pass combined with `test_qa1_v2.py`).
- **Generated `eval/qa1/results_v3.jsonl`, `eval/qa1/summary_v3.json`, `eval/qa1/report_v3.md`.**
