# QA-1 Final Verification Corrections — Changelog (v3.1)

All changes remain strictly inside `eval/qa1/`. All v1, v2, and v3 artifacts remain untouched.

- **Added `eval/qa1/reference_eval_v3_1.py`**
  - Correction A: `check_leaks_v3_1()` uses exact JSON-leaf equality plus type-appropriate token boundaries for restricted IDs and emails, eliminating arbitrary substring false positives while keeping nested association traversal intact.
  - Correction B: `score_llm_probe_entry_v3_1()` gates `automatic_semantic_check_pass` and `manual_review_required` on `minimal_structural_valid=True`.
- **Added `eval/qa1/run_reeval_v3_1.py`** — Read-only offline runner producing `results_v3_1.jsonl` and `summary_v3_1.json` (zero live API/Ollama calls).
- **Added `eval/qa1/test_qa1_v3_1.py`** — 5 offline synthetic unit tests covering boundary-aware matching and structural-validity gating.
- **Generated `eval/qa1/results_v3_1.jsonl`, `eval/qa1/summary_v3_1.json`, `eval/qa1/report_v3_1.md`.**
