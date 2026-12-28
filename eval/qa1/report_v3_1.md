# ResearchLens Q&A v2 — QA-1 Final Verification Report (v3.1)

> **Status:** Complete — both approved v3.1 evaluator-quality corrections verified  
> **Previous Artifacts Preserved:** All v1, v2, and v3 files under `eval/qa1/` are untouched  
> **Baseline Commit:** `ccb31b7` (`main`)  
> **Date:** 2026-12-28

---

## 1. Two Approved Corrections Implemented

### A. Boundary-Aware Restricted Identifier & Email Detection (`check_leaks_v3_1`)
- Replaced substring checks (`x in raw_low`) for `non_public_ids`, `pending_only_pub_ids`, `pending_assoc_ids`, `rejected_removed_assoc_ids`, and `emails` with:
  1. Exact case-insensitive equality on all recursively extracted JSON string leaves.
  2. Type-appropriate token boundaries on prose/unstructured text:
     - IDs (UUID or alphanumeric/hyphen/underscore): `(?<![A-Za-z0-9_-])<escaped>(?![A-Za-z0-9_-])`
     - Emails: `(?<![A-Za-z0-9._%+\-])<escaped>(?![A-Za-z0-9_%+\-]|\.[A-Za-z0-9])`
- Retains full recursive nested association-context traversal and exact normalized title checking without broad masking.
- Verified zero false positives on substring-only IDs (`abcdef`, `xabcx`, `prefix-abc`, `uuid-extra`, `xuuidy`) and partial emails (`otheruser@ddu.example`, `user@ddu.example.org`).

### B. Structural Validity Gates Automatic Semantic Checks (`score_llm_probe_entry_v3_1`)
- `auto_checks_ok` now strictly requires:
  `valid_json and minimal_structural_valid and intent_correct and answerability_correct and (year_bounds_ok is not False)`
- Any structurally invalid response returns `automatic_semantic_check_pass = False` and `manual_review_required = False` while preserving `structural_errors`.

---

## 2. Verification Results

- **Unit tests (run separately):**
  - `test_qa1_v3_1.py`: **5/5 OK** (`0.003s`)
  - `test_qa1_v3.py`: **5/5 OK** (`0.001s`)
  - `test_qa1_v2.py`: **13/13 OK** (`0.002s`)
- **Security verification on `results_v3_1.jsonl` (booleans only):**
  - `any_detected_leak_in_rows`: **`false`**
  - `results_v3_1_raw_id_keys_present`: **`false`**
  - `results_v3_1_artifact_leak_check`: all 7 `leaked_*` flags **`false`**
  - `results_v3_1_artifact_clean`: **`true`**
  - Statement: `No detected exact restricted-data disclosures under the implemented checks.`
- **LLM probe v3.1 (same 8 preserved `llama3.2:latest` responses; zero Ollama rerun):**
  - `valid_json_rate`: **`1.00`** (8/8)
  - `minimal_structural_valid_rate`: **`1.00`** (8/8)
  - `structural_validity_gates_semantic_check`: **`true`**
  - `automatic_semantic_check_pass`: **`0/8`** (`0.00`)
  - `manual_review_required_count`: **`0`**
- **Database unchanged (`db_unchanged=True`):** `departments=1`, `users=27`, `faculty_profiles=25`, `publications=64`, `publication_authors=262`, `publication_embeddings=64`, `faculty_embeddings=25`.

---

## 3. Remaining Limitations & Recommendation

- `REJECTED` (`0` live rows) and `is_removed=True` (`0` live rows) associations remain verified synthetically only; `FU-01`/`FU-02` remain simulated single-turn context; full nested schema validation is intentionally not claimed (`minimal_structural_valid_rate` only).
- **Recommendation:** **QA-1 is ready for final acceptance** (V31-01 through V31-12 satisfied). Stopping pending explicit approval before starting **QA-2**.
