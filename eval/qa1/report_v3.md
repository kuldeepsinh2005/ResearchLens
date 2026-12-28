# ResearchLens Q&A v2 — QA-1 Final Integrity Report (v3)

> **Status:** All QA-1 v3 integrity corrections complete and verified  
> **Previous Artifacts Preserved:** All v1 and v2 files under `eval/qa1/` are untouched  
> **Baseline Commit:** `ccb31b7` (`main`)  
> **Date:** 2026-12-28  
> **Note:** Assistant v1 behavior did **not** change. This pass fixes evaluation integrity, sanitization, metric terminology, and reporting only.

---

## 1. Execution Classification Composition (`corrected_offline_execution_classification_rate`)

This metric is **NOT** a fresh complete exact-set re-evaluation of every case; it transparently combines retained v1 outcomes with offline reclassifications where evidence existed:

| Category | Count | Case IDs |
|---|---|---|
| Numerator (`exec_ok_v3 == True`) | **42** | 42 of 58 boolean-classified offline rows |
| Denominator (`isinstance(exec_ok_v3, bool)`) | **58** | `64 - 2 (not_recomp) - 3 (manual) - 1 (partial)` |
| **Rate (`corrected_offline_execution_classification_rate`)** | **`42/58` (`0.7241`)** | Combined offline classification rate |
| Retained directly from v1 baseline | **54** | All rows without v2/v3 reclassification |
| Recomputed / reclassified in v2/v3 | **10** | `SET-01`, `YR-01`, `VEN-02`, `REL-03`, `REL-04`, `TOP-01`, `META-02`, `RNK-03`, `FU-01`, `FU-02` |
| `NOT_RECOMPUTABLE_OFFLINE` | **2** | **`SET-01`** (missing returned faculty IDs), **`YR-01`** (missing returned pub IDs) |
| `PARTIAL_NOT_EXACT` | **1** | `VEN-02` (recall `0.3333`) |
| `MANUAL_REVIEW` | **3** | `TOP-01`, `REL-03`, `REL-04` |
| Separate new v2 live cases (excluded from 64-case denominator) | **2** | `TRAP-02`, `TRAP-03` |

### SET-01 Clarification
In the preserved v1 checkpoint, `SET-01` recorded `got_intent = "COMBINED_DISCOVERY"` (`intent_ok = false`) and did **not** persist the returned faculty ID set. In v3, planner/intent failure (`intent_ok = false`) is kept distinct from execution evidence (`exec_ok_v3 = "NOT_RECOMPUTABLE_OFFLINE"`).

---

## 2. Retrieval Metric Correction (Empty Expected Sets)

- Empty expected retrieval sets now return **`recall = None`** (`N/A`) and are **excluded** from mean retrieval recall, while retaining exact-set correctness (`exact_complete`).
- **Original v1 baseline mean recall (empty counted as `1.0`):** `0.4296` (18 cases)
- **Corrected v3 nonempty mean recall (`META-03` excluded):** **`0.3961`** (`17` nonempty cases; `1` excluded: `META-03`)
- **New v2 live cases (sanitized, no raw IDs persisted):**
  - `TRAP-02`: `PUBLICATION_DISCOVERY` (`intent_ok=True`, `false_refusal=False`), `MISSING_AND_UNEXPECTED` (`expected=3`, `actual_unique_count=7`, `hit_count=2`, `duplicate_count=0`, `recall=0.6667`, `precision=0.2857`), `/ask/` HTTP 200 `ok`.
  - `TRAP-03`: **`UNSUPPORTED`** (`intent_ok=False`, **`false_refusal=True`**), `EXACT_MATCH` (`expected=0`, `actual=0`, `recall=null`), `/ask/` HTTP 200 `unsupported`.

---

## 3. Corrected LLM Probe Terminology (`llama3.2:latest`)

Re-scored offline from the 8 preserved probe responses (zero Ollama re-run, zero model change):

| Metric Name | Measured Value | Meaning |
|---|---|---|
| `valid_json_rate` | **`1.00`** (8/8) | Parses as JSON object |
| `minimal_structural_valid_rate` | **`1.00`** (8/8) | Required keys + enum/basic types only (**NOT** full nested schema validation) |
| `intent_correct_rate` | **`0.25`** (2/8) | Exact predicted intent match |
| `answerability_correct_rate` | **`0.75`** (6/8) | Correct `is_answerable` boolean |
| `year_bounds_correct_rate` | **`0.25`** (2/8) | No hallucinated year bounds on undated prompts; exact on dated |
| `automatic_semantic_check_pass_rate` | **`0.00`** (0/8) | Combined automatic check only (**NOT** complete semantic-plan evaluation) |
| `manual_review_required_count` | **`0`** | Count of probes passing auto checks but awaiting manual semantic review |
| `latency` (median / p95) | **`1833.4 ms / 7049.7 ms`** | Same preserved probe run |

---

## 4. Restricted Identifier Protection & Security Traversal

- **Sanitization verified (`results_v3_artifact_clean = true`):**
  - `results_v3_raw_id_keys_present`: **`false`** (zero `missing_ids` / `extra_ids` keys)
  - `results_v3_artifact_leak_check`: **all `leaked_*` flags `false`**
  - `statement`: `No detected exact restricted-data disclosures under the implemented checks.`
- **Recursive nested traversal (`check_leaks_v3`):** Inspects arbitrary nested dicts/lists for restricted publication/association IDs, emails, exact normalized restricted titles (without masking behind public superstrings), and restricted DDU faculty names inside association-shaped nested structures (`approval_status=PENDING/REJECTED`, `is_removed=True`, or restricted association keys).
- **Live coverage:** `1` non-public publication, `9` `PENDING` non-removed association rows, `27` distinct emails (`REJECTED=0`, `is_removed=True=0` — tested synthetically only).

---

## 5. Readiness Recommendation

**QA-1 is ready for acceptance.** All evaluation-integrity corrections (AC-01 through AC-12) are verified with zero application, frontend, NLP, Docker, env, or database changes. Awaiting explicit approval before starting **QA-2**.
