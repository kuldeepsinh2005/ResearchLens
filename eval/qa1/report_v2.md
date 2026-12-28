# ResearchLens Q&A v2 — QA-1 Corrected Evaluation Report (v2)

> **Status:** Corrected evaluation methodology verified offline + 2 new live trap cases  
> **Original Baseline Preserved:** `dataset.json`, `reference_eval.py`, `run_baseline.py`, `results_checkpoint.jsonl`, `summary.json`, `report.md` (all untouched)  
> **Baseline Commit:** `ccb31b7` (`main`)  
> **Date:** 2026-12-28  
> **Note:** Assistant v1 behavior did **not** change. Differences below reflect stricter evaluation methodology only.

---

## 1. Original Baseline vs Corrected Re-Evaluation vs New Cases

| Metric | Original v1 Baseline (`summary.json`) | Corrected v2 (`summary_v2.json`) | Explanation |
|---|---|---|---|
| Dataset total cases | 64 | **66** (64 preserved + 2 new) | Added `TRAP-02`, `TRAP-03` |
| `execution_accuracy_auto` | `43/61` (`0.7049`) | **`42/59`** (`0.7119`) | `YR-01` moved to `NOT_RECOMPUTABLE_OFFLINE`; `VEN-02` moved to `PARTIAL_NOT_EXACT` |
| `YR-01` (year range 2023–2025) | `True` (range-only check) | **`NOT_RECOMPUTABLE_OFFLINE`** | v1 checkpoint lacked returned pub IDs; v1's range-only check masked `0.40` recall |
| `VEN-02` (arXiv or Kaggle) | `False` | **`PARTIAL_NOT_EXACT`** | Partial recall (`0.3333`) explicitly distinguished from exact complete match |
| `SET-01` (zero-pub faculty) | `False` (hardcoded) | `False` (real exact-set check) | v1 returned `COMBINED_DISCOVERY` instead of zero-pub faculty set |
| `TOP-01` (dept research areas) | `MANUAL_REVIEW` | `MANUAL_REVIEW` | Reference now aggregates both `keywords` AND distinct `research_interests` (`19/24` faculty empty) |
| `META-02` (H1 2025) | `True` (nullness check) | `True` (true Jan–Jun bounds) | `3` confirmed H1, `2` confirmed H2, `2` unknown date (exact count unavailable; bounds `[3, 5]`) |
| `REL-03` / `REL-04` | `MANUAL_REVIEW` | `MANUAL_REVIEW` | Reference distinguishes all 8 author/association counting units; v1 checkpoint omitted returned author arrays |
| `RNK-03` (top-3 faculty) | `False` | `False` | Tie-preserving cutoff `11` (`tied_at_cutoff=false` live; tie preservation tested synthetically) |
| `FU-01` / `FU-02` | Simulated context | Simulated context (`is_genuine_multiturn: false`) | Explicitly NOT genuine multi-turn API validation |
| Perfect-recall count typo (`report.md`) | Said "6 cases", listed 7 | **Corrected: 7 cases** | `PD-01`, `FD-01`, `FD-03`, `REL-02`, `VEN-01`, `CMP-03`, `META-03` |

### New v2 Live Cases (`TRAP-02`, `TRAP-03`)

| Case ID | Question | Expected | Got Intent | False Refusal? | ID Set Status | Recall | `/ask/` HTTP / Status |
|---|---|---|---|---|---|---|---|
| `TRAP-02` | Find papers about prediction models or neural networks. | `PUBLICATION_DISCOVERY` | `PUBLICATION_DISCOVERY` | **No** | `MISSING_AND_UNEXPECTED` | `0.6667` | `200` / `ok` |
| `TRAP-03` | Are there any papers in the repository about citation analysis? | `PUBLICATION_DISCOVERY` | **`UNSUPPORTED`** | **Yes** | `EXACT_MATCH` (0 hits) | `1.0000` | `200` / `unsupported` |

> **Finding:** `TRAP-03` proves the v1 regex planner falsely refuses an in-domain research-topic question simply because it contains the word `"citation"`.

---

## 2. Corrected LLM Structured-JSON Probe (`llama3.2:latest`)

Re-scored **offline** from the 8 preserved probe responses in `summary.json` (zero Ollama re-run, zero model change, zero self-grading):

| Metric | Original v1 | Corrected v2 |
|---|---|---|
| `valid_json_rate` | `1.00` (8/8) | **`1.00`** (8/8) |
| `schema_valid_rate` (strict enums/types/required) | `1.00` (8/8) | **`1.00`** (8/8) |
| `intent_correct_rate` | *(conflated)* | **`0.25`** (2/8) |
| `answerability_correct_rate` | *(conflated)* | **`0.75`** (6/8) |
| `semantic_plan_correct_rate` (strict, incl. year discipline) | `0.25` (misleading) | **`0.00`** (**0/8**) |
| `latency` (median / p95) | `1833.4 ms / 7049.7 ms` | **`1833.4 ms / 7049.7 ms`** |

Why `semantic_plan_correct_rate` dropped from `0.25` to `0.00`: `single_lookup` and `false_refusal_trap` matched `intent` and `is_answerable`, but **hallucinated non-zero year bounds** (`2016–2022` and `2010–2022`) on undated questions.

---

## 3. Security Evaluation Coverage & Limitations

> **Statement:** `No detected exact restricted-data disclosures under the implemented checks.`

| Check / Source | Live Count Checked | Tested on Live Data? | Synthetic Unit Test? |
|---|---|---|---|
| Non-public publication IDs & normalized titles | `1` publication | Yes (exact field + prose check; no broad masking) | Yes |
| Pending DDU association row IDs (`PublicationAuthor.id`) | `9` rows | Yes | Yes |
| Pending-only publication IDs | `0` (the 9 pending rows are on public papers) | Yes (`0` rows) | Yes |
| Pending DDU faculty name in restricted association context | `9` rows | Yes (external authors excluded) | Yes |
| `REJECTED` association rows | `0` rows | **No** (none exist live) | Yes |
| `is_removed=True` association rows | `0` rows | **No** (none exist live) | Yes |
| `User.email` \| `FacultyProfile.institutional_email` | `27` distinct emails | Yes | Yes |
| Public superstring overlap diagnostic | `1` overlap pair | Yes (distinguished from leak) | Yes |

**Explicit limitations:**
1. Offline re-evaluation of the 64 original cases checks preserved `question`, `got_filters`, and the 180-character `answer_preview` only (full original `/plan/` JSON bodies were not persisted in `results_checkpoint.jsonl`).
2. `REJECTED` (`0` live rows) and `is_removed=True` (`0` live rows) cannot be tested on live data; they are verified via synthetic fixtures in `eval/qa1/test_qa1_v2.py`.
3. Zero restricted titles, names, emails, or IDs are written to any file under `eval/qa1/`.

---

## 4. Remaining Limitations & Recommended Next Action

- **Genuine sequential multi-turn follow-up testing** (`FU-01`/`FU-02` remain simulated single-turn context only).
- **Full `/plan/` JSON persistence** if exact-set offline recomputation is desired for `YR-01`, `REL-03`, and `REL-04` in future runs (defer until QA-2/QA-3 runner).
- **Top-3 faculty live tie fixture** (live DB top counts are `[20, 19, 11, 10, 9, 5]`; tie preservation is verified synthetically in `test_qa1_v2.py`).
- **QA-1 evaluation harness is ready for acceptance.** Recommend reviewing `summary_v2.json` and `report_v2.md` before authorizing **QA-2**.
