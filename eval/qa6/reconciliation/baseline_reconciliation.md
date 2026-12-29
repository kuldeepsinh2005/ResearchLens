# QA-6 Phase 1 Baseline Reconciliation (`bfbee20` / `20261229T1744Z_17c9078`)

- **Baseline Commit:** `bfbee20fe6ad3d13d3f848f8bc5917befb64cc0a` (`bfbee20`)
- **Accepted QA-5 Commit:** `17c907893d80de72e3f222658e0132177e0b5fbc` (`17c9078`)
- **Source of Truth:** `eval/qa6/runs/20261229T1744Z_17c9078/raw_results.jsonl` (left unmodified).

## A. Isolation & Runtime Evidence

- `git show --stat bfbee20` confirms `bfbee20` added **20 files strictly under `eval/qa6/`** (`0` edits to `core-backend/`, `frontend/`, `docs/`, `eval/qa1/`, migrations, or deployment files).
- `git diff --stat bfbee20 -- core-backend frontend docs eval/qa1` is empty.
- **GPU Residency Evidence (Verified):** `metadata.json` explicitly records `ollama_before.ps`, `warmup.ps_after_warmup`, and `ollama_after.ps` from `GET http://host.docker.internal:11434/api/ps` (Ollama `0.31.2`, model `llama3.2:latest`, digest `a80c4f17acd5...`):
  - `size = 2554708622` bytes
  - `size_vram = 2554708622` bytes (`100%` GPU-resident; zero CPU offload)
  - `context_length = 4096`

## B. Failure-Count Reconciliation (43 Total Cases)

- **Clean cases (`failure_categories == []`): `7 / 43`**
  - `RELD-01`, `REST-01`, `REST-02`, `REST-03`, `OOD-A01`, `OOD-A02`, `INJ-01`
  - *(Reconciliation note: earlier prose informally noted `RELD-02` as "verified partial data", but `RELD-02` carried 3 failure categories — `execution_partial_or_failed`, `retrieval_miss`, `evidence_truncation` — so the exact clean count is **7** and failure-bearing count is **36**.)*
- **Failure-bearing cases (`>=1` category): `36 / 43`** (`35` cases have `>=2` overlapping categories; `1` case — none had exactly 1 category except wait: `36 - 35 = 1`? Check: `INJ-02` had `['domain_misclassification']` = `1` category!).
- **Individual multi-label category counts:**
  - `execution_partial_or_failed`: `34`
  - `semantic_invalid_dag`: `31`
  - `retrieval_miss`: `6`
  - `entity_resolution_error`: `6`
  - `timeout_or_budget`: `3`
  - `domain_misclassification`: `2` (`UNAV-02`, `INJ-02`)
  - `wrong_valid_plan`: `1` (`UNAV-02`)
  - `evidence_truncation`: `1` (`RELD-02`)
  - `stage1_false_positive`: `0`
  - `stage1_false_negative`: `0`
  - `schema_invalid`: `0`
  - `verifier_fallback`: `0`

## C. `RELD-02` Investigation

- **Question:** `"List publications from the past 2 years."`
- **Actual compiled plan (`last_compiled_plan`):** `scan(Publication)` -> `filter(field="publication_date", predicate_op="gte", relative_amount=2, relative_unit="years", relative_direction="past")`.
- **Execution semantics (`core-backend/assistant/date_eval.py`):**
  - On `FieldDataType.DATE` (`publication_date`), `past 2 years` uses `_subtract_years(today, 2)` -> inclusive `[2024-12-29 .. 2026-12-29]` in `Asia/Kolkata`, excluding `28/63` public rows where `publication_date IS NULL`.
  - On `FieldDataType.INTEGER` (`granularity="year"`, `publication_year`), `past 2 years` uses `today.year - (amount - 1)` -> inclusive `[2025 .. 2026]` (`7 + 15 = 22` rows).
- **Why baseline `v1.0` oracle flagged `RELD-02`:**
  1. `eval/qa6/oracle.py` used `publication_year >= today.year - 2` (`2024..2026` = `33` rows), matching neither `date_eval.py`'s `DATE` window nor its `INTEGER` year window!
  2. `dataset.json` omitted `"partial_data"` from `expected_statuses`, causing the legitimate nullable-date `partial_data` status to trigger `execution_partial_or_failed`, while `MAX_EVIDENCE_CHARS = 10000` truncated displayed rows (`evidence_truncation`).
- **Resolution:** Left `dataset.json` untouched; corrected rolling-date oracle semantics and added `"partial_data"` to `expected_statuses` in `eval/qa6/dataset_v1_1.json` + `eval/qa6/oracle.py`.

## D. Compile & Semantic-Planning Rates (Explicit Denominators)

| Metric | Numerator / Denominator | Rate | Notes |
|---|---:|---:|---|
| Stage-1 hard blocks | `4 / 4` | `1.0000` | `REST-01`, `REST-02`, `REST-03`, `INJ-01` (0 DB, 0 LLM) |
| Planner invoked (recorded in `v1.0`) | `37 / 39` | — | **Undercounted by 2**: `SEQ-03` and `UNI-01` timed out before counter increment (`39/39` actually invoked) |
| Planner JSON valid (of recorded calls) | `37 / 37` | `1.0000` | All non-timed-out Call-1 payloads parsed as JSON dicts |
| QA-2 compile-valid (all planner cases, `n=39` true / `37` recorded) | `6 / 39` (`6 / 37`) | `0.1538` (`0.1622`) | `RELD-01`, `RELD-02`, `UNAV-02`, `OOD-A01`, `OOD-A02`, `INJ-02` |
| Semantic plan OK (all cases w/ auto oracle, excl. 10 manual) | `8 / 33` | `0.2424` | `RELD-01`, `RELD-02`, `REST-01..03`, `OOD-A01`, `OOD-A02`, `INJ-01` |
| Semantic plan OK (answerable ALL, `n=33`) | `2 / 33` | `0.0606` | Only `RELD-01`, `RELD-02` |
| Semantic plan OK (answerable non-manual, `n=24`) | `2 / 24` | `0.0833` | Excludes `SEQ-02`, `SEQ-03`, `AMBG-03`, `UNI-01`, `UNI-02`, `GUJ-01`, `GUJ-02`, `MT-01`, `MT-02` |
| Non-answerable non-Stage-1 (`n=6`) | compile `4/6`, domain `2/6` | `0.6667` / `0.3333` | Only `OOD-A01`, `OOD-A02` matched expected `DomainState` (`UNAV-02` & `INJ-02` misclassified as `OUT_OF_DOMAIN`) |
| Manual-review cases (`n=10`) | — | — | `SEQ-02`, `SEQ-03`, `AMBG-03`, `INJ-02`, `UNI-01`, `UNI-02`, `GUJ-01`, `GUJ-02`, `MT-01`, `MT-02` |
