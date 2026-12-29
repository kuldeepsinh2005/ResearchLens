# QA-6 Timeout Analysis (`bfbee20` / `20261229T1744Z_17c9078`)

## Code Path Inspected

- `core-backend/assistant/ollama_client.py`:
  - `call_ollama_planner_with_usage()` calls `call_ollama_chat_json(..., include_num_predict=False)` — **planner calls omit `num_predict` completely** (unbounded generation length up to `num_ctx=4096` / timeout).
  - Effective per-call timeout: `min(ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS=25.0, remaining_deadline_s)` (`OVERALL_REQUEST_TIMEOUT_S=55.0`).
- `eval/qa6/runner.py` (`v1.0` defect confirmed):
  - `_wrapped_planner()` appended to `planner_raw_calls` **after** `orig_call_ollama_planner()` returned, so any call raising `OllamaPlannerError(code="timeout")` was never counted.

## Case-by-Case Timeout Evidence

| Case ID | Total `duration_ms` | Recorded `planner_call_count` | True Calls | Recorded `eval_counts` | Root Cause & Stage |
|---|---:|---:|---:|---|---|
| `SEQ-03` | `25046.89` | `0` *(harness undercount)* | `1` (timed out) | `[]` | Generation-bound: hit `25.0s` planner timeout on Call 1 with unbounded `num_predict`. |
| `UNI-01` | `25129.07` | `0` *(harness undercount)* | `1` (timed out) | `[]` | Generation-bound: hit `25.0s` planner timeout on Call 1 with unbounded `num_predict`. |
| `UNI-02` | `31621.55` | `1` *(harness undercount)* | `2` (Call 1 empty + Call 2 timed out) | `[37]` | Call 1 collapsed in `~6.6s` (`37` tokens, `nodes=[]`, `output_node_id=null`), then Call 2 (repair) hit `25.0s` planner timeout. |

## Finding

- All three timeouts are **generation-bound planner timeouts** matching the exact `25.0s` configured `ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS` (none are DB `statement_timeout=3000ms` or NLP helper timeouts).
- `planner_call_count=0` in `SEQ-03` and `UNI-01` (and `stage="direct"`) was a **harness instrumentation bug** in `eval/qa6/runner.py`, NOT bypassed planning. Fixed in Stage 1 via `try/except/finally` counting before invoking `orig_call_ollama_planner()`.
- No production `num_predict` cap is introduced in Stage 0/1; bounded generation belongs in later approved Stage 3 Experiment C.
