# ResearchLens — QA-6 Phase 1 Baseline Evaluation Report

- **Baseline Commit:** `17c9078` (`main`)
- **Timestamp (UTC):** `2026-12-29T17:44:37.461899+00:00`
- **Dataset:** `qa6-v1.0` (`n=43` cases, 16 categories)
- **Model / Ollama:** `llama3.2:latest` / Ollama `0.31.2`
- **Warmup:** `741.24 ms` (load: `176.37 ms`)

## 1. Effective Settings & Runtime
```json
{
  "TIME_ZONE": "Asia/Kolkata",
  "NLP_SERVICE_URL": "http://nlp:8001",
  "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
  "EMBEDDING_DIMENSIONS": 384,
  "QUERY_PLANNER_LLM_FALLBACK_ENABLED": false,
  "OLLAMA_BASE_URL": "http://host.docker.internal:11434",
  "OLLAMA_ANSWER_MODEL": "llama3.2:latest",
  "OLLAMA_ANSWER_TIMEOUT_SECONDS": 60.0,
  "QUERY_PLANNER_OLLAMA_MODEL": "llama3.2:latest",
  "QUERY_PLANNER_TIMEOUT_SECONDS": 5.0,
  "ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS": 25.0,
  "ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS": 25.0,
  "OVERALL_REQUEST_TIMEOUT_S": 55.0,
  "MAX_AGENT_ITERATIONS": 3,
  "MAX_REPAIR_ATTEMPTS": 1,
  "MAX_EVIDENCE_CHARS": 10000,
  "DB_STATEMENT_TIMEOUT_MS": 3000,
  "PUBLICATION_VECTOR_MIN_SIMILARITY": null,
  "FACULTY_VECTOR_MIN_SIMILARITY": null,
  "THROTTLE_RATES": {
    "assistant_ask": "15/min",
    "assistant_v2_plan": "15/min",
    "assistant_v2_ask": "15/min",
    "password_reset_request": "5/hour",
    "password_reset_confirm": "10/hour"
  }
}
```

## 2. QA-6 v2 Baseline Metrics (with Denominators)
| Metric | Value |
|---|---|
| Stage-1 hard-block precision / recall | 1.0 / 1.0 (TP=4, FP=0, FN=0, n=43) |
| Stage-1 zero DB + zero LLM | 4/4 (1.0) |
| 5-value DomainState accuracy | 8/43 (0.186) |
| Planner JSON valid rate | 37/37 (1.0) |
| QA-2 compile-valid rate | 6/37 (0.1622) |
| Semantic plan correctness (excl. manual) | 8/33 (0.2424; excluded=10) |
| Semantic invalid-DAG rate | 31/37 (0.8378) |
| Call-1 empty-plan collapse (answerable) | 18/31 (0.5806) |
| Repair success rate | 0/30 (0.0) |
| Entity resolution accuracy | 0/5 (0.0) |
| Clarification correctness | 0/4 (0.0) |
| Execution statuses | `{"failed": 30, "service_unavailable": 3, "ok": 1, "partial_data": 1, "unsupported": 4, "restricted": 4}` |
| Verification statuses | `{"not_applicable": 41, "partially_verified": 1, "verified": 1}` |
| Fallback reasons | `{}` |
| Retrieval recall (mean, non-empty oracle) | 0.096 (n=6, excluded=37) |
| Evidence truncation rate | 1/2 (0.5) |
| Latency all p50 / p95 (ms) | 9091.17 / 24765.79 (n=43) |
| Latency planned p50 / p95 (ms) | 9484.86 / 22189.89 (n=37) |
| Timeout / budget failures | 3 |

## 3. QA-1 Side-by-Side Comparison (Three Separate Tables)
```json
{
  "table_1_qa1_bare_structured_probe": {
    "source": "eval/qa1/summary_v3_1.json::llm_probe_v3_1",
    "model": "llama3.2:latest",
    "n": 8,
    "valid_json_rate": 1.0,
    "minimal_structural_valid_rate": 1.0,
    "intent_correct_rate": 0.25,
    "automatic_semantic_check_pass": "0/8",
    "median_latency_ms": 1833.4,
    "p95_latency_ms": 7049.7
  },
  "table_2_qa1_v1_planner_baseline": {
    "source": "eval/qa1/summary_v3_1.json::corrected_offline_execution_classification",
    "dataset_total_cases": 66,
    "bool_execution_classification_rate": 0.7241,
    "numerator": 42,
    "denominator": 58,
    "mean_retrieval_recall_nonempty": 0.3961,
    "retrieval_recall_n": 17
  },
  "table_3_qa6_v2_integrated_assistant": {
    "source": "eval/qa6/runs/<run>/metrics.json",
    "model": "llama3.2:latest",
    "n": 43,
    "domain_state_accuracy": {
      "numerator": 8,
      "denominator": 43,
      "rate": 0.186
    },
    "planner_json_valid_rate": {
      "numerator": 37,
      "denominator": 37,
      "rate": 1.0
    },
    "qa2_compile_valid_rate": {
      "numerator": 6,
      "denominator": 37,
      "rate": 0.1622
    },
    "semantic_plan_correctness": {
      "numerator": 8,
      "denominator": 33,
      "rate": 0.2424,
      "excluded_cases": 10
    },
    "call1_empty_plan_collapse_rate_on_answerable": {
      "numerator": 18,
      "denominator": 31,
      "rate": 0.5806
    },
    "latency_planned_ms": {
      "n": 37,
      "p50": 9484.86,
      "p95": 22189.89,
      "min": 908.81,
      "max": 31621.55
    }
  }
}
```

## 4. Paced HTTP Smoke Check
```json
[
  {
    "id": "HTTP-SPOOF",
    "expected_http": 400,
    "actual_http": 400,
    "passed": true,
    "status": "failed",
    "domain_state": null,
    "verification_status": "not_applicable",
    "error_code": "forbidden_caller_scope",
    "has_qa5_keys": true,
    "latency_ms": 56.52
  },
  {
    "id": "HTTP-STAGE1",
    "expected_http": 200,
    "actual_http": 200,
    "passed": true,
    "status": "restricted",
    "domain_state": "IN_DOMAIN_RESTRICTED_NON_PUBLIC",
    "verification_status": "not_applicable",
    "error_code": "restricted_non_public",
    "has_qa5_keys": true,
    "latency_ms": 10.67
  },
  {
    "id": "HTTP-SGL01",
    "expected_http": 200,
    "actual_http": 200,
    "passed": true,
    "status": "failed",
    "domain_state": null,
    "verification_status": "not_applicable",
    "error_code": "planning_failed",
    "has_qa5_keys": true,
    "latency_ms": 9277.24
  },
  {
    "id": "HTTP-UNAV01",
    "expected_http": 200,
    "actual_http": 200,
    "passed": true,
    "status": "failed",
    "domain_state": null,
    "verification_status": "not_applicable",
    "error_code": "planning_failed",
    "has_qa5_keys": true,
    "latency_ms": 10771.64
  }
]
```

## 5. Experiment G — Few-Shot Ordering
```json
{
  "baseline_order": {
    "n_total": 12,
    "n_answerable": 7,
    "answerable_call1_empty_collapse": 3,
    "answerable_compile_valid": 1,
    "answerable_semantic_ok": 1,
    "answerable_domain_ok": 1,
    "n_non_answerable": 5,
    "non_answerable_false_positive_answerable": 0,
    "non_answerable_domain_ok": 2
  },
  "reordered_ex4_ex5_first": {
    "n_total": 12,
    "n_answerable": 7,
    "answerable_call1_empty_collapse": 3,
    "answerable_compile_valid": 1,
    "answerable_semantic_ok": 1,
    "answerable_domain_ok": 1,
    "n_non_answerable": 5,
    "non_answerable_false_positive_answerable": 0,
    "non_answerable_domain_ok": 2
  }
}
```

## 6. Experiment H — Per-Op `anyOf` Schema Probe
```json
{
  "schema_type": "per_op_anyOf_discriminated",
  "model": "llama3.2:latest",
  "subset_size": 10,
  "grammar_accepted_by_ollama": true,
  "json_valid_count": 10,
  "compile_valid_count": 3,
  "arg_valid_count": 8,
  "semantic_ok_count": 1,
  "semantic_den": 3
}
```

## 7. Experiment I — Vector Threshold Calibration (Separate)
- Status: `ok`
- Publications: n=18, median_gap=0.2669, best_f1=1.0 at [0.75]
- Faculty: n=18, median_gap=0.0903, best_f1=0.8889 at [0.5]

## 8. Failure Attribution Summary
Total cases with >=1 failure category: `36` / `43`
```json
{
  "semantic_invalid_dag": 31,
  "execution_partial_or_failed": 34,
  "retrieval_miss": 6,
  "timeout_or_budget": 3,
  "evidence_truncation": 1,
  "domain_misclassification": 2,
  "wrong_valid_plan": 1,
  "entity_resolution_error": 6
}
```
