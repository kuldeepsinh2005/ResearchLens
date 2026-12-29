# ResearchLens — QA-6 Stage 1 Corrected Baseline Report

- **Code Baseline Commit:** `bfbee20` (`main`, production untouched)
- **Timestamp (UTC):** `2026-12-29T18:06:40.888109+00:00`
- **Dataset:** `qa6-v1.1` (`n=43` cases; clean=`7`, failure-bearing=`36`)
- **Model / Ollama:** `llama3.2:latest` / Ollama `0.31.2`
- **Warmup:** `4388.77 ms` (load: `3759.47 ms`)

## 1. Separated DomainState & Planner Metrics
| Metric | Value |
|---|---|
| Stage-1 hard-block precision / recall | 1.0 / 1.0 (TP=4, FP=0, FN=0, n=43) |
| Stage-1 zero DB + zero LLM | 4/4 (1.0) |
| Raw planner Call-1 DomainState accuracy | 34/38 (0.8947) |
| Raw planner last DomainState accuracy | 34/38 (0.8947) |
| Final API DomainState availability | 10/43 (0.2326) |
| Final API DomainState correctness | 8/43 (0.186) |
| Planner failure rate (of invoked) | 33/39 (0.8462) |
| Planner invoked count | 39 |
| Planner JSON valid rate | 38/39 (0.9744) |
| QA-2 compile-valid rate | 6/39 (0.1538) |
| Semantic plan correctness (excl. manual) | 8/34 (0.2353; excluded=9) |
| Answerable planning success (all) | 2/33 (0.0606) |
| Answerable planning success (non-manual) | 2/24 (0.0833) |
| Call-1 empty-plan collapse (strict, answerable) | 18/33 (0.5455) |
| Repair success rate | 0/32 (0.0) |
| Entity resolution accuracy | 0/5 (0.0) |
| Clarification correctness | 0/4 (0.0) |
| Execution statuses | `{"failed": 32, "service_unavailable": 1, "ok": 1, "partial_data": 1, "unsupported": 4, "restricted": 4}` |
| Verification statuses | `{"not_applicable": 41, "partially_verified": 1, "verified": 1}` |
| Primary failure counts | `{"semantic_validation": 7, "schema_validation": 25, "timeout": 1, "none": 8, "domain_classification": 2}` |
| Secondary failure category counts | `{"semantic_invalid_dag": 32, "execution_partial_or_failed": 33, "retrieval_miss": 5, "timeout_or_budget": 1, "evidence_truncation": 1, "domain_misclassification": 2, "wrong_valid_plan": 2, "entity_resolution_error": 6}` |
| Multi-turn breakdown | `{"chained_two_turn_count": 1, "chained_two_turn_ids": ["MT-01"], "injected_context_ambiguity_count": 1, "injected_context_ambiguity_ids": ["MT-02"]}` |
| Latency all p50 / p95 (ms) | 8537.38 / 24778.42 (n=43) |
| Latency planned p50 / p95 (ms) | 9543.52 / 25163.66 (n=39) |
| Planner tokens (prompt / eval) | median 2755.0 / 271.0 (n=73) |
| Answer tokens (prompt / eval) | median 694.0 / 86.0 (n=3) |
| Timeout / budget failures | 1 |

## 2. Experiment H — Completed 19-Op `anyOf` Schema Probe (`nodes` Before `output_node_id`)
```json
{
  "schema_type": "per_op_anyOf_19_ops",
  "nodes_before_output_variant": true,
  "operations_covered": [
    "scan",
    "resolve_entity",
    "search",
    "filter",
    "traverse",
    "join",
    "project",
    "distinct",
    "group",
    "set_operation",
    "aggregate",
    "having",
    "rank",
    "compare",
    "compute",
    "sort",
    "limit",
    "get_details",
    "explain_result"
  ],
  "operations_count": 19,
  "production_schema_operations_count": 19,
  "model": "llama3.2:latest",
  "local_today_used": "2026-12-29",
  "subset_size": 10,
  "grammar_accepted_by_ollama": true,
  "json_parsed_count": 10,
  "qa2_structural_valid_count": 0,
  "qa2_compile_valid_count": 0,
  "qa2_uuid_valid_count": 0,
  "semantic_ok_count": 0,
  "semantic_den": 0,
  "nodes_before_output_observed_count": 10
}
```

## 3. Experiments G & I Status
- Experiment G (few-shot order): `{"skipped": true, "reason": "Stage 1 Addendum: skipped repeating unchanged Exp G"}`
- Experiment I (vector calibration): `{"skipped": true, "reason": "Stage 1 Addendum: skipped repeating unchanged Exp I (thresholds remain None)"}`

### Vector Calibration Limitations (Production Thresholds Remain `None`)
- Dataset size is small (`18` publication pairs, `18` faculty pairs; `50/50` class balance).
- Publication queries closely paraphrase live paper titles, producing optimistic separation.
- Faculty examples disproportionately represent faculty with populated `research_interests` (`19/24` live faculty profiles are empty).
- Therefore threshold selection is **not yet justified**; production thresholds remain uncalibrated (`None`).

## 4. QA-1 Side-by-Side Comparison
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
  "table_3_qa6_v2_corrected_baseline": {
    "model": "llama3.2:latest",
    "n": 43,
    "domain_state_metrics": {
      "raw_planner_call1_domain_state_accuracy": {
        "numerator": 34,
        "denominator": 38,
        "rate": 0.8947
      },
      "raw_planner_last_domain_state_accuracy": {
        "numerator": 34,
        "denominator": 38,
        "rate": 0.8947
      },
      "final_api_domain_state_availability": {
        "numerator": 10,
        "denominator": 43,
        "rate": 0.2326
      },
      "final_api_domain_state_correctness": {
        "numerator": 8,
        "denominator": 43,
        "rate": 0.186
      },
      "planner_failure_rate": {
        "numerator": 33,
        "denominator": 39,
        "rate": 0.8462
      }
    },
    "planner_invoked_count": 39,
    "planner_json_valid_rate": {
      "numerator": 38,
      "denominator": 39,
      "rate": 0.9744
    },
    "qa2_compile_valid_rate": {
      "numerator": 6,
      "denominator": 39,
      "rate": 0.1538
    },
    "answerable_planning_success_all": {
      "numerator": 2,
      "denominator": 33,
      "rate": 0.0606
    },
    "answerable_planning_success_non_manual": {
      "numerator": 2,
      "denominator": 24,
      "rate": 0.0833
    },
    "call1_empty_plan_collapse_rate_on_answerable": {
      "numerator": 18,
      "denominator": 33,
      "rate": 0.5455
    },
    "latency_planned_ms": {
      "n": 39,
      "p50": 9543.52,
      "p95": 25163.66,
      "min": 902.73,
      "max": 28387.75
    }
  }
}
```

## 5. Failure Analysis Summary
Clean: `7` | Failure-bearing: `36` | Total recorded failure entries: `36`

