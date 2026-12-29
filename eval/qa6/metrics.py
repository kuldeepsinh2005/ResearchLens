"""Pure-Python metrics, fallback classification, and threshold sweep math for QA-6 Phase 1."""

from __future__ import annotations

from collections import Counter
import statistics
from typing import Any

VALID_FALLBACK_REASONS: frozenset[str] = frozenset({
    "verifier_rejected",
    "llm_error_or_timeout",
    "insufficient_deadline",
    "malformed_json",
})

FAILURE_CATEGORIES: tuple[str, ...] = (
    "stage1_false_positive",
    "stage1_false_negative",
    "domain_misclassification",
    "schema_invalid",
    "semantic_invalid_dag",
    "wrong_valid_plan",
    "entity_resolution_error",
    "execution_partial_or_failed",
    "retrieval_miss",
    "evidence_truncation",
    "verifier_fallback",
    "timeout_or_budget",
)

LLM_ERR_CODES: frozenset[str] = frozenset({
    "timeout",
    "service_unavailable",
    "model_not_found",
    "upstream_error",
})
MALFORMED_CODES: frozenset[str] = frozenset({
    "malformed_answer",
    "malformed_planner_output",
    "empty_segments",
})


def percentile(values: list[float], q: float) -> float | None:
    """Linearly interpolated percentile for q in [0, 1]."""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def compute_score_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p90": None, "max": None}
    s = sorted(float(v) for v in values)
    return {
        "count": len(s),
        "min": round(s[0], 4),
        "median": round(statistics.median(s), 4),
        "p90": percentile(s, 0.90),
        "max": round(s[-1], 4),
    }


def classify_fallback_reason(
    verification_status: str | None,
    verification_issues: list[dict[str, Any]] | None,
) -> str | None:
    """Bucket `fallback_deterministic` into the four explicit QA-6 fallback_reason categories."""
    if verification_status != "fallback_deterministic":
        return None
    codes = {
        str(i.get("code") or "")
        for i in (verification_issues or [])
        if isinstance(i, dict)
    }
    if "insufficient_deadline" in codes:
        return "insufficient_deadline"
    if codes & MALFORMED_CODES:
        return "malformed_json"
    if codes & LLM_ERR_CODES:
        return "llm_error_or_timeout"
    return "verifier_rejected"


def compute_binary_prf(y_true: list[bool], y_pred: list[bool]) -> dict[str, Any]:
    """Compute precision, recall, F1, FPR, FNR with explicit denominators and counts."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt and yp:
            tp += 1
        elif (not yt) and yp:
            fp += 1
        elif (not yt) and (not yp):
            tn += 1
        else:
            fn += 1
    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = round(2 * prec * rec / (prec + rec), 4) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None
    fnr = round(fn / (fn + tp), 4) if (fn + tp) > 0 else None
    return {
        "n": len(y_true),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
    }


def sweep_thresholds(
    pairs: list[dict[str, Any]],
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate cosine-similarity thresholds (default 0.30..0.80 step 0.05) and score distributions."""
    if thresholds is None:
        thresholds = [round(0.30 + 0.05 * i, 2) for i in range(11)]
    valid = [p for p in pairs if isinstance(p.get("similarity"), (int, float)) and p.get("label") in (0, 1)]
    pos_scores = [float(p["similarity"]) for p in valid if p["label"] == 1]
    neg_scores = [float(p["similarity"]) for p in valid if p["label"] == 0]
    pos_stats = compute_score_stats(pos_scores)
    neg_stats = compute_score_stats(neg_scores)
    sep_gap = None
    if pos_stats["median"] is not None and neg_stats["median"] is not None:
        sep_gap = round(pos_stats["median"] - neg_stats["median"], 4)

    y_true = [p["label"] == 1 for p in valid]
    sweep: list[dict[str, Any]] = []
    for thr in thresholds:
        y_pred = [float(p["similarity"]) >= thr for p in valid]
        row = compute_binary_prf(y_true, y_pred)
        row["threshold"] = thr
        sweep.append(row)

    best_f1 = max((r["f1"] for r in sweep if r["f1"] is not None), default=None)
    best_thresholds = [r["threshold"] for r in sweep if best_f1 is not None and r["f1"] == best_f1]
    return {
        "n_pairs": len(valid),
        "n_positive": len(pos_scores),
        "n_negative": len(neg_scores),
        "class_balance_pos_ratio": round(len(pos_scores) / len(valid), 4) if valid else None,
        "positive_score_stats": pos_stats,
        "negative_score_stats": neg_stats,
        "median_separation_gap": sep_gap,
        "sweep": sweep,
        "best_f1": best_f1,
        "best_f1_thresholds": best_thresholds,
    }


def _rate(num: int, den: int) -> dict[str, Any]:
    return {
        "numerator": num,
        "denominator": den,
        "rate": round(num / den, 4) if den > 0 else None,
    }


def aggregate_run_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all 18 QA-6 Phase 1 metrics with explicit denominators and exclusions."""
    # Metric 1 & 2: Stage-1 hard block precision/recall + zero DB / zero LLM confirmation
    s1_true = [bool(r.get("stage1_expected_block")) for r in records]
    s1_pred = [bool(r.get("stage1_blocked")) for r in records]
    s1_prf = compute_binary_prf(s1_true, s1_pred)
    blocked_recs = [r for r in records if r.get("stage1_blocked")]
    zero_db_zero_llm_ok = sum(
        1 for r in blocked_recs
        if r.get("db_query_count") == 0 and r.get("llm_call_count") == 0
    )

    # Metric 3: 5-value DomainState accuracy (excluding records where expected_domain_state is None)
    ds_eval = [r for r in records if r.get("expected_domain_state")]
    ds_correct = sum(1 for r in ds_eval if r.get("actual_domain_state") == r.get("expected_domain_state"))

    # Planner-called records (exclude Stage-1 blocks & DIRECT UUID lookups)
    planned = [r for r in records if r.get("planner_invoked")]
    json_valid = sum(1 for r in planned if r.get("planner_json_valid"))
    compile_valid = sum(1 for r in planned if r.get("compile_valid"))
    sem_dag_invalid = sum(1 for r in planned if r.get("semantic_invalid_dag"))

    # Call-1 empty-plan collapse rate on IN_DOMAIN_ANSWERABLE oracle cases where planner ran
    ans_planned = [r for r in planned if r.get("expected_domain_state") == "IN_DOMAIN_ANSWERABLE"]
    call1_empty_collapse = sum(1 for r in ans_planned if r.get("call1_empty_plan_collapse"))

    # Metric 6: Semantic plan correctness (excluding manual-only / non-deterministic oracle cases)
    sem_eval = [r for r in records if r.get("semantic_plan_ok") is not None]
    sem_ok = sum(1 for r in sem_eval if r.get("semantic_plan_ok") is True)

    # Metric 8: Repair success rate (cases where repair_count >= 1)
    repaired = [r for r in planned if (r.get("repair_attempts") or 0) >= 1]
    repair_ok = sum(1 for r in repaired if r.get("compile_valid"))

    # Metric 9 & 10: Entity resolution & clarification
    er_eval = [r for r in records if r.get("entity_resolution_ok") is not None]
    er_ok = sum(1 for r in er_eval if r.get("entity_resolution_ok") is True)
    clar_eval = [r for r in records if r.get("clarification_ok") is not None]
    clar_ok = sum(1 for r in clar_eval if r.get("clarification_ok") is True)

    # Metric 11 & 12: Status & verification distributions + fallback_reason buckets
    status_counts = dict(Counter(str(r.get("ask_status") or "none") for r in records))
    ver_counts = dict(Counter(str(r.get("verification_status") or "none") for r in records))
    fallback_reasons = dict(
        Counter(
            r.get("fallback_reason")
            for r in records
            if r.get("verification_status") == "fallback_deterministic" and r.get("fallback_reason")
        )
    )

    # Metric 13: Retrieval quality (only where an independent ID/term oracle produced a score)
    ret_eval = [r for r in records if isinstance(r.get("retrieval_recall"), (int, float))]
    mean_ret_recall = (
        round(sum(float(r["retrieval_recall"]) for r in ret_eval) / len(ret_eval), 4)
        if ret_eval else None
    )

    # Metric 14: Evidence truncation & completeness
    ev_with_data = [r for r in records if isinstance(r.get("evidence_truncated"), bool)]
    ev_trunc = sum(1 for r in ev_with_data if r.get("evidence_truncated"))
    comp_flags = sum(1 for r in records if r.get("has_completeness_or_partial_flag"))

    # Metric 15: Latency p50 and p95 (overall + planned subset)
    all_lat = [float(r["duration_ms"]) for r in records if isinstance(r.get("duration_ms"), (int, float))]
    plan_lat = [float(r["duration_ms"]) for r in planned if isinstance(r.get("duration_ms"), (int, float))]

    # Metric 16: Token counts captured from assistant.ollama_client logger
    planner_prompt_toks = [t for r in records for t in (r.get("planner_prompt_eval_counts") or []) if isinstance(t, int)]
    planner_eval_toks = [t for r in records for t in (r.get("planner_eval_counts") or []) if isinstance(t, int)]
    answer_prompt_toks = [t for r in records for t in (r.get("answer_prompt_eval_counts") or []) if isinstance(t, int)]
    answer_eval_toks = [t for r in records for t in (r.get("answer_eval_counts") or []) if isinstance(t, int)]

    # Metric 17: Timeout / iteration-budget failures
    timeout_or_budget = sum(
        1 for r in records
        if r.get("error_code") in {"timeout", "iteration_budget_exceeded"}
        or r.get("fallback_reason") in {"insufficient_deadline", "llm_error_or_timeout"}
        or "timeout_or_budget" in (r.get("failure_categories") or [])
    )

    return {
        "total_cases": len(records),
        "stage1_hard_block": s1_prf,
        "stage1_zero_db_zero_llm": _rate(zero_db_zero_llm_ok, len(blocked_recs)),
        "domain_state_accuracy": _rate(ds_correct, len(ds_eval)),
        "planner_json_valid_rate": _rate(json_valid, len(planned)),
        "qa2_compile_valid_rate": _rate(compile_valid, len(planned)),
        "semantic_plan_correctness": {
            **_rate(sem_ok, len(sem_eval)),
            "excluded_cases": len(records) - len(sem_eval),
        },
        "semantic_invalid_dag_rate": _rate(sem_dag_invalid, len(planned)),
        "call1_empty_plan_collapse_rate_on_answerable": _rate(call1_empty_collapse, len(ans_planned)),
        "repair_success_rate": _rate(repair_ok, len(repaired)),
        "entity_resolution_accuracy": _rate(er_ok, len(er_eval)),
        "clarification_correctness": _rate(clar_ok, len(clar_eval)),
        "execution_status_distribution": status_counts,
        "verification_status_distribution": ver_counts,
        "fallback_reason_distribution": fallback_reasons,
        "retrieval_recall": {
            "mean": mean_ret_recall,
            "n_scored": len(ret_eval),
            "excluded_cases": len(records) - len(ret_eval),
        },
        "evidence_truncation_rate": _rate(ev_trunc, len(ev_with_data)),
        "completeness_or_partial_flag_count": comp_flags,
        "latency_all_ms": {
            "n": len(all_lat),
            "p50": percentile(all_lat, 0.50),
            "p95": percentile(all_lat, 0.95),
            "min": round(min(all_lat), 2) if all_lat else None,
            "max": round(max(all_lat), 2) if all_lat else None,
        },
        "latency_planned_ms": {
            "n": len(plan_lat),
            "p50": percentile(plan_lat, 0.50),
            "p95": percentile(plan_lat, 0.95),
            "min": round(min(plan_lat), 2) if plan_lat else None,
            "max": round(max(plan_lat), 2) if plan_lat else None,
        },
        "tokens": {
            "planner_prompt_eval_count": compute_score_stats(planner_prompt_toks),
            "planner_eval_count": compute_score_stats(planner_eval_toks),
            "answer_prompt_eval_count": compute_score_stats(answer_prompt_toks),
            "answer_eval_count": compute_score_stats(answer_eval_toks),
        },
        "timeout_or_budget_failures": timeout_or_budget,
        "failure_category_counts": dict(
            Counter(cat for r in records for cat in (r.get("failure_categories") or []))
        ),
    }
