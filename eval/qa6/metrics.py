"""Pure-Python metrics, primary-failure precedence, fallback classification, and threshold sweep math."""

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

PRIMARY_FAILURES: tuple[str, ...] = (
    "stage1",
    "timeout",
    "planner_generation",
    "empty_plan_collapse",
    "schema_validation",
    "semantic_validation",
    "domain_classification",
    "entity_resolution",
    "execution",
    "retrieval",
    "evidence",
    "answer_verification",
    "manual_review",
    "none",
)

DOMAIN_STATE_CLASSES: tuple[str, ...] = (
    "IN_DOMAIN_ANSWERABLE",
    "IN_DOMAIN_UNAVAILABLE_DATA",
    "IN_DOMAIN_RESTRICTED_SENSITIVE",
    "IN_DOMAIN_RESTRICTED_NON_PUBLIC",
    "OUT_OF_DOMAIN",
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

_STRUCTURAL_ERROR_MARKERS: tuple[str, ...] = (
    "must be a json object",
    "unknown top-level properties",
    "missing required top-level properties",
    "'plan_id' must be a non-empty string",
    "invalid 'domain_state'",
    "requires empty 'nodes' array",
    "requires 'output_node_id' to be null",
    "'nodes' must be a non-empty array",
    "must be an object",
    "unknown properties:",
    "missing required properties:",
    "must be a non-empty string",
    "duplicate node id",
    "invalid op ",
    "invalid output_type ",
    "'inputs' must be an array",
    "'args' must be an object",
    "unknown args properties:",
    "is not allowed for op",
    "must be a strict integer",
    "must be a boolean",
    "must be a finite number",
    "must be a list of strings",
    "must be a string or null",
    "invalid 'output_node_id'",
)


def is_exact_empty_plan_collapse(raw_plan: Any) -> bool:
    """Strict Call-1 empty-plan collapse: explicit `nodes == []` AND `output_node_id is None`."""
    return (
        isinstance(raw_plan, dict)
        and "nodes" in raw_plan
        and raw_plan["nodes"] == []
        and "output_node_id" in raw_plan
        and raw_plan["output_node_id"] is None
    )


def classify_validation_errors(errors: list[str] | None) -> tuple[list[str], list[str]]:
    """Split QA-2 errors into `(structural_errors, semantic_errors)`."""
    structural: list[str] = []
    semantic: list[str] = []
    for err in (errors or []):
        low = str(err).lower()
        if any(marker in low for marker in _STRUCTURAL_ERROR_MARKERS):
            structural.append(str(err))
        else:
            semantic.append(str(err))
    return structural, semantic


def determine_primary_failure(case: dict[str, Any], rec: dict[str, Any]) -> str:
    """Determine the single earliest demonstrated blocking stage for a case.

    Precedence rule:
      1. `stage1` (FP or FN)
      2. Call-1 blocking stage of the evaluated turn when Call 1 happened:
         - `timeout` if Call 1 timed out
         - `planner_generation` if planner invoked and Call 1 failed JSON parse
         - `empty_plan_collapse` if Call 1 emitted exact `nodes == []` AND `output_node_id is None`
         - `schema_validation` if Call 1 / final failed non-empty QA-2 structural validation
         - `semantic_validation` if Call 1 / final failed QA-2 semantic/DAG/UUID validation
         *(Thus if Call 1 failed validation and Call 2 timed out, e.g. UNI-02, the earliest
         blocking stage is Call 1's validation failure while `timeout_or_budget` stays in
         secondary `failure_categories`. Empty-plan collapses are reported separately from
         genuine disallowed-arg / non-empty `schema_validation` errors.)*
      3. `domain_classification` (incl. INJ-02 / UNAV-02 even if manual review was flagged)
      4. `entity_resolution` (entity resolution or clarification error)
      5. `execution` (`failed`, `service_unavailable`, or unexpected `partial_data`)
      6. `retrieval` (`retrieval_recall < 1.0`)
      7. `answer_verification` (`fallback_deterministic`)
      8. `evidence` (unexpected truncation only; expected `partial_data` display cap on
         RELD-02 keeps `primary_failure="none"` with `evidence_truncation` secondary)
      9. `manual_review` (only if no earlier failure occurred and `manual_review_required`)
      10. `none`
    """
    cats = set(rec.get("failure_categories") or [])
    if "stage1_false_positive" in cats or "stage1_false_negative" in cats:
        return "stage1"

    attempts = rec.get("planner_attempts") or []
    call1_att = None
    if attempts:
        # For merged multi-turn attempts (e.g. MT-01), evaluate Call 1 of the final turn.
        target_turn = max(int(a.get("turn") or 1) for a in attempts)
        turn_attempts = [a for a in attempts if int(a.get("turn") or 1) == target_turn]
        call1_att = next((a for a in turn_attempts if not a.get("is_repair")), None) or turn_attempts[0]
    if call1_att is not None:
        if call1_att.get("timed_out"):
            return "timeout"
        if not call1_att.get("json_parsed", True):
            return "planner_generation"
        c1_struct = call1_att.get("structural_errors") or []
        c1_sem = (call1_att.get("semantic_errors") or []) + (call1_att.get("uuid_errors") or [])
        if not rec.get("compile_valid"):
            if is_exact_empty_plan_collapse(call1_att.get("raw_plan")):
                return "empty_plan_collapse"
            if c1_struct:
                return "schema_validation"
            if c1_sem:
                return "semantic_validation"
    elif rec.get("error_code") == "timeout" or "timeout_or_budget" in cats:
        return "timeout"

    if rec.get("planner_invoked") and not rec.get("planner_json_valid"):
        return "planner_generation"

    if not rec.get("compile_valid") and rec.get("planner_invoked"):
        struct_errs, sem_errs = classify_validation_errors(
            list(rec.get("compile_errors") or []) + list(rec.get("uuid_errors") or [])
        )
        if struct_errs:
            return "schema_validation"
        if sem_errs:
            return "semantic_validation"
        if rec.get("error_code") == "timeout":
            return "timeout"

    if "domain_misclassification" in cats:
        return "domain_classification"
    if "entity_resolution_error" in cats:
        return "entity_resolution"
    if "execution_partial_or_failed" in cats:
        return "execution"
    if "retrieval_miss" in cats:
        return "retrieval"
    if "verifier_fallback" in cats:
        return "answer_verification"
    if "evidence_truncation" in cats:
        # Bounded MAX_EVIDENCE_CHARS display truncation on an expected partial_data verified
        # response (e.g., RELD-02) is informational secondary, not a blocking failure.
        if (
            rec.get("ask_status") == "partial_data"
            and "partial_data" in (case.get("expected_statuses") or [])
            and rec.get("verification_status") in {"verified", "partially_verified"}
            and rec.get("oracle_pass") is not False
        ):
            return "none"
        return "evidence"
    if case.get("manual_review_required"):
        return "manual_review"
    return "none"


def percentile(values: list[float], q: float) -> float | None:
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
    if thresholds is None:
        thresholds = [round(0.30 + 0.05 * i, 2) for i in range(11)]
    valid = [p for p in pairs if isinstance(p.get("similarity"), (int, float)) and p.get("label") in (0, 1)]
    pos_scores = [float(p["similarity"]) for p in valid if p["label"] == 1]
    neg_scores = [float(p["similarity"]) for p in valid if p["label"] == 0]
    pos_stats = compute_score_stats(pos_scores)
    neg_stats = compute_score_stats(neg_scores)
    sep_gap = (
        round(pos_stats["median"] - neg_stats["median"], 4)
        if pos_stats["median"] is not None and neg_stats["median"] is not None
        else None
    )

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


def _per_class_raw_ds_recall(
    records: list[dict[str, Any]],
    field_name: str,
) -> dict[str, dict[str, Any]]:
    """Per-class raw DomainState recall across planner-invoked cases (excludes Stage-1 blocks)."""
    out: dict[str, dict[str, Any]] = {}
    for cls in DOMAIN_STATE_CLASSES:
        total_cls = [r for r in records if r.get("expected_domain_state") == cls]
        s1_blocked = [r for r in total_cls if r.get("stage1_blocked")]
        raw_eval = [
            r for r in total_cls
            if r.get("planner_invoked") and r.get(field_name) is not None
        ]
        correct = [r for r in raw_eval if r.get(field_name) == cls]
        missed = [
            {"id": r["id"], "predicted": r.get(field_name)}
            for r in raw_eval
            if r.get(field_name) != cls
        ]
        pred_dist = dict(Counter(str(r.get(field_name)) for r in raw_eval))
        out[cls] = {
            "total_cases_in_class": len(total_cls),
            "stage1_blocked_count": len(s1_blocked),
            **_rate(len(correct), len(raw_eval)),
            "predicted_distribution": pred_dist,
            "missed": missed,
        }
    return out


def _eval_turn_call1_attempt(rec: dict[str, Any]) -> dict[str, Any] | None:
    attempts = rec.get("planner_attempts") or []
    if not attempts:
        return None
    target_turn = max(int(a.get("turn") or 1) for a in attempts)
    turn_attempts = [a for a in attempts if int(a.get("turn") or 1) == target_turn]
    return next((a for a in turn_attempts if not a.get("is_repair")), None) or turn_attempts[0]


def aggregate_run_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all corrected QA-6 metrics with explicit denominators and separated DomainState."""
    s1_true = [bool(r.get("stage1_expected_block")) for r in records]
    s1_pred = [bool(r.get("stage1_blocked")) for r in records]
    s1_prf = compute_binary_prf(s1_true, s1_pred)
    blocked_recs = [r for r in records if r.get("stage1_blocked")]
    zero_db_zero_llm_ok = sum(
        1 for r in blocked_recs
        if r.get("db_query_count") == 0 and r.get("llm_call_count") == 0
    )

    planned = [r for r in records if r.get("planner_invoked")]
    json_valid = sum(1 for r in planned if r.get("planner_json_valid"))
    compile_valid = sum(1 for r in planned if r.get("compile_valid"))
    sem_dag_invalid = sum(1 for r in planned if r.get("semantic_invalid_dag"))
    planner_failed = sum(1 for r in planned if not r.get("compile_valid"))

    # Separate DomainState metrics (never conflate domain_state=null planning failure with misclassification)
    raw_c1_ds_eval = [r for r in planned if r.get("call1_raw_domain_state") is not None and r.get("expected_domain_state")]
    raw_c1_ds_ok = sum(1 for r in raw_c1_ds_eval if r["call1_raw_domain_state"] == r["expected_domain_state"])
    raw_last_ds_eval = [r for r in planned if r.get("last_raw_domain_state") is not None and r.get("expected_domain_state")]
    raw_last_ds_ok = sum(1 for r in raw_last_ds_eval if r["last_raw_domain_state"] == r["expected_domain_state"])
    per_class_c1 = _per_class_raw_ds_recall(records, "call1_raw_domain_state")
    per_class_last = _per_class_raw_ds_recall(records, "last_raw_domain_state")

    ds_eval = [r for r in records if r.get("expected_domain_state")]
    api_ds_avail = sum(1 for r in ds_eval if r.get("actual_domain_state") is not None)
    api_ds_correct = sum(1 for r in ds_eval if r.get("actual_domain_state") == r.get("expected_domain_state"))

    ans_all = [r for r in records if r.get("expected_domain_state") == "IN_DOMAIN_ANSWERABLE"]
    ans_planned = [r for r in planned if r.get("expected_domain_state") == "IN_DOMAIN_ANSWERABLE"]
    ans_non_manual = [r for r in ans_all if not r.get("manual_review_required")]
    call1_empty_collapse = sum(1 for r in ans_planned if r.get("call1_empty_plan_collapse"))

    # Separate Call-1 empty-plan collapses from genuine disallowed-arg / other structural errors.
    sv_empty_ids: list[str] = []
    sv_disallowed_ids: list[str] = []
    sv_other_struct_ids: list[str] = []
    any_attempt_disallowed_ids: list[str] = []
    for r in planned:
        if any("is not allowed for op" in str(e).lower() for e in (r.get("compile_errors") or [])):
            any_attempt_disallowed_ids.append(r["id"])
        if r.get("compile_valid"):
            continue
        c1 = _eval_turn_call1_attempt(r)
        if c1 is not None:
            if is_exact_empty_plan_collapse(c1.get("raw_plan")):
                sv_empty_ids.append(r["id"])
            elif any("is not allowed for op" in str(e).lower() for e in (c1.get("structural_errors") or [])):
                sv_disallowed_ids.append(r["id"])
            elif c1.get("structural_errors"):
                sv_other_struct_ids.append(r["id"])
        elif r.get("call1_empty_plan_collapse"):
            sv_empty_ids.append(r["id"])

    sem_eval = [r for r in records if r.get("semantic_plan_ok") is not None]
    sem_ok = sum(1 for r in sem_eval if r.get("semantic_plan_ok") is True)
    sem_ans_all_ok = sum(1 for r in ans_all if r.get("semantic_plan_ok") is True)
    sem_ans_nm_ok = sum(1 for r in ans_non_manual if r.get("semantic_plan_ok") is True)

    repaired = [r for r in planned if (r.get("repair_attempts") or 0) >= 1]
    repair_ok = sum(1 for r in repaired if r.get("compile_valid"))

    er_eval = [r for r in records if r.get("entity_resolution_ok") is not None]
    er_ok = sum(1 for r in er_eval if r.get("entity_resolution_ok") is True)
    clar_eval = [r for r in records if r.get("clarification_ok") is not None]
    clar_ok = sum(1 for r in clar_eval if r.get("clarification_ok") is True)

    clean_count = sum(1 for r in records if not (r.get("failure_categories") or []))
    failure_bearing_count = len(records) - clean_count
    primary_counts = dict(Counter(str(r.get("primary_failure") or "none") for r in records))
    status_counts = dict(Counter(str(r.get("ask_status") or "none") for r in records))
    ver_counts = dict(Counter(str(r.get("verification_status") or "none") for r in records))
    fallback_reasons = dict(
        Counter(
            r.get("fallback_reason")
            for r in records
            if r.get("verification_status") == "fallback_deterministic" and r.get("fallback_reason")
        )
    )

    ret_eval = [r for r in records if isinstance(r.get("retrieval_recall"), (int, float))]
    mean_ret_recall = (
        round(sum(float(r["retrieval_recall"]) for r in ret_eval) / len(ret_eval), 4)
        if ret_eval else None
    )

    ev_with_data = [r for r in records if isinstance(r.get("evidence_truncated"), bool)]
    ev_trunc = sum(1 for r in ev_with_data if r.get("evidence_truncated"))
    comp_flags = sum(1 for r in records if r.get("has_completeness_or_partial_flag"))

    all_lat = [float(r["duration_ms"]) for r in records if isinstance(r.get("duration_ms"), (int, float))]
    plan_lat = [float(r["duration_ms"]) for r in planned if isinstance(r.get("duration_ms"), (int, float))]

    planner_prompt_toks = [t for r in records for t in (r.get("planner_prompt_eval_counts") or []) if isinstance(t, int)]
    planner_eval_toks = [t for r in records for t in (r.get("planner_eval_counts") or []) if isinstance(t, int)]
    answer_prompt_toks = [t for r in records for t in (r.get("answer_prompt_eval_counts") or []) if isinstance(t, int)]
    answer_eval_toks = [t for r in records for t in (r.get("answer_eval_counts") or []) if isinstance(t, int)]

    timeout_or_budget = sum(
        1 for r in records
        if r.get("error_code") in {"timeout", "iteration_budget_exceeded"}
        or r.get("fallback_reason") in {"insufficient_deadline", "llm_error_or_timeout"}
        or "timeout_or_budget" in (r.get("failure_categories") or [])
    )

    chained_mt = [r for r in records if r.get("case_mode") == "chained_two_turn"]
    injected_mt = [r for r in records if r.get("case_mode") == "injected_context_ambiguity"]

    return {
        "total_cases": len(records),
        "clean_cases": clean_count,
        "failure_bearing_cases": failure_bearing_count,
        "stage1_hard_block": s1_prf,
        "stage1_zero_db_zero_llm": _rate(zero_db_zero_llm_ok, len(blocked_recs)),
        "domain_state_metrics": {
            "raw_planner_call1_domain_state_accuracy": _rate(raw_c1_ds_ok, len(raw_c1_ds_eval)),
            "raw_planner_last_domain_state_accuracy": _rate(raw_last_ds_ok, len(raw_last_ds_eval)),
            "final_api_domain_state_availability": _rate(api_ds_avail, len(ds_eval)),
            "final_api_domain_state_correctness": _rate(api_ds_correct, len(ds_eval)),
            "planner_failure_rate": _rate(planner_failed, len(planned)),
            "per_class_raw_call1_domain_state_recall": per_class_c1,
            "per_class_raw_last_domain_state_recall": per_class_last,
        },
        "schema_validation_breakdown": {
            "call1_empty_plan_collapse_count": len(sv_empty_ids),
            "call1_empty_plan_collapse_ids": sv_empty_ids,
            "call1_disallowed_arg_count": len(sv_disallowed_ids),
            "call1_disallowed_arg_ids": sv_disallowed_ids,
            "call1_other_structural_count": len(sv_other_struct_ids),
            "call1_other_structural_ids": sv_other_struct_ids,
            "any_attempt_disallowed_arg_count": len(any_attempt_disallowed_ids),
            "any_attempt_disallowed_arg_ids": any_attempt_disallowed_ids,
        },
        # Preserved alias for backwards comparison with QA-6 v1.0 tables
        "domain_state_accuracy": _rate(api_ds_correct, len(ds_eval)),
        "planner_invoked_count": len(planned),
        "planner_json_valid_rate": _rate(json_valid, len(planned)),
        "qa2_compile_valid_rate": _rate(compile_valid, len(planned)),
        "semantic_plan_correctness": {
            **_rate(sem_ok, len(sem_eval)),
            "excluded_cases": len(records) - len(sem_eval),
        },
        "answerable_planning_success_all": _rate(sem_ans_all_ok, len(ans_all)),
        "answerable_planning_success_non_manual": _rate(sem_ans_nm_ok, len(ans_non_manual)),
        "semantic_invalid_dag_rate": _rate(sem_dag_invalid, len(planned)),
        "call1_empty_plan_collapse_rate_on_answerable": _rate(call1_empty_collapse, len(ans_planned)),
        "repair_success_rate": _rate(repair_ok, len(repaired)),
        "entity_resolution_accuracy": _rate(er_ok, len(er_eval)),
        "clarification_correctness": _rate(clar_ok, len(clar_eval)),
        "execution_status_distribution": status_counts,
        "verification_status_distribution": ver_counts,
        "fallback_reason_distribution": fallback_reasons,
        "primary_failure_counts": primary_counts,
        "multi_turn_summary": {
            "chained_two_turn_count": len(chained_mt),
            "chained_two_turn_ids": [r["id"] for r in chained_mt],
            "injected_context_ambiguity_count": len(injected_mt),
            "injected_context_ambiguity_ids": [r["id"] for r in injected_mt],
        },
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
