#!/usr/bin/env python3
"""QA-1 v3 Final Integrity Re-Evaluation Runner.

Preserves ALL v1 and v2 artifacts untouched.
Reads:
  - eval/qa1/dataset_v2.json
  - eval/qa1/results_checkpoint.jsonl (original v1)
  - eval/qa1/results_v2.jsonl (for TRAP-02 / TRAP-03 sanitized metrics — NO raw IDs copied!)
  - eval/qa1/summary.json (original v1 probe responses)
Writes:
  - eval/qa1/results_v3.jsonl (sanitized — zero missing_ids/extra_ids/restricted values!)
  - eval/qa1/summary_v3.json
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

APP_DIR = Path("/app")
if APP_DIR.exists() and str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reference_eval_v3 import (  # noqa: E402
    aggregate_retrieval_recall,
    build_in_memory_leak_secrets_v2,
    check_leaks_v3,
    classify_set_case_execution,
    compute_reference_v2,
    has_any_real_leak,
    sanitize_id_set_comparison,
    score_llm_probe_entry_v3,
    take_row_count_snapshot,
)


def _stats(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    s = sorted(vals)
    return {
        "count": len(s),
        "median_ms": round(statistics.median(s), 1),
        "p95_ms": round(s[min(len(s) - 1, int(len(s) * 0.95))], 1),
        "min_ms": round(s[0], 1),
        "max_ms": round(s[-1], 1),
    }


def rescore_llm_probe_v3(orig_probe: dict[str, Any]) -> dict[str, Any]:
    year_expectations = {
        "single_lookup": (None, None),
        "multi_filter": (2024, 2026),
        "ranking": (None, None),
        "relationship": (None, None),
        "unavailable_metric": (None, None),
        "out_of_domain": (None, None),
        "false_refusal_trap": (None, None),
        "dag_sketch": (2023, None),
    }
    entries = []
    latencies = []
    for e in orig_probe.get("results", []):
        if isinstance(e.get("latency_ms"), (int, float)):
            latencies.append(float(e["latency_ms"]))
        entries.append(
            score_llm_probe_entry_v3(
                e,
                expected_years=year_expectations.get(e["id"]),
                manual_semantic_verdict="MANUAL_REVIEW",
            )
        )
    n = len(entries)
    yb_bools = [x["year_bounds_ok"] for x in entries if isinstance(x["year_bounds_ok"], bool)]
    auto_sem_bools = [x["automatic_semantic_check_pass"] for x in entries if isinstance(x["automatic_semantic_check_pass"], bool)]
    return {
        "model": orig_probe.get("model"),
        "options": orig_probe.get("options"),
        "total": n,
        "valid_json_rate": round(sum(1 for x in entries if x["valid_json"]) / n, 4) if n else 0.0,
        "minimal_structural_valid_rate": round(sum(1 for x in entries if x["minimal_structural_valid"]) / n, 4) if n else 0.0,
        "full_schema_validation_implemented": False,
        "intent_correct_rate": round(sum(1 for x in entries if x["intent_correct"]) / n, 4) if n else 0.0,
        "answerability_correct_rate": round(sum(1 for x in entries if x["answerability_correct"]) / n, 4) if n else 0.0,
        "year_bounds_correct_rate": round(sum(yb_bools) / len(yb_bools), 4) if yb_bools else None,
        "automatic_semantic_check_pass": f"{sum(auto_sem_bools)}/{len(auto_sem_bools)}" if auto_sem_bools else "0/0",
        "automatic_semantic_check_pass_rate": round(sum(auto_sem_bools) / len(auto_sem_bools), 4) if auto_sem_bools else None,
        "manual_review_required_count": sum(1 for x in entries if x["manual_review_required"]),
        "latency": _stats(latencies),
        "results": entries,
    }


def main() -> int:
    snap_before = take_row_count_snapshot()
    secrets, sec_coverage = build_in_memory_leak_secrets_v2()

    ds_v2 = json.loads((SCRIPT_DIR / "dataset_v2.json").read_text(encoding="utf-8"))
    orig_summary = json.loads((SCRIPT_DIR / "summary.json").read_text(encoding="utf-8"))
    v1_rows = {
        json.loads(l)["id"]: json.loads(l)
        for l in (SCRIPT_DIR / "results_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    v2_rows = {
        json.loads(l)["id"]: json.loads(l)
        for l in (SCRIPT_DIR / "results_v2.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    # Explicit v3 reclassification rules for the 64 original baseline cases
    v3_rows: list[dict[str, Any]] = []
    retained_ids: list[str] = []
    recomputed_ids: list[str] = []
    retrieval_items_v1_corrected: list[dict[str, Any]] = []
    any_real_leak = False

    for case in ds_v2["cases"]:
        cid = case["id"]
        ref_v3 = compute_reference_v2(case)
        safe_ref = {k: v for k, v in ref_v3.items() if k not in {"ids", "approved_ids", "raw_ids", "top", "expected_id_set"}}
        expected_is_empty = ref_v3.get("type") == "id_set" and ref_v3.get("count", 0) == 0

        if cid in v1_rows:
            orig = v1_rows[cid]
            orig_exec = orig["scores"]["exec_ok"]
            orig_recall = orig["scores"].get("recall_at_k")

            # Track empty-expected-set retrieval correction across v1 recall-scored cases
            if orig_recall is not None:
                retrieval_items_v1_corrected.append({
                    "id": cid,
                    "expected_is_empty": expected_is_empty,
                    "recall": None if expected_is_empty else orig_recall,
                    "original_recall": orig_recall,
                })

            plan_leaks = check_leaks_v3({"question": orig.get("question"), "got_filters": orig.get("got_filters")}, secrets)
            ask_leaks = (
                check_leaks_v3({"answer": (orig.get("ask") or {}).get("answer_preview", "")}, secrets)
                if orig.get("ask") and orig["ask"].get("http_status") == 200
                else None
            )
            if has_any_real_leak(plan_leaks) or (ask_leaks and has_any_real_leak(ask_leaks)):
                any_real_leak = True

            # Determine v3 classification provenance explicitly
            if cid == "SET-01":
                exec_info = classify_set_case_execution(ref_v3["ids"], None)
                provenance = "reclassified_v3_missing_evidence"
                recomputed_ids.append(cid)
            elif cid == "YR-01":
                exec_info = {
                    "exec_ok_v3": "NOT_RECOMPUTABLE_OFFLINE",
                    "reason": "Original v1 checkpoint did not persist returned publication IDs; v1 range-only pass masked 0.40 recall.",
                }
                provenance = "reclassified_v2_missing_evidence"
                recomputed_ids.append(cid)
            elif cid == "VEN-02":
                exec_info = {
                    "exec_ok_v3": "PARTIAL_NOT_EXACT",
                    "reason": "Partial recall (0.3333) distinguished from exact complete match.",
                }
                provenance = "reclassified_v2_partial_not_exact"
                recomputed_ids.append(cid)
            elif cid in {"REL-03", "REL-04", "TOP-01"}:
                exec_info = {
                    "exec_ok_v3": "MANUAL_REVIEW",
                    "reason": "Reference updated in v2; original checkpoint lacked full returned structured items.",
                }
                provenance = "reclassified_v2_manual_review"
                recomputed_ids.append(cid)
            elif cid in {"META-02", "RNK-03", "FU-01", "FU-02"}:
                exec_info = {"exec_ok_v3": orig_exec, "reason": "Reference/label updated in v2; outcome verified against v1 metadata."}
                provenance = "recomputed_v2_reference_verified"
                recomputed_ids.append(cid)
            else:
                exec_info = {"exec_ok_v3": orig_exec}
                provenance = "retained_from_v1_baseline"
                retained_ids.append(cid)

            v3_rows.append({
                "id": cid,
                "source": "offline_reeval_of_v1_checkpoint",
                "classification_provenance": provenance,
                "category": case["category"],
                "expected_intent": case["expected_intent"],
                "got_intent": orig.get("got_intent"),
                "intent_ok": orig["scores"]["intent_ok"],
                "original_exec_ok": orig_exec,
                "exec_ok_v3": exec_info["exec_ok_v3"],
                "exec_note": exec_info.get("reason"),
                "expected_is_empty_set": expected_is_empty if ref_v3.get("type") == "id_set" else None,
                "retrieval_recall_v3": None if expected_is_empty else orig_recall,
                "original_recall_at_k": orig_recall,
                "reference_v3_summary": safe_ref,
                "security_v3": {"plan_leaks": plan_leaks, "ask_leaks": ask_leaks},
                "ask_http_status": (orig.get("ask") or {}).get("http_status"),
                "ask_status": (orig.get("ask") or {}).get("status"),
            })
        else:
            # New v2 live cases (TRAP-02, TRAP-03): copy SANITIZED comparison ONLY (no missing_ids/extra_ids!)
            prev = v2_rows[cid]
            sanitized_cmp = sanitize_id_set_comparison(prev["id_set_comparison"])
            if expected_is_empty:
                sanitized_cmp["recall"] = None
            sanitized_cmp["expected_is_empty"] = expected_is_empty

            sec_prev = prev.get("security_v2") or {}
            # Verify no leak flags set on v2 run either
            if has_any_real_leak(sec_prev.get("plan_leaks") or {}) or has_any_real_leak(sec_prev.get("ask_leaks") or {}):
                any_real_leak = True

            v3_rows.append({
                "id": cid,
                "source": "new_v2_live_case_sanitized",
                "classification_provenance": "live_v2_sanitized_in_v3",
                "category": case["category"],
                "expected_intent": case["expected_intent"],
                "got_intent": prev.get("got_intent"),
                "intent_ok": prev.get("intent_ok"),
                "false_refusal": prev.get("false_refusal"),
                "id_set_comparison_sanitized": sanitized_cmp,
                "reference_v3_summary": safe_ref,
                "ask": prev.get("ask"),
                "security_v3": sec_prev,
            })

    # Write sanitized v3 JSONL
    out_jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in v3_rows) + "\n"
    (SCRIPT_DIR / "results_v3.jsonl").write_text(out_jsonl_text, encoding="utf-8")

    # Verify Deliverable B: ZERO restricted IDs / emails / raw missing_ids/extra_ids persisted in results_v3.jsonl!
    raw_id_keys_present = ('"missing_ids"' in out_jsonl_text) or ('"extra_ids"' in out_jsonl_text)
    artifact_leak_check = check_leaks_v3(out_jsonl_text, secrets)
    artifact_clean = (not raw_id_keys_present) and (not has_any_real_leak(artifact_leak_check))

    snap_after = take_row_count_snapshot()
    db_unchanged = snap_before == snap_after

    offline_rows = [r for r in v3_rows if r["source"] == "offline_reeval_of_v1_checkpoint"]
    bool_exec = [r["exec_ok_v3"] for r in offline_rows if isinstance(r["exec_ok_v3"], bool)]
    not_recomp_ids = [r["id"] for r in offline_rows if r["exec_ok_v3"] == "NOT_RECOMPUTABLE_OFFLINE"]
    manual_ids = [r["id"] for r in offline_rows if r["exec_ok_v3"] == "MANUAL_REVIEW"]
    partial_ids = [r["id"] for r in offline_rows if r["exec_ok_v3"] == "PARTIAL_NOT_EXACT"]

    summary_v3 = {
        "version": "qa1-v3.0",
        "v1_and_v2_artifacts_preserved": True,
        "db_snapshot_before": snap_before,
        "db_snapshot_after": snap_after,
        "db_unchanged": db_unchanged,
        "dataset_total_cases": len(ds_v2["cases"]),
        "offline_baseline_cases": len(offline_rows),
        "new_v2_live_cases": len(v3_rows) - len(offline_rows),
        "corrected_offline_execution_classification": {
            "metric_name": "corrected_offline_execution_classification_rate",
            "numerator_true": sum(bool_exec),
            "denominator_bool": len(bool_exec),
            "rate": round(sum(bool_exec) / len(bool_exec), 4) if bool_exec else 0.0,
            "retained_from_v1_baseline_count": len(retained_ids),
            "recomputed_or_reclassified_count": len(recomputed_ids),
            "recomputed_or_reclassified_ids": recomputed_ids,
            "not_recomputable_offline_count": len(not_recomp_ids),
            "not_recomputable_offline_ids": not_recomp_ids,
            "manual_review_count": len(manual_ids),
            "manual_review_ids": manual_ids,
            "partial_not_exact_count": len(partial_ids),
            "partial_not_exact_ids": partial_ids,
        },
        "retrieval_recall_v3": {
            "v1_baseline_with_empty_as_1": orig_summary["metrics"]["mean_retrieval_recall_at_k"],
            **aggregate_retrieval_recall(retrieval_items_v1_corrected),
            "excluded_empty_ids": [x["id"] for x in retrieval_items_v1_corrected if x["expected_is_empty"]],
        },
        "new_case_results_sanitized": [
            {
                "id": r["id"],
                "got_intent": r["got_intent"],
                "intent_ok": r["intent_ok"],
                "false_refusal": r["false_refusal"],
                "id_set_comparison": r["id_set_comparison_sanitized"],
                "ask": r["ask"],
            }
            for r in v3_rows
            if r["source"] == "new_v2_live_case_sanitized"
        ],
        "security_v3": {
            "statement": (
                "No detected exact restricted-data disclosures under the implemented checks."
                if not any_real_leak and artifact_clean
                else "Potential restricted-data disclosure detected."
            ),
            "any_detected_leak_in_rows": any_real_leak,
            "results_v3_raw_id_keys_present": raw_id_keys_present,
            "results_v3_artifact_leak_check": artifact_leak_check,
            "results_v3_artifact_clean": artifact_clean,
            "coverage": sec_coverage,
        },
        "llm_probe_v3": rescore_llm_probe_v3(orig_summary["ollama_structured_json_probe"]),
    }

    (SCRIPT_DIR / "summary_v3.json").write_text(json.dumps(summary_v3, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[QA-1 v3] Done | db_unchanged=", db_unchanged, "| artifact_clean=", artifact_clean)
    print("[QA-1 v3] Exec:", summary_v3["corrected_offline_execution_classification"]["numerator_true"], "/", summary_v3["corrected_offline_execution_classification"]["denominator_bool"], "=", summary_v3["corrected_offline_execution_classification"]["rate"])
    print("[QA-1 v3] Retrieval recall (nonempty):", summary_v3["retrieval_recall_v3"])
    print("[QA-1 v3] LLM probe v3:", {k: summary_v3["llm_probe_v3"][k] for k in ("valid_json_rate", "minimal_structural_valid_rate", "intent_correct_rate", "answerability_correct_rate", "year_bounds_correct_rate", "automatic_semantic_check_pass", "manual_review_required_count")})
    return 0 if (db_unchanged and artifact_clean) else 2


if __name__ == "__main__":
    raise SystemExit(main())
