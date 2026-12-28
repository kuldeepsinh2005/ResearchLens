#!/usr/bin/env python3
"""QA-1 v3.1 Final Verification Re-Evaluation Runner.

Preserves ALL v1, v2, and v3 artifacts untouched.
Reads existing dataset/checkpoints/probe responses; zero live API or Ollama calls.
Writes versioned outputs: `results_v3_1.jsonl` and `summary_v3_1.json`.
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

from reference_eval_v3_1 import (  # noqa: E402
    build_in_memory_leak_secrets_v2,
    check_leaks_v3_1,
    has_any_real_leak,
    score_llm_probe_entry_v3_1,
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


def rescore_llm_probe_v3_1(orig_probe: dict[str, Any]) -> dict[str, Any]:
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
            score_llm_probe_entry_v3_1(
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
        "structural_validity_gates_semantic_check": True,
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

    orig_summary = json.loads((SCRIPT_DIR / "summary.json").read_text(encoding="utf-8"))
    v3_summary = json.loads((SCRIPT_DIR / "summary_v3.json").read_text(encoding="utf-8"))
    v1_rows = {
        json.loads(l)["id"]: json.loads(l)
        for l in (SCRIPT_DIR / "results_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    v3_rows = [
        json.loads(l)
        for l in (SCRIPT_DIR / "results_v3.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    v3_1_rows: list[dict[str, Any]] = []
    any_real_leak = False

    for r in v3_rows:
        cid = r["id"]
        new_r = dict(r)
        if r["source"] == "offline_reeval_of_v1_checkpoint":
            orig = v1_rows[cid]
            plan_leaks = check_leaks_v3_1({"question": orig.get("question"), "got_filters": orig.get("got_filters")}, secrets)
            ask_leaks = (
                check_leaks_v3_1({"answer": (orig.get("ask") or {}).get("answer_preview", "")}, secrets)
                if orig.get("ask") and orig["ask"].get("http_status") == 200
                else None
            )
            if has_any_real_leak(plan_leaks) or (ask_leaks and has_any_real_leak(ask_leaks)):
                any_real_leak = True
            new_r.pop("security_v3", None)
            new_r["security_v3_1"] = {"plan_leaks": plan_leaks, "ask_leaks": ask_leaks}
        else:
            # Re-verify sanitized v2 live rows with v3.1 boundary-aware checker
            row_leaks = check_leaks_v3_1(r, secrets)
            if has_any_real_leak(row_leaks):
                any_real_leak = True
            new_r.pop("security_v3", None)
            new_r["security_v3_1"] = {"sanitized_row_leaks": row_leaks}
        v3_1_rows.append(new_r)

    out_jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in v3_1_rows) + "\n"
    (SCRIPT_DIR / "results_v3_1.jsonl").write_text(out_jsonl_text, encoding="utf-8")

    raw_id_keys_present = ('"missing_ids"' in out_jsonl_text) or ('"extra_ids"' in out_jsonl_text)
    artifact_leak_check = check_leaks_v3_1(out_jsonl_text, secrets)
    artifact_clean = (not raw_id_keys_present) and (not has_any_real_leak(artifact_leak_check))

    snap_after = take_row_count_snapshot()
    db_unchanged = snap_before == snap_after

    summary_v3_1 = {
        "version": "qa1-v3.1",
        "previous_artifacts_preserved": True,
        "db_snapshot_before": snap_before,
        "db_snapshot_after": snap_after,
        "db_unchanged": db_unchanged,
        "dataset_total_cases": len(v3_1_rows),
        "offline_baseline_cases": v3_summary["offline_baseline_cases"],
        "new_v2_live_cases": v3_summary["new_v2_live_cases"],
        "corrected_offline_execution_classification": v3_summary["corrected_offline_execution_classification"],
        "retrieval_recall_v3": v3_summary["retrieval_recall_v3"],
        "new_case_results_sanitized": v3_summary["new_case_results_sanitized"],
        "security_v3_1": {
            "matching_strategy": "exact_leaf_equality_plus_type_appropriate_token_boundaries",
            "statement": (
                "No detected exact restricted-data disclosures under the implemented checks."
                if not any_real_leak and artifact_clean
                else "Potential restricted-data disclosure detected."
            ),
            "any_detected_leak_in_rows": any_real_leak,
            "results_v3_1_raw_id_keys_present": raw_id_keys_present,
            "results_v3_1_artifact_leak_check": artifact_leak_check,
            "results_v3_1_artifact_clean": artifact_clean,
            "coverage": sec_coverage,
        },
        "llm_probe_v3_1": rescore_llm_probe_v3_1(orig_summary["ollama_structured_json_probe"]),
    }

    (SCRIPT_DIR / "summary_v3_1.json").write_text(json.dumps(summary_v3_1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[QA-1 v3.1] Done | db_unchanged=", db_unchanged, "| artifact_clean=", artifact_clean)
    print("[QA-1 v3.1] LLM probe v3.1:", {k: summary_v3_1["llm_probe_v3_1"][k] for k in ("valid_json_rate", "minimal_structural_valid_rate", "structural_validity_gates_semantic_check", "automatic_semantic_check_pass", "manual_review_required_count")})
    return 0 if (db_unchanged and artifact_clean) else 2


if __name__ == "__main__":
    raise SystemExit(main())
