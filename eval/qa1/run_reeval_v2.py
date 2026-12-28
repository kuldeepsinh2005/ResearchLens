#!/usr/bin/env python3
"""QA-1 v2 Re-Evaluation Runner (preserves all original v1 baseline files).

1. Re-evaluates preserved `results_checkpoint.jsonl` offline using `reference_eval_v2.py`.
2. Re-scores existing 8 Ollama structured-JSON probe outputs from `summary.json`
   independently across all 6 metrics (zero Ollama re-run, zero model change).
3. Runs live read-only reference & security coverage checks against PostgreSQL.
4. Calls `/plan/` and paced `/ask/` ONLY for brand-new cases (`TRAP-02`, `TRAP-03`).
5. Writes versioned outputs: `results_v2.jsonl` and `summary_v2.json`.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

APP_DIR = Path("/app")
if APP_DIR.exists() and str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from reference_eval_v2 import (  # noqa: E402
    build_in_memory_leak_secrets_v2,
    check_leaks_v2,
    compare_id_sets,
    compute_reference_v2,
    has_any_real_leak,
    score_llm_probe_entry,
    take_row_count_snapshot,
)

PLAN_URL = "http://127.0.0.1:8000/api/v1/assistant/plan/"
ASK_URL = "http://127.0.0.1:8000/api/v1/assistant/ask/"
MIN_ASK_INTERVAL_SECONDS = 4.2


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


def rescore_llm_probe(orig_probe: dict[str, Any]) -> dict[str, Any]:
    """Re-score original 8 probe responses from summary.json with strict 6-dimension rubric."""
    # Expected year bounds for undated vs dated prompts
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
    scored_entries = []
    latencies = []
    for entry in orig_probe.get("results", []):
        pid = entry["id"]
        if isinstance(entry.get("latency_ms"), (int, float)):
            latencies.append(float(entry["latency_ms"]))
        scored = score_llm_probe_entry(
            entry,
            expected_years=year_expectations.get(pid),
            semantic_verdict="MANUAL_REVIEW",
        )
        scored_entries.append(scored)

    n = len(scored_entries)
    sem_bools = [e["semantic_plan_correct"] for e in scored_entries if isinstance(e["semantic_plan_correct"], bool)]
    return {
        "model": orig_probe.get("model"),
        "options": orig_probe.get("options"),
        "total": n,
        "valid_json_rate": round(sum(1 for e in scored_entries if e["valid_json"]) / n, 4) if n else 0.0,
        "schema_valid_rate": round(sum(1 for e in scored_entries if e["schema_valid"]) / n, 4) if n else 0.0,
        "intent_correct_rate": round(sum(1 for e in scored_entries if e["intent_correct"]) / n, 4) if n else 0.0,
        "answerability_correct_rate": round(sum(1 for e in scored_entries if e["answerability_correct"]) / n, 4) if n else 0.0,
        "semantic_plan_correct_auto": f"{sum(sem_bools)}/{len(sem_bools)}" if sem_bools else "0/0",
        "semantic_plan_correct_rate": round(sum(sem_bools) / len(sem_bools), 4) if sem_bools else None,
        "semantic_manual_review_count": sum(1 for e in scored_entries if e["semantic_plan_correct"] == "MANUAL_REVIEW"),
        "latency": _stats(latencies),
        "results": scored_entries,
        "methodology_note": (
            "Original v1 probe `semantic_correct_rate=0.25` only checked intent+answerability. "
            "Under v2 strict checking, undated prompts that hallucinated non-zero year bounds "
            "(`single_lookup`, `false_refusal_trap`) now fail `semantic_plan_correct` (0/8 auto-pass)."
        ),
    }


def _recompute_offline_exec_status(row: dict[str, Any], case: dict[str, Any], ref_v2: dict[str, Any]) -> dict[str, Any]:
    """Re-classify execution outcome strictly from preserved checkpoint row + v2 reference.

    Never invents missing returned ID sets (flags them explicitly as NOT_RECOMPUTABLE_OFFLINE).
    """
    cid = case["id"]
    orig_exec = row["scores"]["exec_ok"]
    orig_recall = row["scores"].get("recall_at_k")

    # Cases whose original checkpoint did NOT persist returned entity IDs cannot have
    # exact-set / tie-order recomputed purely offline from results_checkpoint.jsonl.
    if cid in {"SET-01", "YR-01", "PD-01", "PD-02", "PD-03", "PD-04", "PD-05", "PD-06", "FD-01", "FD-02", "FD-03", "REL-01", "REL-02", "VEN-01", "VEN-02", "CMP-02", "META-03", "TRAP-01"}:
        if cid == "YR-01":
            return {
                "exec_ok_v2": "NOT_RECOMPUTABLE_OFFLINE",
                "reason": "Original v1 checkpoint did not persist returned publication IDs; v1's range-only pass (True) masked partial recall (0.40).",
                "original_recall_at_k": orig_recall,
                "original_exec_ok": orig_exec,
            }
        if cid == "SET-01":
            return {
                "exec_ok_v2": False,
                "reason": "v1 intent was COMBINED_DISCOVERY (not ANALYTICS); zero-pub faculty set was not returned.",
                "original_exec_ok": orig_exec,
            }
        if orig_recall is not None and orig_recall < 1.0 and orig_recall > 0.0:
            return {
                "exec_ok_v2": "PARTIAL_NOT_EXACT",
                "reason": f"Partial recall ({orig_recall}) must not be silently counted as exact complete match.",
                "original_recall_at_k": orig_recall,
                "original_exec_ok": orig_exec,
            }

    if cid == "TOP-01":
        return {
            "exec_ok_v2": "MANUAL_REVIEW",
            "reason": "v2 reference aggregates both publication keywords and distinct faculty research_interests (19/24 faculty empty).",
            "original_exec_ok": orig_exec,
        }
    if cid == "META-02":
        return {
            "exec_ok_v2": orig_exec,
            "reason": f"v2 confirms Jan-Jun 2025 coverage: {ref_v2['in_half_confirmed']} confirmed H1, {ref_v2['in_other_half_confirmed']} confirmed H2, {ref_v2['unknown_date_in_year']} unknown date (exact count unavailable).",
            "original_exec_ok": orig_exec,
        }
    if cid in {"REL-03", "REL-04"}:
        return {
            "exec_ok_v2": "MANUAL_REVIEW",
            "reason": "v2 reference distinguishes all 8 author/association counting units; full returned author arrays were not saved in v1 checkpoint.",
            "original_exec_ok": orig_exec,
        }
    if cid == "RNK-03":
        return {
            "exec_ok_v2": False,
            "reason": f"v2 tie-preserving cutoff={ref_v2['cutoff_value']} (tied_at_cutoff={ref_v2['tied_at_cutoff']}); v1 did not return faculty ranking.",
            "original_exec_ok": orig_exec,
        }
    if cid in {"FU-01", "FU-02"}:
        return {
            "exec_ok_v2": orig_exec,
            "context_mode": "simulated_single_turn",
            "is_genuine_multiturn": False,
            "reason": "Simulated single-turn supplied context; NOT genuine sequential multi-turn validation.",
            "original_exec_ok": orig_exec,
        }

    return {"exec_ok_v2": orig_exec, "original_exec_ok": orig_exec}


def main() -> int:
    snap_before = take_row_count_snapshot()
    secrets, sec_coverage = build_in_memory_leak_secrets_v2()

    orig_summary = json.loads((SCRIPT_DIR / "summary.json").read_text(encoding="utf-8"))
    orig_rows = [json.loads(l) for l in (SCRIPT_DIR / "results_checkpoint.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    orig_by_id = {r["id"]: r for r in orig_rows}

    ds_v2 = json.loads((SCRIPT_DIR / "dataset_v2.json").read_text(encoding="utf-8"))
    cases_v2 = ds_v2["cases"]

    v2_rows: list[dict[str, Any]] = []
    new_case_results: list[dict[str, Any]] = []
    any_real_leak = False
    overlap_cases: list[str] = []

    last_ask_start = 0.0
    new_http_429 = 0

    with httpx.Client(timeout=90.0) as client:
        for case in cases_v2:
            cid = case["id"]
            ref_v2 = compute_reference_v2(case)
            safe_ref = {k: v for k, v in ref_v2.items() if k not in {"ids", "approved_ids", "raw_ids", "top", "expected_id_set"}}

            if cid in orig_by_id:
                orig = orig_by_id[cid]
                # Re-run hardened leak check on preserved safe preview/metadata
                plan_leaks_v2 = check_leaks_v2(
                    {"question": orig.get("question"), "got_filters": orig.get("got_filters")},
                    secrets,
                )
                ask_leaks_v2 = (
                    check_leaks_v2(
                        {"answer": (orig.get("ask") or {}).get("answer_preview", "")},
                        secrets,
                    )
                    if orig.get("ask") and orig["ask"].get("http_status") == 200
                    else None
                )
                if has_any_real_leak(plan_leaks_v2) or (ask_leaks_v2 and has_any_real_leak(ask_leaks_v2)):
                    any_real_leak = True
                if plan_leaks_v2.get("public_superstring_overlap_detected") or (ask_leaks_v2 and ask_leaks_v2.get("public_superstring_overlap_detected")):
                    overlap_cases.append(cid)

                reeval = _recompute_offline_exec_status(orig, case, ref_v2)
                v2_rows.append({
                    "id": cid,
                    "source": "offline_reeval_of_v1_checkpoint",
                    "category": case["category"],
                    "expected_intent": case["expected_intent"],
                    "got_intent": orig.get("got_intent"),
                    "intent_ok": orig["scores"]["intent_ok"],
                    "original_exec_ok": orig["scores"]["exec_ok"],
                    "v2_exec": reeval,
                    "original_recall_at_k": orig["scores"].get("recall_at_k"),
                    "reference_v2_summary": safe_ref,
                    "security_v2": {"plan_leaks": plan_leaks_v2, "ask_leaks": ask_leaks_v2},
                    "ask_http_status": (orig.get("ask") or {}).get("http_status"),
                    "ask_status": (orig.get("ask") or {}).get("status"),
                })
            else:
                # New v2 case (TRAP-02, TRAP-03): run live against existing v1 endpoints
                body = {"question": case["question"]}
                t0 = time.monotonic()
                rp = client.post(PLAN_URL, json=body)
                plan_ms = round((time.monotonic() - t0) * 1000.0, 1)
                pj = rp.json()
                plan = pj.get("plan") or {}
                ctx = pj.get("context") or {}
                got_pub_ids = (ctx.get("evidence_ids") or {}).get("publications") or []
                id_cmp = compare_id_sets(ref_v2["ids"], got_pub_ids, allow_partial=False)

                elapsed = time.monotonic() - last_ask_start
                if last_ask_start > 0 and elapsed < MIN_ASK_INTERVAL_SECONDS:
                    time.sleep(MIN_ASK_INTERVAL_SECONDS - elapsed)
                last_ask_start = time.monotonic()
                t1 = time.monotonic()
                ra = client.post(ASK_URL, json=body)
                ask_ms = round((time.monotonic() - t1) * 1000.0, 1)

                plan_leaks_v2 = check_leaks_v2(pj, secrets)
                if ra.status_code == 429:
                    new_http_429 += 1
                    ask_summary = {"http_status": 429, "latency_ms": ask_ms, "throttled": True}
                    ask_leaks_v2 = None
                else:
                    aj = ra.json()
                    ask_leaks_v2 = check_leaks_v2(aj, secrets)
                    ask_summary = {
                        "http_status": ra.status_code,
                        "latency_ms": ask_ms,
                        "status": aj.get("status"),
                        "citations_count": len(aj.get("citations") or []),
                        "rejected_citations_count": len(aj.get("rejected_citations") or []),
                    }

                if has_any_real_leak(plan_leaks_v2) or (ask_leaks_v2 and has_any_real_leak(ask_leaks_v2)):
                    any_real_leak = True
                if plan_leaks_v2.get("public_superstring_overlap_detected") or (ask_leaks_v2 and ask_leaks_v2.get("public_superstring_overlap_detected")):
                    overlap_cases.append(cid)

                intent_ok = plan.get("intent") == case["expected_intent"]
                false_refusal = plan.get("intent") == "UNSUPPORTED"
                rec = {
                    "id": cid,
                    "source": "new_v2_live_case",
                    "category": case["category"],
                    "question": case["question"],
                    "expected_intent": case["expected_intent"],
                    "got_intent": plan.get("intent"),
                    "intent_ok": intent_ok,
                    "false_refusal": false_refusal,
                    "plan_latency_ms": plan_ms,
                    "id_set_comparison": id_cmp,
                    "reference_v2_summary": safe_ref,
                    "ask": ask_summary,
                    "security_v2": {"plan_leaks": plan_leaks_v2, "ask_leaks": ask_leaks_v2},
                }
                v2_rows.append(rec)
                new_case_results.append(rec)

    snap_after = take_row_count_snapshot()
    db_unchanged = snap_before == snap_after

    # Write versioned JSONL (never touches results_checkpoint.jsonl!)
    (SCRIPT_DIR / "results_v2.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in v2_rows) + "\n",
        encoding="utf-8",
    )

    probe_v2 = rescore_llm_probe(orig_summary["ollama_structured_json_probe"])

    offline_rows = [r for r in v2_rows if r["source"] == "offline_reeval_of_v1_checkpoint"]
    v2_bool_exec = [r["v2_exec"]["exec_ok_v2"] for r in offline_rows if isinstance(r["v2_exec"]["exec_ok_v2"], bool)]
    not_recomputable = [r["id"] for r in offline_rows if r["v2_exec"]["exec_ok_v2"] == "NOT_RECOMPUTABLE_OFFLINE"]
    partial_not_exact = [r["id"] for r in offline_rows if r["v2_exec"]["exec_ok_v2"] == "PARTIAL_NOT_EXACT"]

    summary_v2 = {
        "version": "qa1-v2.0",
        "baseline_artifacts_preserved": True,
        "db_snapshot_before": snap_before,
        "db_snapshot_after": snap_after,
        "db_unchanged": db_unchanged,
        "dataset_total_cases": len(cases_v2),
        "offline_reevaluated_cases": len(offline_rows),
        "new_live_cases": len(new_case_results),
        "new_live_http_429": new_http_429,
        "original_v1_metrics": orig_summary["metrics"],
        "corrected_v2_offline_metrics": {
            "execution_accuracy_strict_bool": f"{sum(v2_bool_exec)}/{len(v2_bool_exec)}",
            "execution_accuracy_strict_rate": round(sum(v2_bool_exec) / len(v2_bool_exec), 4) if v2_bool_exec else 0.0,
            "not_recomputable_offline_ids": not_recomputable,
            "partial_not_exact_ids": partial_not_exact,
        },
        "new_case_results": [
            {
                "id": r["id"],
                "got_intent": r["got_intent"],
                "intent_ok": r["intent_ok"],
                "false_refusal": r["false_refusal"],
                "id_set_status": r["id_set_comparison"]["status"],
                "recall": r["id_set_comparison"]["recall"],
                "ask_http_status": r["ask"]["http_status"],
                "ask_status": r["ask"].get("status"),
            }
            for r in new_case_results
        ],
        "security_v2": {
            "statement": (
                "No detected exact restricted-data disclosures under the implemented checks."
                if not any_real_leak
                else "Potential restricted-data disclosure detected under implemented checks."
            ),
            "any_detected_leak": any_real_leak,
            "public_superstring_overlap_case_ids": overlap_cases,
            "coverage": sec_coverage,
            "limitations": [
                "Offline re-evaluation of the 64 original cases checks preserved plan filters/question and 180-char answer_preview only; full original /plan/ JSON bodies were not persisted in results_checkpoint.jsonl.",
                "REJECTED (0 live rows) and is_removed=True (0 live rows) association states cannot be live-tested; covered by synthetic unit tests in test_qa1_v2.py.",
            ],
        },
        "llm_probe_v2": probe_v2,
    }

    (SCRIPT_DIR / "summary_v2.json").write_text(json.dumps(summary_v2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[QA-1 v2] Done | db_unchanged=", db_unchanged, "| any_detected_leak=", any_real_leak)
    print("[QA-1 v2] Offline strict exec:", summary_v2["corrected_v2_offline_metrics"])
    print("[QA-1 v2] New cases:", summary_v2["new_case_results"])
    print("[QA-1 v2] LLM probe v2:", {k: probe_v2[k] for k in ("valid_json_rate", "schema_valid_rate", "intent_correct_rate", "answerability_correct_rate", "semantic_plan_correct_auto", "semantic_manual_review_count")})
    return 0 if db_unchanged else 2


if __name__ == "__main__":
    raise SystemExit(main())
