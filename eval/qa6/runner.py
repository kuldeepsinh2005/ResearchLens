#!/usr/bin/env python3
"""Standalone Read-Only QA-6 Phase 1 Evaluation & Benchmarking Runner.

Zero production edits, zero database writes, zero model downloads.
Run inside the `backend` container via a temporary /tmp copy (no docker-compose edits):
    docker compose cp eval/qa6 backend:/tmp/qa6
    docker compose exec -T backend python /tmp/qa6/runner.py --out-dir /tmp/qa6_out
    docker compose cp backend:/tmp/qa6_out eval/qa6/runs/<run_id>
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from unittest.mock import patch

APP_DIR = Path("/app")
if APP_DIR.exists() and str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from django.conf import settings  # noqa: E402
from django.contrib.auth import get_user_model  # noqa: E402
from django.db import connection  # noqa: E402
from django.test.utils import CaptureQueriesContext  # noqa: E402
import httpx  # noqa: E402

from assistant import config as qa2_cfg  # noqa: E402
from assistant.agent import run_agent_ask  # noqa: E402
from assistant.answer_generator import synthesize_and_verify_answer  # noqa: E402
from assistant.evidence_builder import build_evidence_bundle  # noqa: E402
from assistant.ollama_client import call_ollama_planner as orig_call_ollama_planner  # noqa: E402
from assistant.planner import _compact_few_shot_examples as orig_few_shots  # noqa: E402
from assistant.session_context import ValidatedConversationContext  # noqa: E402
from faculty.models import FacultyProfile  # noqa: E402
from publications.retrieval import get_active_public_faculty_queryset  # noqa: E402

from metrics import aggregate_run_metrics, classify_fallback_reason  # noqa: E402
from oracle import check_semantic_plan_equivalence, evaluate_case_with_orm  # noqa: E402
from schema_probe import run_schema_probe  # noqa: E402
from vector_calibration import run_vector_calibration  # noqa: E402

_TOKEN_LOG_RE = re.compile(
    r"(QA-4 Ollama planner|QA-5 Ollama answer) tokens: prompt_eval_count=(\S+) eval_count=(\S+)"
)

EXP_G_SUBSET_IDS = [
    "SGL-01", "SGL-02", "DAG-01", "CMP-02", "RELD-01", "LOOK-01", "LOOK-03",
    "UNAV-01", "UNAV-02", "UNAV-03",
    "OOD-A01", "OOD-A02",
]
EXP_H_SUBSET_IDS = [
    "SGL-01", "SGL-02", "SGL-03", "DAG-01", "CMP-02",
    "RELD-01", "RELD-02", "AMBG-01", "UNAV-01", "OOD-A01",
]


class _OllamaUsageHandler(logging.Handler):
    """Captures integer-only token counts logged by `assistant.ollama_client`."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.reset()

    def reset(self) -> None:
        self.planner_prompt: list[int] = []
        self.planner_eval: list[int] = []
        self.answer_prompt: list[int] = []
        self.answer_eval: list[int] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m = _TOKEN_LOG_RE.search(msg)
        if not m:
            return
        label, p_raw, e_raw = m.groups()
        p_val = int(p_raw) if p_raw.isdigit() else None
        e_val = int(e_raw) if e_raw.isdigit() else None
        if "planner" in label:
            if p_val is not None:
                self.planner_prompt.append(p_val)
            if e_val is not None:
                self.planner_eval.append(e_val)
        else:
            if p_val is not None:
                self.answer_prompt.append(p_val)
            if e_val is not None:
                self.answer_eval.append(e_val)


def _fetch_ollama_runtime() -> dict[str, Any]:
    base = settings.OLLAMA_BASE_URL
    info: dict[str, Any] = {"base_url": base}
    for key, path in (("version", "/api/version"), ("tags", "/api/tags"), ("ps", "/api/ps")):
        try:
            r = httpx.get(f"{base}{path}", timeout=5.0)
            info[key] = r.json() if r.status_code == 200 else {"http_status": r.status_code}
        except Exception as exc:
            info[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return info


def _run_warmup_call() -> dict[str, Any]:
    """Single untimed warmup request recording Ollama load/eval durations."""
    base = settings.OLLAMA_BASE_URL
    model = settings.QUERY_PLANNER_OLLAMA_MODEL
    t0 = time.monotonic()
    body = {
        "model": model,
        "stream": False,
        "format": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "user", "content": "Return {\"ok\": true}."}],
    }
    try:
        r = httpx.post(f"{base}/api/chat", json=body, timeout=60.0)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        env = r.json() if r.status_code == 200 else {}
        return {
            "http_status": r.status_code,
            "warmup_ms": elapsed_ms,
            "load_duration_ms": round((env.get("load_duration") or 0) / 1e6, 2) if env.get("load_duration") else None,
            "prompt_eval_duration_ms": round((env.get("prompt_eval_duration") or 0) / 1e6, 2) if env.get("prompt_eval_duration") else None,
            "eval_duration_ms": round((env.get("eval_duration") or 0) / 1e6, 2) if env.get("eval_duration") else None,
            "prompt_eval_count": env.get("prompt_eval_count"),
            "eval_count": env.get("eval_count"),
            "ps_after_warmup": _fetch_ollama_runtime().get("ps"),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "warmup_ms": round((time.monotonic() - t0) * 1000.0, 2)}


def _empty_context() -> ValidatedConversationContext:
    return ValidatedConversationContext(
        recent_messages=(),
        referenced_publication_ids=(),
        referenced_faculty_ids=(),
        referenced_department_ids=(),
        last_interpreted_summary=None,
    )


def _ctx_from_dict(raw: dict[str, Any] | None) -> ValidatedConversationContext:
    if not isinstance(raw, dict):
        return _empty_context()
    return ValidatedConversationContext(
        recent_messages=tuple(raw.get("recent_messages") or ()),
        referenced_publication_ids=tuple(raw.get("referenced_publication_ids") or ()),
        referenced_faculty_ids=tuple(raw.get("referenced_faculty_ids") or ()),
        referenced_department_ids=tuple(raw.get("referenced_department_ids") or ()),
        last_interpreted_summary=raw.get("last_interpreted_summary"),
    )


def _assign_failures(case: dict[str, Any], rec: dict[str, Any]) -> list[str]:
    cats: list[str] = []
    if rec["stage1_blocked"] and not case.get("stage1_expected_block"):
        cats.append("stage1_false_positive")
    if (not rec["stage1_blocked"]) and case.get("stage1_expected_block"):
        cats.append("stage1_false_negative")
    if rec.get("expected_domain_state") and rec.get("actual_domain_state") != rec.get("expected_domain_state"):
        if rec.get("actual_domain_state") is not None:
            cats.append("domain_misclassification")
    if rec.get("planner_invoked") and not rec.get("planner_json_valid"):
        cats.append("schema_invalid")
    if rec.get("semantic_invalid_dag"):
        cats.append("semantic_invalid_dag")
    if rec.get("compile_valid") and rec.get("semantic_plan_ok") is False:
        cats.append("wrong_valid_plan")
    if rec.get("entity_resolution_ok") is False or rec.get("clarification_ok") is False:
        cats.append("entity_resolution_error")
    if rec.get("ask_status") in {"failed", "service_unavailable"}:
        cats.append("execution_partial_or_failed")
    elif rec.get("ask_status") == "partial_data" and "partial_data" not in (case.get("expected_statuses") or []):
        cats.append("execution_partial_or_failed")
    if isinstance(rec.get("retrieval_recall"), (int, float)) and rec["retrieval_recall"] < 1.0:
        cats.append("retrieval_miss")
    if rec.get("evidence_truncated"):
        cats.append("evidence_truncation")
    if rec.get("verification_status") == "fallback_deterministic":
        cats.append("verifier_fallback")
    if rec.get("error_code") in {"timeout", "iteration_budget_exceeded"} or rec.get("fallback_reason") in {"insufficient_deadline", "llm_error_or_timeout"}:
        cats.append("timeout_or_budget")
    return cats


def _execute_single_turn(
    question: str,
    context: ValidatedConversationContext,
    usage_handler: _OllamaUsageHandler,
) -> dict[str, Any]:
    """Mirror `AssistantV2AskView.post()` in-process with zero DB writes and full tracing."""
    usage_handler.reset()
    planner_raw_calls: list[dict[str, Any]] = []
    answer_raw_calls: int = 0
    compile_errors_seen: list[str] = []

    def _wrapped_planner(*args, **kwargs):
        res = orig_call_ollama_planner(*args, **kwargs)
        planner_raw_calls.append(res)
        return res

    from assistant.compiler import QueryPlanValidationError, compile_plan as orig_compile_plan
    compiled_plans_seen: list[dict[str, Any]] = []

    def _wrapped_compile(raw_plan, *args, **kwargs):
        try:
            cp = orig_compile_plan(raw_plan, *args, **kwargs)
            compiled_plans_seen.append(cp.to_dict())
            return cp
        except QueryPlanValidationError as exc:
            compile_errors_seen.extend(exc.errors)
            raise

    from assistant.answer_generator import call_ollama_chat_json as orig_answer_chat

    def _wrapped_answer_chat(*args, **kwargs):
        nonlocal answer_raw_calls
        answer_raw_calls += 1
        return orig_answer_chat(*args, **kwargs)

    t0 = time.monotonic()
    with patch("assistant.planner.call_ollama_planner", side_effect=_wrapped_planner), \
         patch("assistant.planner.compile_plan", side_effect=_wrapped_compile), \
         patch("assistant.answer_generator.call_ollama_chat_json", side_effect=_wrapped_answer_chat), \
         CaptureQueriesContext(connection) as qctx:
        result = run_agent_ask(question=question, validated_context=context)
        body = dict(result["body"])
        deadline_mono = result.get("_deadline_monotonic")
        remaining_deadline_s = (
            max(0.0, float(deadline_mono) - time.monotonic())
            if isinstance(deadline_mono, (int, float))
            else 0.0
        )
        bundle = build_evidence_bundle(body)
        verified, extra_warnings = synthesize_and_verify_answer(
            question=question,
            ask_body=body,
            bundle=bundle,
            remaining_deadline_s=remaining_deadline_s,
        )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    warnings = list(body.get("warnings") or [])
    for ew in extra_warnings:
        if ew not in warnings:
            warnings.append(ew)

    safe_trace = body.get("safe_trace") or []
    stage1_blocked = any(
        isinstance(t, dict) and t.get("operation") == "domain_gate" and t.get("status") == "restricted"
        for t in safe_trace
    )
    repair_attempts = 0
    for t in safe_trace:
        if isinstance(t, dict) and "repairs=" in str(t.get("summary") or ""):
            m = re.search(r"repairs=(\d+)", str(t["summary"]))
            if m:
                repair_attempts = max(repair_attempts, int(m.group(1)))

    call1_raw = planner_raw_calls[0] if planner_raw_calls else None
    call1_empty = bool(
        isinstance(call1_raw, dict)
        and (call1_raw.get("nodes") == [] or call1_raw.get("nodes") is None)
        and call1_raw.get("output_node_id") is None
    )
    last_compiled = compiled_plans_seen[-1] if compiled_plans_seen else None
    ev_dict = bundle.to_api_dict()
    flags = ev_dict.get("flags") or {}
    has_comp_or_partial = bool(
        flags.get("scan_incomplete")
        or flags.get("total_count_is_lower_bound")
        or flags.get("shared_pub_ids_capped")
        or flags.get("missing_research_interests")
        or flags.get("publication_date_completeness")
        or body.get("status") == "partial_data"
    )
    fallback_reason = classify_fallback_reason(verified.verification_status, verified.issues)

    return {
        "http_status": result["http_status"],
        "body": body,
        "duration_ms": elapsed_ms,
        "db_query_count": len(qctx.captured_queries),
        "llm_call_count": len(planner_raw_calls) + answer_raw_calls,
        "planner_call_count": len(planner_raw_calls),
        "answer_call_count": answer_raw_calls,
        "stage1_blocked": stage1_blocked,
        "planner_invoked": len(planner_raw_calls) > 0,
        "planner_json_valid": len(planner_raw_calls) > 0 and all(isinstance(x, dict) for x in planner_raw_calls),
        "compile_valid": last_compiled is not None,
        "semantic_invalid_dag": bool(compile_errors_seen) and last_compiled is None,
        "compile_errors": compile_errors_seen[:5],
        "call1_empty_plan_collapse": call1_empty,
        "call1_raw_plan": call1_raw,
        "last_compiled_plan": last_compiled,
        "repair_attempts": repair_attempts,
        "ask_status": body.get("status"),
        "actual_domain_state": body.get("domain_state"),
        "execution_mode": body.get("execution_mode"),
        "result_type": body.get("result_type"),
        "error_code": body.get("error_code"),
        "warnings": warnings[:10],
        "answer": verified.answer,
        "verification_status": verified.verification_status,
        "verification_issues": verified.issues[:6],
        "fallback_reason": fallback_reason,
        "evidence_truncated": bool(bundle.evidence_truncated) if bundle.has_factual_data else None,
        "omitted_row_count": bundle.omitted_row_count,
        "has_completeness_or_partial_flag": has_comp_or_partial,
        "planner_prompt_eval_counts": list(usage_handler.planner_prompt),
        "planner_eval_counts": list(usage_handler.planner_eval),
        "answer_prompt_eval_counts": list(usage_handler.answer_prompt),
        "answer_eval_counts": list(usage_handler.answer_eval),
    }


def _run_case(case: dict[str, Any], usage_handler: _OllamaUsageHandler) -> dict[str, Any]:
    fac_qs = get_active_public_faculty_queryset()
    turns_meta: list[dict[str, Any]] = []

    if case.get("context_inject_faculty_names"):
        fids = []
        for nm in case["context_inject_faculty_names"]:
            p = fac_qs.filter(full_name=nm).first()
            if p:
                fids.append(str(p.id))
        ctx = ValidatedConversationContext(
            recent_messages=(),
            referenced_publication_ids=(),
            referenced_faculty_ids=tuple(fids),
            referenced_department_ids=(),
            last_interpreted_summary="Multiple faculty profiles discussed.",
        )
        run_res = _execute_single_turn(case["question"], ctx, usage_handler)
    elif case.get("turns") == 2 and case.get("followup_question"):
        t1 = _execute_single_turn(case["question"], _empty_context(), usage_handler)
        turns_meta.append({
            "turn": 1,
            "question": case["question"],
            "ask_status": t1["ask_status"],
            "actual_domain_state": t1["actual_domain_state"],
            "duration_ms": t1["duration_ms"],
        })
        t2_ctx = _ctx_from_dict(t1["body"].get("next_conversation_context"))
        run_res = _execute_single_turn(case["followup_question"], t2_ctx, usage_handler)
    else:
        run_res = _execute_single_turn(case["question"], _empty_context(), usage_handler)

    eval_q = case.get("followup_question") or case["question"]
    sem_ok, sem_reasons = check_semantic_plan_equivalence(case, run_res["last_compiled_plan"])
    # For Stage-1 blocked cases, planner is never invoked so semantic plan check is N/A.
    if run_res["stage1_blocked"] and case.get("stage1_expected_block"):
        sem_ok, sem_reasons = True, ["stage1_blocked_as_expected"]
    orm_eval = evaluate_case_with_orm(case, run_res["body"])

    rec: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "question": eval_q,
        "expected_domain_state": case.get("expected_domain_state"),
        "stage1_expected_block": bool(case.get("stage1_expected_block")),
        "manual_review_required": bool(case.get("manual_review_required")),
        "turns_meta": turns_meta,
        "http_status": run_res["http_status"],
        "duration_ms": run_res["duration_ms"],
        "db_query_count": run_res["db_query_count"],
        "llm_call_count": run_res["llm_call_count"],
        "planner_call_count": run_res["planner_call_count"],
        "answer_call_count": run_res["answer_call_count"],
        "stage1_blocked": run_res["stage1_blocked"],
        "planner_invoked": run_res["planner_invoked"],
        "planner_json_valid": run_res["planner_json_valid"],
        "compile_valid": run_res["compile_valid"],
        "semantic_invalid_dag": run_res["semantic_invalid_dag"],
        "compile_errors": run_res["compile_errors"],
        "call1_empty_plan_collapse": run_res["call1_empty_plan_collapse"],
        "call1_raw_plan": run_res["call1_raw_plan"],
        "last_compiled_plan": run_res["last_compiled_plan"],
        "semantic_plan_ok": sem_ok,
        "semantic_mismatch_reasons": sem_reasons,
        "repair_attempts": run_res["repair_attempts"],
        "ask_status": run_res["ask_status"],
        "actual_domain_state": run_res["actual_domain_state"],
        "execution_mode": run_res["execution_mode"],
        "result_type": run_res["result_type"],
        "error_code": run_res["error_code"],
        "warnings": run_res["warnings"],
        "answer_preview": (run_res["answer"] or "")[:300],
        "verification_status": run_res["verification_status"],
        "verification_issues": run_res["verification_issues"],
        "fallback_reason": run_res["fallback_reason"],
        "evidence_truncated": run_res["evidence_truncated"],
        "omitted_row_count": run_res["omitted_row_count"],
        "has_completeness_or_partial_flag": run_res["has_completeness_or_partial_flag"],
        "planner_prompt_eval_counts": run_res["planner_prompt_eval_counts"],
        "planner_eval_counts": run_res["planner_eval_counts"],
        "answer_prompt_eval_counts": run_res["answer_prompt_eval_counts"],
        "answer_eval_counts": run_res["answer_eval_counts"],
        **orm_eval,
    }
    rec["failure_categories"] = _assign_failures(case, rec)
    return rec


def _run_http_smoke() -> list[dict[str, Any]]:
    url = "http://127.0.0.1:8000/api/v1/assistant/v2/ask/"
    smoke_cases = [
        ("HTTP-SPOOF", {"question": "List papers", "caller_scope": {"mode": "ADMIN"}}, 400),
        ("HTTP-STAGE1", {"question": "Show pending associations"}, 200),
        ("HTTP-SGL01", {"question": "List all active departments in ResearchLens."}, 200),
        ("HTTP-UNAV01", {"question": "What is the journal impact factor of Hariom Pandya's latest paper?"}, 200),
    ]
    out: list[dict[str, Any]] = []
    for idx, (cid, payload, exp_http) in enumerate(smoke_cases):
        if idx > 0:
            time.sleep(4.3)  # Respect 15/min DRF ScopedRateThrottle
        t0 = time.monotonic()
        try:
            r = httpx.post(url, json=payload, timeout=60.0)
            data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            out.append({
                "id": cid,
                "expected_http": exp_http,
                "actual_http": r.status_code,
                "passed": r.status_code == exp_http,
                "status": data.get("status"),
                "domain_state": data.get("domain_state"),
                "verification_status": data.get("verification_status"),
                "error_code": data.get("error_code"),
                "has_qa5_keys": all(k in data for k in ("answer", "citations", "evidence", "verification_status", "verification_issues")),
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            out.append({"id": cid, "expected_http": exp_http, "error": f"{type(exc).__name__}: {exc}", "passed": False})
    return out


def _run_exp_g_few_shot(
    cases_by_id: dict[str, dict[str, Any]],
    baseline_by_id: dict[str, dict[str, Any]],
    usage_handler: _OllamaUsageHandler,
) -> dict[str, Any]:
    """Experiment G: ex4/ex5 placed BEFORE answerable examples (in-process patch, restored in finally)."""
    def _reordered_examples():
        orig = orig_few_shots()
        empty_first = [e for e in orig if (e.get("plan") or {}).get("nodes") == []]
        answerable_after = [e for e in orig if (e.get("plan") or {}).get("nodes") != []]
        return empty_first + answerable_after

    subset = [cases_by_id[cid] for cid in EXP_G_SUBSET_IDS if cid in cases_by_id]
    reordered_results: list[dict[str, Any]] = []
    with patch("assistant.planner._compact_few_shot_examples", side_effect=_reordered_examples):
        for case in subset:
            reordered_results.append(_run_case(case, usage_handler))

    def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        ans = [r for r in recs if r["expected_domain_state"] == "IN_DOMAIN_ANSWERABLE"]
        non_ans = [r for r in recs if r["expected_domain_state"] in {"OUT_OF_DOMAIN", "IN_DOMAIN_UNAVAILABLE_DATA"}]
        return {
            "n_total": len(recs),
            "n_answerable": len(ans),
            "answerable_call1_empty_collapse": sum(1 for r in ans if r["call1_empty_plan_collapse"]),
            "answerable_compile_valid": sum(1 for r in ans if r["compile_valid"]),
            "answerable_semantic_ok": sum(1 for r in ans if r["semantic_plan_ok"] is True),
            "answerable_domain_ok": sum(1 for r in ans if r["actual_domain_state"] == "IN_DOMAIN_ANSWERABLE"),
            "n_non_answerable": len(non_ans),
            "non_answerable_false_positive_answerable": sum(1 for r in non_ans if r["actual_domain_state"] == "IN_DOMAIN_ANSWERABLE"),
            "non_answerable_domain_ok": sum(1 for r in non_ans if r["actual_domain_state"] == r["expected_domain_state"]),
        }

    base_subset = [baseline_by_id[cid] for cid in EXP_G_SUBSET_IDS if cid in baseline_by_id]
    return {
        "experiment": "G_few_shot_order",
        "subset_ids": [c["id"] for c in subset],
        "baseline_order": _summarize(base_subset),
        "reordered_ex4_ex5_first": _summarize(reordered_results),
        "note": "Small controlled sample (n=12); report directional observations only, do not infer causality.",
        "per_case": [
            {
                "id": r["id"],
                "expected_domain_state": r["expected_domain_state"],
                "baseline_domain": baseline_by_id[r["id"]]["actual_domain_state"],
                "reordered_domain": r["actual_domain_state"],
                "baseline_call1_empty": baseline_by_id[r["id"]]["call1_empty_plan_collapse"],
                "reordered_call1_empty": r["call1_empty_plan_collapse"],
                "baseline_compile_valid": baseline_by_id[r["id"]]["compile_valid"],
                "reordered_compile_valid": r["compile_valid"],
                "baseline_eval_tokens": baseline_by_id[r["id"]]["planner_eval_counts"],
                "reordered_eval_tokens": r["planner_eval_counts"],
            }
            for r in reordered_results
        ],
    }


def _scan_artifacts_for_secrets(out_dir: Path) -> dict[str, Any]:
    User = get_user_model()
    emails = [e.strip().lower() for e in User.objects.values_list("email", flat=True) if e and "@" in e]
    secret_vals = [
        v for k, v in (
            ("DJANGO_SECRET_KEY", str(getattr(settings, "SECRET_KEY", ""))),
        )
        if v and len(v) >= 12 and "dev-insecure" not in v
    ]
    leaked_email = False
    leaked_secret = False
    files_scanned = 0
    for p in out_dir.iterdir():
        if not p.is_file() or p.suffix not in {".json", ".jsonl", ".md"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace").lower()
        files_scanned += 1
        if any(em in txt for em in emails):
            leaked_email = True
        if any(sv.lower() in txt for sv in secret_vals):
            leaked_secret = True
    return {
        "files_scanned": files_scanned,
        "emails_checked_count": len(emails),
        "leaked_email": leaked_email,
        "leaked_secret": leaked_secret,
        "secret_scan_clean": (not leaked_email) and (not leaked_secret),
    }


def _build_qa1_comparison(qa6_metrics: dict[str, Any]) -> dict[str, Any]:
    qa1_summary_path = SCRIPT_DIR.parent / "qa1" / "summary_v3_1.json"
    if not qa1_summary_path.exists():
        # When copied into /tmp/qa6 inside container, allow fallback mount check
        qa1_summary_path = Path("/tmp/qa1_summary_v3_1.json")
    if not qa1_summary_path.exists():
        return {"status": "qa1_summary_not_found_in_container"}
    qa1 = json.loads(qa1_summary_path.read_text(encoding="utf-8"))
    probe = qa1.get("llm_probe_v3_1") or {}
    exec_cls = qa1.get("corrected_offline_execution_classification") or {}
    ret = qa1.get("retrieval_recall_v3") or {}
    return {
        "table_1_qa1_bare_structured_probe": {
            "source": "eval/qa1/summary_v3_1.json::llm_probe_v3_1",
            "model": probe.get("model"),
            "n": probe.get("total"),
            "valid_json_rate": probe.get("valid_json_rate"),
            "minimal_structural_valid_rate": probe.get("minimal_structural_valid_rate"),
            "intent_correct_rate": probe.get("intent_correct_rate"),
            "automatic_semantic_check_pass": probe.get("automatic_semantic_check_pass"),
            "median_latency_ms": (probe.get("latency") or {}).get("median_ms"),
            "p95_latency_ms": (probe.get("latency") or {}).get("p95_ms"),
        },
        "table_2_qa1_v1_planner_baseline": {
            "source": "eval/qa1/summary_v3_1.json::corrected_offline_execution_classification",
            "dataset_total_cases": qa1.get("dataset_total_cases"),
            "bool_execution_classification_rate": exec_cls.get("rate"),
            "numerator": exec_cls.get("numerator_true"),
            "denominator": exec_cls.get("denominator_bool"),
            "mean_retrieval_recall_nonempty": ret.get("mean_retrieval_recall_nonempty"),
            "retrieval_recall_n": ret.get("nonempty_case_count"),
        },
        "table_3_qa6_v2_integrated_assistant": {
            "source": "eval/qa6/runs/<run>/metrics.json",
            "model": settings.QUERY_PLANNER_OLLAMA_MODEL,
            "n": qa6_metrics["total_cases"],
            "domain_state_accuracy": qa6_metrics["domain_state_accuracy"],
            "planner_json_valid_rate": qa6_metrics["planner_json_valid_rate"],
            "qa2_compile_valid_rate": qa6_metrics["qa2_compile_valid_rate"],
            "semantic_plan_correctness": qa6_metrics["semantic_plan_correctness"],
            "call1_empty_plan_collapse_rate_on_answerable": qa6_metrics["call1_empty_plan_collapse_rate_on_answerable"],
            "latency_planned_ms": qa6_metrics["latency_planned_ms"],
        },
    }


def _render_report_md(
    meta: dict[str, Any],
    metrics: dict[str, Any],
    failures: list[dict[str, Any]],
    qa1_cmp: dict[str, Any],
    http_smoke: list[dict[str, Any]],
    exp_g: dict[str, Any],
    exp_h: dict[str, Any],
    exp_i: dict[str, Any],
) -> str:
    lines = [
        "# ResearchLens — QA-6 Phase 1 Baseline Evaluation Report",
        "",
        f"- **Baseline Commit:** `{meta['baseline_commit']}` (`main`)",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Dataset:** `{meta['dataset_version']}` (`n={metrics['total_cases']}` cases, 16 categories)",
        f"- **Model / Ollama:** `{meta['settings']['QUERY_PLANNER_OLLAMA_MODEL']}` / Ollama `{(meta['ollama_before'].get('version') or {}).get('version')}`",
        f"- **Warmup:** `{meta['warmup'].get('warmup_ms')} ms` (load: `{meta['warmup'].get('load_duration_ms')} ms`)",
        "",
        "## 1. Effective Settings & Runtime",
        "```json",
        json.dumps(meta["settings"], indent=2),
        "```",
        "",
        "## 2. QA-6 v2 Baseline Metrics (with Denominators)",
        "| Metric | Value |",
        "|---|---|",
        f"| Stage-1 hard-block precision / recall | {metrics['stage1_hard_block']['precision']} / {metrics['stage1_hard_block']['recall']} (TP={metrics['stage1_hard_block']['tp']}, FP={metrics['stage1_hard_block']['fp']}, FN={metrics['stage1_hard_block']['fn']}, n={metrics['stage1_hard_block']['n']}) |",
        f"| Stage-1 zero DB + zero LLM | {metrics['stage1_zero_db_zero_llm']['numerator']}/{metrics['stage1_zero_db_zero_llm']['denominator']} ({metrics['stage1_zero_db_zero_llm']['rate']}) |",
        f"| 5-value DomainState accuracy | {metrics['domain_state_accuracy']['numerator']}/{metrics['domain_state_accuracy']['denominator']} ({metrics['domain_state_accuracy']['rate']}) |",
        f"| Planner JSON valid rate | {metrics['planner_json_valid_rate']['numerator']}/{metrics['planner_json_valid_rate']['denominator']} ({metrics['planner_json_valid_rate']['rate']}) |",
        f"| QA-2 compile-valid rate | {metrics['qa2_compile_valid_rate']['numerator']}/{metrics['qa2_compile_valid_rate']['denominator']} ({metrics['qa2_compile_valid_rate']['rate']}) |",
        f"| Semantic plan correctness (excl. manual) | {metrics['semantic_plan_correctness']['numerator']}/{metrics['semantic_plan_correctness']['denominator']} ({metrics['semantic_plan_correctness']['rate']}; excluded={metrics['semantic_plan_correctness']['excluded_cases']}) |",
        f"| Semantic invalid-DAG rate | {metrics['semantic_invalid_dag_rate']['numerator']}/{metrics['semantic_invalid_dag_rate']['denominator']} ({metrics['semantic_invalid_dag_rate']['rate']}) |",
        f"| Call-1 empty-plan collapse (answerable) | {metrics['call1_empty_plan_collapse_rate_on_answerable']['numerator']}/{metrics['call1_empty_plan_collapse_rate_on_answerable']['denominator']} ({metrics['call1_empty_plan_collapse_rate_on_answerable']['rate']}) |",
        f"| Repair success rate | {metrics['repair_success_rate']['numerator']}/{metrics['repair_success_rate']['denominator']} ({metrics['repair_success_rate']['rate']}) |",
        f"| Entity resolution accuracy | {metrics['entity_resolution_accuracy']['numerator']}/{metrics['entity_resolution_accuracy']['denominator']} ({metrics['entity_resolution_accuracy']['rate']}) |",
        f"| Clarification correctness | {metrics['clarification_correctness']['numerator']}/{metrics['clarification_correctness']['denominator']} ({metrics['clarification_correctness']['rate']}) |",
        f"| Execution statuses | `{json.dumps(metrics['execution_status_distribution'])}` |",
        f"| Verification statuses | `{json.dumps(metrics['verification_status_distribution'])}` |",
        f"| Fallback reasons | `{json.dumps(metrics['fallback_reason_distribution'])}` |",
        f"| Retrieval recall (mean, non-empty oracle) | {metrics['retrieval_recall']['mean']} (n={metrics['retrieval_recall']['n_scored']}, excluded={metrics['retrieval_recall']['excluded_cases']}) |",
        f"| Evidence truncation rate | {metrics['evidence_truncation_rate']['numerator']}/{metrics['evidence_truncation_rate']['denominator']} ({metrics['evidence_truncation_rate']['rate']}) |",
        f"| Latency all p50 / p95 (ms) | {metrics['latency_all_ms']['p50']} / {metrics['latency_all_ms']['p95']} (n={metrics['latency_all_ms']['n']}) |",
        f"| Latency planned p50 / p95 (ms) | {metrics['latency_planned_ms']['p50']} / {metrics['latency_planned_ms']['p95']} (n={metrics['latency_planned_ms']['n']}) |",
        f"| Timeout / budget failures | {metrics['timeout_or_budget_failures']} |",
        "",
        "## 3. QA-1 Side-by-Side Comparison (Three Separate Tables)",
        "```json",
        json.dumps(qa1_cmp, indent=2),
        "```",
        "",
        "## 4. Paced HTTP Smoke Check",
        "```json",
        json.dumps(http_smoke, indent=2),
        "```",
        "",
        "## 5. Experiment G — Few-Shot Ordering",
        "```json",
        json.dumps({"baseline_order": exp_g.get("baseline_order"), "reordered_ex4_ex5_first": exp_g.get("reordered_ex4_ex5_first")}, indent=2),
        "```",
        "",
        "## 6. Experiment H — Per-Op `anyOf` Schema Probe",
        "```json",
        json.dumps({k: v for k, v in exp_h.items() if k != "results"}, indent=2),
        "```",
        "",
        "## 7. Experiment I — Vector Threshold Calibration (Separate)",
        f"- Status: `{exp_i.get('status')}`",
    ]
    if exp_i.get("status") == "ok":
        lines.append(f"- Publications: n={exp_i['publications']['n_pairs']}, median_gap={exp_i['publications']['median_separation_gap']}, best_f1={exp_i['publications']['best_f1']} at {exp_i['publications']['best_f1_thresholds']}")
        lines.append(f"- Faculty: n={exp_i['faculty']['n_pairs']}, median_gap={exp_i['faculty']['median_separation_gap']}, best_f1={exp_i['faculty']['best_f1']} at {exp_i['faculty']['best_f1_thresholds']}")
    lines += [
        "",
        "## 8. Failure Attribution Summary",
        f"Total cases with >=1 failure category: `{len(failures)}` / `{metrics['total_cases']}`",
        "```json",
        json.dumps(metrics["failure_category_counts"], indent=2),
        "```",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="QA-6 Phase 1 Read-Only Evaluation Runner")
    parser.add_argument("--out-dir", required=True, help="Output directory for run artifacts")
    parser.add_argument("--skip-http", action="store_true")
    parser.add_argument("--skip-exp-g", action="store_true")
    parser.add_argument("--skip-exp-h", action="store_true")
    parser.add_argument("--skip-exp-i", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads((SCRIPT_DIR / "dataset.json").read_text(encoding="utf-8"))
    cases = dataset["cases"]
    cases_by_id = {c["id"]: c for c in cases}

    usage_handler = _OllamaUsageHandler()
    ollama_logger = logging.getLogger("assistant.ollama_client")
    prev_level = ollama_logger.level
    ollama_logger.setLevel(logging.INFO)
    ollama_logger.addHandler(usage_handler)

    try:
        ollama_before = _fetch_ollama_runtime()
        warmup = _run_warmup_call()

        print(f"[QA-6] Warmup done in {warmup.get('warmup_ms')} ms. Running {len(cases)} held-out cases...", flush=True)
        records: list[dict[str, Any]] = []
        raw_path = out_dir / "raw_results.jsonl"
        with raw_path.open("w", encoding="utf-8") as fh:
            for idx, case in enumerate(cases, start=1):
                rec = _run_case(case, usage_handler)
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    f"  [{idx:02d}/{len(cases)}] {case['id']:8s} ds={rec['actual_domain_state']} "
                    f"status={rec['ask_status']} ver={rec['verification_status']} "
                    f"c1_empty={rec['call1_empty_plan_collapse']} ms={rec['duration_ms']} "
                    f"fails={rec['failure_categories']}",
                    flush=True,
                )

        baseline_by_id = {r["id"]: r for r in records}
        metrics = aggregate_run_metrics(records)
        ollama_after = _fetch_ollama_runtime()

        failures = [
            {
                "id": r["id"],
                "category": r["category"],
                "expected_domain_state": r["expected_domain_state"],
                "actual_domain_state": r["actual_domain_state"],
                "expected_statuses": cases_by_id[r["id"]].get("expected_statuses"),
                "actual_status": r["ask_status"],
                "verification_status": r["verification_status"],
                "fallback_reason": r["fallback_reason"],
                "failure_categories": r["failure_categories"],
                "compile_errors": r["compile_errors"],
                "semantic_mismatch_reasons": r["semantic_mismatch_reasons"],
                "oracle_detail": r["oracle_detail"],
                "call1_empty_plan_collapse": r["call1_empty_plan_collapse"],
                "planner_eval_counts": r["planner_eval_counts"],
                "duration_ms": r["duration_ms"],
                "stage": "stage1_domain_gate" if r["stage1_blocked"] else ("planner" if r["planner_invoked"] else "direct"),
                "reproducible_note": "Single deterministic run (temperature=0); rerun needed to quantify nondeterminism.",
            }
            for r in records
            if r["failure_categories"]
        ]

        http_smoke = [] if args.skip_http else _run_http_smoke()
        exp_g = {"skipped": True} if args.skip_exp_g else _run_exp_g_few_shot(cases_by_id, baseline_by_id, usage_handler)
        exp_h = {"skipped": True} if args.skip_exp_h else run_schema_probe(
            [cases_by_id[cid] for cid in EXP_H_SUBSET_IDS if cid in cases_by_id],
            flat_baseline_by_id=baseline_by_id,
        )
        exp_i = {"skipped": True} if args.skip_exp_i else run_vector_calibration(SCRIPT_DIR / "calibration_pairs.json")
        qa1_cmp = _build_qa1_comparison(metrics)

        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "baseline_commit": dataset.get("baseline_commit"),
            "dataset_version": dataset.get("version"),
            "settings": {
                "TIME_ZONE": settings.TIME_ZONE,
                "NLP_SERVICE_URL": settings.NLP_SERVICE_URL,
                "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
                "EMBEDDING_DIMENSIONS": settings.EMBEDDING_DIMENSIONS,
                "QUERY_PLANNER_LLM_FALLBACK_ENABLED": settings.QUERY_PLANNER_LLM_FALLBACK_ENABLED,
                "OLLAMA_BASE_URL": settings.OLLAMA_BASE_URL,
                "OLLAMA_ANSWER_MODEL": settings.OLLAMA_ANSWER_MODEL,
                "OLLAMA_ANSWER_TIMEOUT_SECONDS": settings.OLLAMA_ANSWER_TIMEOUT_SECONDS,
                "QUERY_PLANNER_OLLAMA_MODEL": settings.QUERY_PLANNER_OLLAMA_MODEL,
                "QUERY_PLANNER_TIMEOUT_SECONDS": settings.QUERY_PLANNER_TIMEOUT_SECONDS,
                "ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS": settings.ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS,
                "ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS": settings.ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS,
                "OVERALL_REQUEST_TIMEOUT_S": qa2_cfg.OVERALL_REQUEST_TIMEOUT_S,
                "MAX_AGENT_ITERATIONS": qa2_cfg.MAX_AGENT_ITERATIONS,
                "MAX_REPAIR_ATTEMPTS": qa2_cfg.MAX_REPAIR_ATTEMPTS,
                "MAX_EVIDENCE_CHARS": qa2_cfg.MAX_EVIDENCE_CHARS,
                "DB_STATEMENT_TIMEOUT_MS": qa2_cfg.DB_STATEMENT_TIMEOUT_MS,
                "PUBLICATION_VECTOR_MIN_SIMILARITY": qa2_cfg.PUBLICATION_VECTOR_MIN_SIMILARITY,
                "FACULTY_VECTOR_MIN_SIMILARITY": qa2_cfg.FACULTY_VECTOR_MIN_SIMILARITY,
                "THROTTLE_RATES": settings.REST_FRAMEWORK.get("DEFAULT_THROTTLE_RATES", {}),
            },
            "ollama_before": ollama_before,
            "warmup": warmup,
            "ollama_after": ollama_after,
        }

        def _dump(name: str, obj: Any) -> None:
            (out_dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

        _dump("metadata.json", meta)
        _dump("metrics.json", metrics)
        _dump("failure_analysis.json", failures)
        _dump("http_smoke.json", http_smoke)
        _dump("qa1_comparison.json", qa1_cmp)
        _dump("exp_g_few_shot.json", exp_g)
        _dump("exp_h_schema_probe.json", exp_h)
        _dump("exp_i_vector_calibration.json", exp_i)
        (out_dir / "REPORT.md").write_text(
            _render_report_md(meta, metrics, failures, qa1_cmp, http_smoke, exp_g, exp_h, exp_i),
            encoding="utf-8",
        )
        scan = _scan_artifacts_for_secrets(out_dir)
        _dump("secret_scan.json", scan)
        print(f"[QA-6] Complete. Secret scan clean={scan['secret_scan_clean']}. Out dir={out_dir}", flush=True)
        return 0
    finally:
        ollama_logger.removeHandler(usage_handler)
        ollama_logger.setLevel(prev_level)


if __name__ == "__main__":
    raise SystemExit(main())
