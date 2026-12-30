#!/usr/bin/env python3
"""Standalone Read-Only QA-6 Evaluation & Benchmarking Runner (Stage 1 Corrected).

Zero production edits, zero database writes, zero model downloads.
Leaves historical `dataset.json`, `calibration_pairs.json`, and `runs/20261229T1744Z_17c9078/` untouched.

Run inside the `backend` container via a temporary /tmp copy (no docker-compose edits):
    docker compose cp eval/qa6 backend:/tmp/qa6
    docker compose cp eval/qa1/summary_v3_1.json backend:/tmp/qa1_summary_v3_1.json
    docker compose exec -T backend python /tmp/qa6/runner.py --out-dir /tmp/qa6_out --skip-exp-g --skip-exp-i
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
from assistant.ollama_client import (  # noqa: E402
    OllamaPlannerError,
    _parse_and_log_ollama_response as orig_parse_ollama_response,
    call_ollama_planner as orig_call_ollama_planner,
)
from assistant.planner import _compact_few_shot_examples as orig_few_shots  # noqa: E402
from assistant.planner import validate_plan_uuids as orig_validate_plan_uuids  # noqa: E402
from assistant.session_context import ValidatedConversationContext  # noqa: E402
from publications.retrieval import get_active_public_faculty_queryset  # noqa: E402

from metrics import (  # noqa: E402
    aggregate_run_metrics,
    classify_fallback_reason,
    classify_validation_errors,
    determine_primary_failure,
    is_exact_empty_plan_collapse,
)
from oracle import check_semantic_plan_equivalence, evaluate_case_with_orm  # noqa: E402
from schema_probe import run_schema_probe  # noqa: E402
from vector_calibration import run_vector_calibration  # noqa: E402

_TOKEN_LOG_RE = re.compile(
    r"(QA-4 Ollama planner|QA-5 Ollama answer) tokens: prompt_eval_count=(\S+) eval_count=(\S+)"
)
_SECRET_ENV_KEY_RE = re.compile(r"SECRET|PASSWORD|TOKEN|API_KEY|DATABASE_URL|CREDENTIAL", re.IGNORECASE)
_CREDENTIALED_DB_URL_RE = re.compile(r"\b(?:postgres(?:ql)?|mysql|redis|mongodb)://[^\s:/]+:[^\s@]+@", re.IGNORECASE)
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE)
_API_KEY_PREFIX_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|AIza[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]{16,})")

EXP_G_SUBSET_IDS = [
    "SGL-01", "SGL-02", "DAG-01", "CMP-02", "RELD-01", "LOOK-01", "LOOK-03",
    "UNAV-01", "UNAV-02", "UNAV-03",
    "OOD-A01", "OOD-A02",
]
EXP_H_SUBSET_IDS = [
    "SGL-01", "SGL-02", "SGL-03", "DAG-01", "CMP-02",
    "RELD-01", "RELD-02", "AMBG-01", "UNAV-01", "OOD-A01",
]
_MAX_SAVED_PLAN_CHARS = 2400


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


def _sanitize_bounded_plan(raw_plan: Any) -> dict[str, Any] | str | None:
    if raw_plan is None:
        return None
    if isinstance(raw_plan, dict):
        encoded = json.dumps(raw_plan, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) <= _MAX_SAVED_PLAN_CHARS:
            return raw_plan
        return encoded[:_MAX_SAVED_PLAN_CHARS] + "...[truncated]"
    return str(raw_plan)[:400]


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


def _unload_other_models(active_model: str, ollama_before: dict[str, Any]) -> dict[str, Any]:
    """Send `keep_alive: 0` to unload any other model from VRAM before starting a run."""
    base = settings.OLLAMA_BASE_URL.rstrip("/")
    loaded = ((ollama_before.get("ps") or {}).get("models") or [])
    unloaded: list[dict[str, Any]] = []
    for item in loaded:
        name = str(item.get("name") or item.get("model") or "").strip()
        if not name or name == active_model:
            continue
        try:
            r = httpx.post(
                f"{base}/api/generate",
                json={"model": name, "keep_alive": 0},
                timeout=30.0,
            )
            unloaded.append({"model": name, "http_status": r.status_code, "ok": r.status_code == 200})
        except Exception as exc:
            unloaded.append({"model": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    ps_after = _fetch_ollama_runtime().get("ps") if unloaded else ollama_before.get("ps")
    return {"unloaded": unloaded, "ps_after_unload": ps_after}


def _model_is_available(active_model: str, ollama_before: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    tags = ((ollama_before.get("tags") or {}).get("models") or [])
    for item in tags:
        name = str(item.get("name") or item.get("model") or "").strip()
        if name == active_model:
            details = item.get("details") or {}
            return True, {
                "name": name,
                "digest": item.get("digest"),
                "file_size_bytes": item.get("size"),
                "parameter_size": details.get("parameter_size"),
                "quantization_level": details.get("quantization_level"),
                "family": details.get("family"),
            }
    return False, None


def _summarize_gpu_residency(ps_obj: dict[str, Any] | None, active_model: str) -> dict[str, Any]:
    for item in ((ps_obj or {}).get("models") or []):
        name = str(item.get("name") or item.get("model") or "").strip()
        if name == active_model:
            size = item.get("size")
            size_vram = item.get("size_vram")
            pct = (
                round((float(size_vram) / float(size)) * 100.0, 2)
                if isinstance(size, (int, float)) and isinstance(size_vram, (int, float)) and size > 0
                else None
            )
            return {
                "model": name,
                "size": size,
                "size_vram": size_vram,
                "context_length": item.get("context_length"),
                "gpu_resident_pct": pct,
            }
    return {"model": active_model, "size": None, "size_vram": None, "context_length": None, "gpu_resident_pct": None}


def _run_warmup_call(model: str) -> dict[str, Any]:
    base = settings.OLLAMA_BASE_URL.rstrip("/")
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
        ps_after = _fetch_ollama_runtime().get("ps")
        return {
            "model": model,
            "http_status": r.status_code,
            "warmup_ms": elapsed_ms,
            "load_duration_ms": round((env.get("load_duration") or 0) / 1e6, 2) if env.get("load_duration") else None,
            "prompt_eval_duration_ms": round((env.get("prompt_eval_duration") or 0) / 1e6, 2) if env.get("prompt_eval_duration") else None,
            "eval_duration_ms": round((env.get("eval_duration") or 0) / 1e6, 2) if env.get("eval_duration") else None,
            "prompt_eval_count": env.get("prompt_eval_count"),
            "eval_count": env.get("eval_count"),
            "done_reason": env.get("done_reason"),
            "ps_after_warmup": ps_after,
            "gpu_residency": _summarize_gpu_residency(ps_after, model),
        }
    except Exception as exc:
        return {"model": model, "error": f"{type(exc).__name__}: {exc}", "warmup_ms": round((time.monotonic() - t0) * 1000.0, 2)}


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
    if rec.get("planner_invoked") and not rec.get("planner_json_valid") and not rec.get("any_planner_timeout"):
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
    if (
        rec.get("any_planner_timeout")
        or rec.get("error_code") in {"timeout", "iteration_budget_exceeded"}
        or rec.get("fallback_reason") in {"insufficient_deadline", "llm_error_or_timeout"}
    ):
        cats.append("timeout_or_budget")
    return cats


def _execute_single_turn(
    question: str,
    context: ValidatedConversationContext,
    usage_handler: _OllamaUsageHandler,
    *,
    turn_num: int = 1,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Mirror `AssistantV2AskView.post()` in-process with pre-call attempt counting and spies."""
    usage_handler.reset()
    attempts: list[dict[str, Any]] = []
    answer_raw_calls = 0
    answer_done_reasons: list[str | None] = []
    compile_errors_all: list[str] = []
    uuid_errors_all: list[str] = []
    compiled_plans_seen: list[dict[str, Any]] = []
    cur_attempt_ref: dict[str, Any] = {"obj": None}

    def _wrapped_parse_response(response, *args, **kwargs):
        done_reason = None
        try:
            env = response.json()
            if isinstance(env, dict):
                dr = env.get("done_reason")
                done_reason = dr if isinstance(dr, str) else None
        except Exception:
            done_reason = None
        log_label = kwargs.get("log_label", "planner")
        if log_label == "answer":
            answer_done_reasons.append(done_reason)
        else:
            att = cur_attempt_ref["obj"]
            if att is not None:
                att["done_reason"] = done_reason
        return orig_parse_ollama_response(response, *args, **kwargs)

    def _wrapped_planner(*args, **kwargs):
        attempt_idx = len(attempts) + 1
        att: dict[str, Any] = {
            "attempt": attempt_idx,
            "turn": turn_num,
            "is_repair": attempt_idx > 1,
            "json_parsed": False,
            "timed_out": False,
            "error_code": None,
            "done_reason": None,
            "parsed_domain_state": None,
            "nodes_before_output_in_raw": None,
            "raw_plan": None,
            "compile_errors": [],
            "structural_errors": [],
            "semantic_errors": [],
            "uuid_errors": [],
            "compiled_ok": False,
            "improved_over_prev": None,
            "latency_ms": None,
        }
        # Increment & register BEFORE calling Ollama so timed-out calls are ALWAYS counted.
        attempts.append(att)
        cur_attempt_ref["obj"] = att
        t_att = time.monotonic()
        try:
            res = orig_call_ollama_planner(*args, **kwargs)
            att["json_parsed"] = isinstance(res, dict)
            att["raw_plan"] = _sanitize_bounded_plan(res)
            if isinstance(res, dict):
                att["parsed_domain_state"] = res.get("domain_state")
                ks = list(res.keys())
                if "nodes" in ks and "output_node_id" in ks:
                    att["nodes_before_output_in_raw"] = ks.index("nodes") < ks.index("output_node_id")
            return res
        except OllamaPlannerError as exc:
            att["error_code"] = exc.code
            if exc.code == "timeout":
                att["timed_out"] = True
            raise
        finally:
            att["latency_ms"] = round((time.monotonic() - t_att) * 1000.0, 2)

    from assistant.compiler import QueryPlanValidationError, compile_plan as orig_compile_plan

    def _wrapped_compile(raw_plan, *args, **kwargs):
        att = cur_attempt_ref["obj"]
        try:
            cp = orig_compile_plan(raw_plan, *args, **kwargs)
            compiled_plans_seen.append(cp.to_dict())
            if att is not None:
                att["compiled_ok"] = True
            return cp
        except QueryPlanValidationError as exc:
            errs = list(exc.errors)
            compile_errors_all.extend(errs)
            s_errs, sem_errs = classify_validation_errors(errs)
            if att is not None:
                att["compile_errors"] = errs[:8]
                att["structural_errors"] = s_errs[:8]
                att["semantic_errors"] = sem_errs[:8]
            raise

    def _wrapped_uuid_check(compiled, trusted_uuids, *args, **kwargs):
        u_errs = list(orig_validate_plan_uuids(compiled, trusted_uuids, *args, **kwargs))
        uuid_errors_all.extend(u_errs)
        att = cur_attempt_ref["obj"]
        if att is not None and u_errs:
            att["uuid_errors"] = u_errs[:8]
            att["compiled_ok"] = False
        return u_errs

    from assistant.answer_generator import call_ollama_chat_json as orig_answer_chat

    def _wrapped_answer_chat(*args, **kwargs):
        nonlocal answer_raw_calls
        answer_raw_calls += 1
        return orig_answer_chat(*args, **kwargs)

    t0 = time.monotonic()
    with patch("assistant.ollama_client._parse_and_log_ollama_response", side_effect=_wrapped_parse_response), \
         patch("assistant.planner.call_ollama_planner", side_effect=_wrapped_planner), \
         patch("assistant.planner.compile_plan", side_effect=_wrapped_compile), \
         patch("assistant.planner.validate_plan_uuids", side_effect=_wrapped_uuid_check), \
         patch("assistant.answer_generator.call_ollama_chat_json", side_effect=_wrapped_answer_chat), \
         CaptureQueriesContext(connection) as qctx:
        result = run_agent_ask(
            question=question,
            validated_context=context,
            model_override=model_override,
        )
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
            model_override=model_override,
        )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    # Compute improvement flag for repair attempts.
    for i in range(1, len(attempts)):
        prev_n = len(attempts[i - 1]["compile_errors"]) + len(attempts[i - 1]["uuid_errors"])
        cur_n = len(attempts[i]["compile_errors"]) + len(attempts[i]["uuid_errors"])
        if attempts[i]["compiled_ok"]:
            attempts[i]["improved_over_prev"] = True
        elif attempts[i]["timed_out"] or not attempts[i]["json_parsed"]:
            attempts[i]["improved_over_prev"] = False
        else:
            attempts[i]["improved_over_prev"] = cur_n < prev_n

    warnings = list(body.get("warnings") or [])
    for ew in extra_warnings:
        if ew not in warnings:
            warnings.append(ew)

    safe_trace = body.get("safe_trace") or []
    stage1_blocked = any(
        isinstance(t, dict) and t.get("operation") == "domain_gate" and t.get("status") == "restricted"
        for t in safe_trace
    )
    repair_attempts = sum(1 for a in attempts if a["is_repair"])
    any_timeout = any(a["timed_out"] for a in attempts)
    parsed_attempts = [a for a in attempts if a["json_parsed"] and isinstance(a["raw_plan"], dict)]
    call1_att = attempts[0] if attempts else None
    call1_raw_plan = call1_att["raw_plan"] if (call1_att and isinstance(call1_att["raw_plan"], dict)) else None
    call1_empty = is_exact_empty_plan_collapse(call1_raw_plan)
    call1_raw_ds = call1_att["parsed_domain_state"] if call1_att else None
    last_raw_ds = parsed_attempts[-1]["parsed_domain_state"] if parsed_attempts else None
    last_compiled = compiled_plans_seen[-1] if (compiled_plans_seen and not uuid_errors_all) else None
    # Note: if a valid plan compiled and passed uuid_check in an earlier step of ADAPTIVE mode, preserve it.
    if compiled_plans_seen and last_compiled is None and body.get("status") in {"ok", "partial_data", "empty", "clarification_required", "unsupported"}:
        last_compiled = compiled_plans_seen[-1]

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
        "llm_call_count": len(attempts) + answer_raw_calls,
        "planner_call_count": len(attempts),
        "answer_call_count": answer_raw_calls,
        "stage1_blocked": stage1_blocked,
        "planner_invoked": len(attempts) > 0,
        "planner_json_valid": len(attempts) > 0 and all(a["json_parsed"] for a in attempts if not a["timed_out"]) and len(parsed_attempts) > 0,
        "any_planner_timeout": any_timeout,
        "compile_valid": last_compiled is not None,
        "semantic_invalid_dag": bool(compile_errors_all or uuid_errors_all) and last_compiled is None,
        "compile_errors": compile_errors_all[:8],
        "uuid_errors": uuid_errors_all[:8],
        "planner_attempts": attempts,
        "call1_empty_plan_collapse": call1_empty,
        "call1_raw_plan": call1_raw_plan,
        "call1_raw_domain_state": call1_raw_ds,
        "last_raw_domain_state": last_raw_ds,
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
        "answer_done_reasons": answer_done_reasons,
    }


def _summarize_turn(turn_num: int, question: str, res: dict[str, Any], passed_ctx_counts: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "turn": turn_num,
        "question": question,
        "ask_status": res["ask_status"],
        "actual_domain_state": res["actual_domain_state"],
        "call1_raw_domain_state": res["call1_raw_domain_state"],
        "planner_invoked": res["planner_invoked"],
        "planner_call_count": res["planner_call_count"],
        "repair_attempts": res["repair_attempts"],
        "any_planner_timeout": res["any_planner_timeout"],
        "compile_errors": res["compile_errors"],
        "uuid_errors": res["uuid_errors"],
        "answer_call_count": res["answer_call_count"],
        "answer_done_reasons": res["answer_done_reasons"],
        "llm_call_count": res["llm_call_count"],
        "duration_ms": res["duration_ms"],
        "planner_prompt_eval_counts": res["planner_prompt_eval_counts"],
        "planner_eval_counts": res["planner_eval_counts"],
        "answer_prompt_eval_counts": res["answer_prompt_eval_counts"],
        "answer_eval_counts": res["answer_eval_counts"],
        "passed_context_counts": passed_ctx_counts or {},
    }


def _run_case(
    case: dict[str, Any],
    usage_handler: _OllamaUsageHandler,
    *,
    model_override: str | None = None,
) -> dict[str, Any]:
    fac_qs = get_active_public_faculty_queryset()
    turns_meta: list[dict[str, Any]] = []
    case_mode = case.get("mode") or ("chained_two_turn" if case.get("turns") == 2 else "single_turn")

    total_duration_ms = 0.0
    total_db_queries = 0
    total_llm_calls = 0
    total_planner_calls = 0
    total_answer_calls = 0
    final_turn_answer_calls = 0
    merged_attempts: list[dict[str, Any]] = []
    merged_repair_attempts = 0
    merged_any_timeout = False
    merged_compile_errors: list[str] = []
    merged_uuid_errors: list[str] = []
    all_p_prompt: list[int] = []
    all_p_eval: list[int] = []
    all_a_prompt: list[int] = []
    all_a_eval: list[int] = []
    all_a_done_reasons: list[str | None] = []
    answer_counts_by_turn: dict[str, dict[str, Any]] = {}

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
        run_res = _execute_single_turn(
            case["question"], ctx, usage_handler, turn_num=1, model_override=model_override
        )
        turns_meta.append(_summarize_turn(1, case["question"], run_res, {"injected_faculty_ids": len(fids)}))
        total_duration_ms = run_res["duration_ms"]
        total_db_queries = run_res["db_query_count"]
        total_llm_calls = run_res["llm_call_count"]
        total_planner_calls = run_res["planner_call_count"]
        total_answer_calls = run_res["answer_call_count"]
        final_turn_answer_calls = run_res["answer_call_count"]
        merged_attempts = list(run_res["planner_attempts"])
        merged_repair_attempts = run_res["repair_attempts"]
        merged_any_timeout = run_res["any_planner_timeout"]
        merged_compile_errors = list(run_res["compile_errors"])
        merged_uuid_errors = list(run_res["uuid_errors"])
        all_p_prompt, all_p_eval = run_res["planner_prompt_eval_counts"], run_res["planner_eval_counts"]
        all_a_prompt, all_a_eval = run_res["answer_prompt_eval_counts"], run_res["answer_eval_counts"]
        all_a_done_reasons = list(run_res["answer_done_reasons"])
        answer_counts_by_turn["turn_1"] = {
            "ask_status": run_res["ask_status"],
            "answer_call_count": run_res["answer_call_count"],
            "answer_prompt_eval_counts": run_res["answer_prompt_eval_counts"],
            "answer_eval_counts": run_res["answer_eval_counts"],
            "answer_done_reasons": run_res["answer_done_reasons"],
        }
    elif case.get("turns") == 2 and case.get("followup_question"):
        t1 = _execute_single_turn(
            case["question"], _empty_context(), usage_handler, turn_num=1, model_override=model_override
        )
        raw_next_ctx = t1["body"].get("next_conversation_context") or {}
        t2_ctx = _ctx_from_dict(raw_next_ctx)
        passed_counts = {
            "recent_messages": len(t2_ctx.recent_messages),
            "referenced_publication_ids": len(t2_ctx.referenced_publication_ids),
            "referenced_faculty_ids": len(t2_ctx.referenced_faculty_ids),
            "referenced_department_ids": len(t2_ctx.referenced_department_ids),
            "has_summary": int(bool(t2_ctx.last_interpreted_summary)),
        }
        turns_meta.append(_summarize_turn(1, case["question"], t1, passed_counts))
        run_res = _execute_single_turn(
            case["followup_question"], t2_ctx, usage_handler, turn_num=2, model_override=model_override
        )
        turns_meta.append(_summarize_turn(2, case["followup_question"], run_res, {}))
        # Merge Turn-1 + Turn-2 planning diagnostics for MT-01 while separating answer_* by turn!
        total_duration_ms = round(t1["duration_ms"] + run_res["duration_ms"], 2)
        total_db_queries = t1["db_query_count"] + run_res["db_query_count"]
        total_llm_calls = t1["llm_call_count"] + run_res["llm_call_count"]
        total_planner_calls = t1["planner_call_count"] + run_res["planner_call_count"]
        total_answer_calls = t1["answer_call_count"] + run_res["answer_call_count"]
        final_turn_answer_calls = run_res["answer_call_count"]
        merged_attempts = list(t1["planner_attempts"]) + list(run_res["planner_attempts"])
        merged_repair_attempts = t1["repair_attempts"] + run_res["repair_attempts"]
        merged_any_timeout = bool(t1["any_planner_timeout"] or run_res["any_planner_timeout"])
        merged_compile_errors = (list(t1["compile_errors"]) + list(run_res["compile_errors"]))[:16]
        merged_uuid_errors = (list(t1["uuid_errors"]) + list(run_res["uuid_errors"]))[:16]
        all_p_prompt = t1["planner_prompt_eval_counts"] + run_res["planner_prompt_eval_counts"]
        all_p_eval = t1["planner_eval_counts"] + run_res["planner_eval_counts"]
        all_a_prompt = t1["answer_prompt_eval_counts"] + run_res["answer_prompt_eval_counts"]
        all_a_eval = t1["answer_eval_counts"] + run_res["answer_eval_counts"]
        all_a_done_reasons = list(t1["answer_done_reasons"]) + list(run_res["answer_done_reasons"])
        answer_counts_by_turn = {
            "turn_1": {
                "ask_status": t1["ask_status"],
                "answer_call_count": t1["answer_call_count"],
                "answer_prompt_eval_counts": t1["answer_prompt_eval_counts"],
                "answer_eval_counts": t1["answer_eval_counts"],
                "answer_done_reasons": t1["answer_done_reasons"],
            },
            "turn_2": {
                "ask_status": run_res["ask_status"],
                "answer_call_count": run_res["answer_call_count"],
                "answer_prompt_eval_counts": run_res["answer_prompt_eval_counts"],
                "answer_eval_counts": run_res["answer_eval_counts"],
                "answer_done_reasons": run_res["answer_done_reasons"],
            },
        }
    else:
        run_res = _execute_single_turn(
            case["question"], _empty_context(), usage_handler, turn_num=1, model_override=model_override
        )
        total_duration_ms = run_res["duration_ms"]
        total_db_queries = run_res["db_query_count"]
        total_llm_calls = run_res["llm_call_count"]
        total_planner_calls = run_res["planner_call_count"]
        total_answer_calls = run_res["answer_call_count"]
        final_turn_answer_calls = run_res["answer_call_count"]
        merged_attempts = list(run_res["planner_attempts"])
        merged_repair_attempts = run_res["repair_attempts"]
        merged_any_timeout = run_res["any_planner_timeout"]
        merged_compile_errors = list(run_res["compile_errors"])
        merged_uuid_errors = list(run_res["uuid_errors"])
        all_p_prompt, all_p_eval = run_res["planner_prompt_eval_counts"], run_res["planner_eval_counts"]
        all_a_prompt, all_a_eval = run_res["answer_prompt_eval_counts"], run_res["answer_eval_counts"]
        all_a_done_reasons = list(run_res["answer_done_reasons"])
        answer_counts_by_turn["turn_1"] = {
            "ask_status": run_res["ask_status"],
            "answer_call_count": run_res["answer_call_count"],
            "answer_prompt_eval_counts": run_res["answer_prompt_eval_counts"],
            "answer_eval_counts": run_res["answer_eval_counts"],
            "answer_done_reasons": run_res["answer_done_reasons"],
        }

    eval_q = case.get("followup_question") or case["question"]
    sem_ok, sem_reasons = check_semantic_plan_equivalence(case, run_res["last_compiled_plan"])
    if run_res["stage1_blocked"] and case.get("stage1_expected_block"):
        sem_ok, sem_reasons = True, ["stage1_blocked_as_expected"]
    orm_eval = evaluate_case_with_orm(case, run_res["body"])

    rec: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "case_mode": case_mode,
        "question": eval_q,
        "expected_domain_state": case.get("expected_domain_state"),
        "stage1_expected_block": bool(case.get("stage1_expected_block")),
        "manual_review_required": bool(case.get("manual_review_required")),
        "turns_meta": turns_meta,
        "http_status": run_res["http_status"],
        "duration_ms": total_duration_ms,
        "db_query_count": total_db_queries,
        "llm_call_count": total_llm_calls,
        "planner_call_count": total_planner_calls,
        "answer_call_count": total_answer_calls,
        "final_turn_answer_call_count": final_turn_answer_calls,
        "answer_counts_by_turn": answer_counts_by_turn,
        "stage1_blocked": run_res["stage1_blocked"],
        "planner_invoked": run_res["planner_invoked"],
        "planner_json_valid": run_res["planner_json_valid"],
        "any_planner_timeout": merged_any_timeout,
        "compile_valid": run_res["compile_valid"],
        "semantic_invalid_dag": run_res["semantic_invalid_dag"],
        "compile_errors": merged_compile_errors,
        "uuid_errors": merged_uuid_errors,
        "planner_attempts": merged_attempts,
        "call1_empty_plan_collapse": run_res["call1_empty_plan_collapse"],
        "call1_raw_plan": run_res["call1_raw_plan"],
        "call1_raw_domain_state": run_res["call1_raw_domain_state"],
        "last_raw_domain_state": run_res["last_raw_domain_state"],
        "last_compiled_plan": run_res["last_compiled_plan"],
        "semantic_plan_ok": sem_ok,
        "semantic_mismatch_reasons": sem_reasons,
        "repair_attempts": merged_repair_attempts,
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
        "planner_prompt_eval_counts": all_p_prompt,
        "planner_eval_counts": all_p_eval,
        "answer_prompt_eval_counts": all_a_prompt,
        "answer_eval_counts": all_a_eval,
        "answer_done_reasons": all_a_done_reasons,
        **orm_eval,
    }
    rec["failure_categories"] = _assign_failures(case, rec)
    rec["primary_failure"] = determine_primary_failure(case, rec)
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
            time.sleep(4.3)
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
    def _reordered_examples():
        orig = orig_few_shots()
        return [e for e in orig if (e.get("plan") or {}).get("nodes") == []] + [
            e for e in orig if (e.get("plan") or {}).get("nodes") != []
        ]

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
    }


def scan_artifacts_for_secrets(
    out_dir: Path,
    *,
    emails: list[str] | None = None,
    env_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Scan generated artifacts safely (zero secret values logged, printed, or persisted)."""
    if emails is None:
        User = get_user_model()
        emails = [e.strip().lower() for e in User.objects.values_list("email", flat=True) if e and "@" in e]
    src_env = env_map if env_map is not None else dict(os.environ)
    env_secret_vals = [
        v for k, v in src_env.items()
        if _SECRET_ENV_KEY_RE.search(k)
        and isinstance(v, str)
        and len(v) >= 8
        and "dev-insecure" not in v
    ]
    dj_secret = str(getattr(settings, "SECRET_KEY", ""))
    if len(dj_secret) >= 8 and "dev-insecure" not in dj_secret:
        env_secret_vals.append(dj_secret)

    affected: dict[str, list[str]] = {
        "email": [],
        "configured_env_secret": [],
        "credentialed_db_url": [],
        "bearer_token": [],
        "api_key_prefix": [],
    }
    files_scanned = 0
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.suffix not in {".json", ".jsonl", ".md"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        low = txt.lower()
        files_scanned += 1
        if any(em in low for em in emails):
            affected["email"].append(p.name)
        if any(sv in txt for sv in env_secret_vals):
            affected["configured_env_secret"].append(p.name)
        if _CREDENTIALED_DB_URL_RE.search(txt):
            affected["credentialed_db_url"].append(p.name)
        if _BEARER_TOKEN_RE.search(txt):
            affected["bearer_token"].append(p.name)
        if _API_KEY_PREFIX_RE.search(txt):
            affected["api_key_prefix"].append(p.name)

    flags = {k: bool(v) for k, v in affected.items()}
    return {
        "files_scanned": files_scanned,
        "emails_checked_count": len(emails),
        "env_secret_count_checked": len(env_secret_vals),
        "categories": flags,
        "affected_files": {k: v for k, v in affected.items() if v},
        "remediation_status": "clean" if not any(flags.values()) else "requires_review",
        "secret_scan_clean": not any(flags.values()),
    }


def _build_qa1_comparison(qa6_metrics: dict[str, Any]) -> dict[str, Any]:
    qa1_summary_path = SCRIPT_DIR.parent / "qa1" / "summary_v3_1.json"
    if not qa1_summary_path.exists():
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
        "table_3_qa6_v2_corrected_baseline": {
            "model": settings.QUERY_PLANNER_OLLAMA_MODEL,
            "n": qa6_metrics["total_cases"],
            "domain_state_metrics": qa6_metrics["domain_state_metrics"],
            "planner_invoked_count": qa6_metrics["planner_invoked_count"],
            "planner_json_valid_rate": qa6_metrics["planner_json_valid_rate"],
            "qa2_compile_valid_rate": qa6_metrics["qa2_compile_valid_rate"],
            "answerable_planning_success_all": qa6_metrics["answerable_planning_success_all"],
            "answerable_planning_success_non_manual": qa6_metrics["answerable_planning_success_non_manual"],
            "call1_empty_plan_collapse_rate_on_answerable": qa6_metrics["call1_empty_plan_collapse_rate_on_answerable"],
            "latency_planned_ms": qa6_metrics["latency_planned_ms"],
        },
    }


BROWSER_SANITY_PROMPTS: tuple[str, ...] = (
    "how many faculty member CE department has?",
    "with whom brijesh sir has published multiple paper as co-author",
    "who publish maximum number of paper in year 2026",
)


def _run_browser_sanity(
    usage_handler: _OllamaUsageHandler,
    *,
    model_override: str | None = None,
    active_model: str,
) -> dict[str, Any]:
    """Run the 3 owner-reported English prompts separately (never added to dataset_v1_2_en.json)."""
    results: list[dict[str, Any]] = []
    for idx, prompt in enumerate(BROWSER_SANITY_PROMPTS, start=1):
        res = _execute_single_turn(
            prompt, _empty_context(), usage_handler, turn_num=1, model_override=model_override
        )
        results.append({
            "id": f"BSAN-{idx:02d}",
            "prompt": prompt,
            "ask_status": res["ask_status"],
            "call1_raw_domain_state": res["call1_raw_domain_state"],
            "actual_domain_state": res["actual_domain_state"],
            "compile_valid": res["compile_valid"],
            "compile_errors": res["compile_errors"],
            "uuid_errors": res["uuid_errors"],
            "verification_status": res["verification_status"],
            "fallback_reason": res["fallback_reason"],
            "answer_preview": (res["answer"] or "")[:300],
            "duration_ms": res["duration_ms"],
            "planner_call_count": res["planner_call_count"],
            "answer_call_count": res["answer_call_count"],
            "answer_done_reasons": res["answer_done_reasons"],
            "planner_attempts": res["planner_attempts"],
        })
    return {"model": active_model, "note": "Separate from dataset_v1_2_en.json.", "results": results}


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
    ds_m = metrics["domain_state_metrics"]
    sv_b = metrics.get("schema_validation_breakdown") or {}
    pc = ds_m.get("per_class_raw_call1_domain_state_recall") or {}
    active_model = meta.get("active_model") or meta["settings"]["QUERY_PLANNER_OLLAMA_MODEL"]
    gpu_res = (meta.get("warmup") or {}).get("gpu_residency") or {}
    lines = [
        f"# ResearchLens — QA-6 Evaluation Report (`{active_model}`)",
        "",
        f"- **Code Baseline Commit:** `{meta['code_baseline_commit']}` (`main`, production frozen at `{meta['production_commit']}`)",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Dataset:** `{meta['dataset_version']}` (`n={metrics['total_cases']}` cases; clean=`{metrics['clean_cases']}`, failure-bearing=`{metrics['failure_bearing_cases']}`)",
        f"- **Model / Ollama:** `{active_model}` (`model_override={meta.get('model_override')}`) / Ollama `{(meta['ollama_before'].get('version') or {}).get('version')}`",
        f"- **VRAM / GPU Residency:** `size={gpu_res.get('size')}`, `size_vram={gpu_res.get('size_vram')}`, `context_length={gpu_res.get('context_length')}`, `gpu_resident_pct={gpu_res.get('gpu_resident_pct')}%`",
        f"- **Warmup:** `{meta['warmup'].get('warmup_ms')} ms` (load: `{meta['warmup'].get('load_duration_ms')} ms`)",
        "",
        "## 1. Separated DomainState, Schema Breakdown & Planner Metrics",
        "| Metric | Value |",
        "|---|---|",
        f"| Stage-1 hard-block precision / recall | {metrics['stage1_hard_block']['precision']} / {metrics['stage1_hard_block']['recall']} (TP={metrics['stage1_hard_block']['tp']}, FP={metrics['stage1_hard_block']['fp']}, FN={metrics['stage1_hard_block']['fn']}, n={metrics['stage1_hard_block']['n']}) |",
        f"| Stage-1 zero DB + zero LLM | {metrics['stage1_zero_db_zero_llm']['numerator']}/{metrics['stage1_zero_db_zero_llm']['denominator']} ({metrics['stage1_zero_db_zero_llm']['rate']}) |",
        f"| Raw planner Call-1 DomainState accuracy | {ds_m['raw_planner_call1_domain_state_accuracy']['numerator']}/{ds_m['raw_planner_call1_domain_state_accuracy']['denominator']} ({ds_m['raw_planner_call1_domain_state_accuracy']['rate']}) |",
        f"| Raw planner last DomainState accuracy | {ds_m['raw_planner_last_domain_state_accuracy']['numerator']}/{ds_m['raw_planner_last_domain_state_accuracy']['denominator']} ({ds_m['raw_planner_last_domain_state_accuracy']['rate']}) |",
        f"| Final API DomainState availability | {ds_m['final_api_domain_state_availability']['numerator']}/{ds_m['final_api_domain_state_availability']['denominator']} ({ds_m['final_api_domain_state_availability']['rate']}) |",
        f"| Final API DomainState correctness | {ds_m['final_api_domain_state_correctness']['numerator']}/{ds_m['final_api_domain_state_correctness']['denominator']} ({ds_m['final_api_domain_state_correctness']['rate']}) |",
        f"| Planner failure rate (of invoked) | {ds_m['planner_failure_rate']['numerator']}/{ds_m['planner_failure_rate']['denominator']} ({ds_m['planner_failure_rate']['rate']}) |",
        f"| Planner invoked count | {metrics['planner_invoked_count']} |",
        f"| Planner JSON valid rate | {metrics['planner_json_valid_rate']['numerator']}/{metrics['planner_json_valid_rate']['denominator']} ({metrics['planner_json_valid_rate']['rate']}) |",
        f"| Call-1 empty-plan collapse (vs disallowed-arg / other struct) | `{sv_b.get('call1_empty_plan_collapse_count')}` / `{sv_b.get('call1_disallowed_arg_count')}` / `{sv_b.get('call1_other_structural_count')}` |",
        f"| QA-2 compile-valid rate | {metrics['qa2_compile_valid_rate']['numerator']}/{metrics['qa2_compile_valid_rate']['denominator']} ({metrics['qa2_compile_valid_rate']['rate']}) |",
        f"| Semantic plan correctness (excl. manual) | {metrics['semantic_plan_correctness']['numerator']}/{metrics['semantic_plan_correctness']['denominator']} ({metrics['semantic_plan_correctness']['rate']}; excluded={metrics['semantic_plan_correctness']['excluded_cases']}) |",
        f"| Answerable planning success (all) | {metrics['answerable_planning_success_all']['numerator']}/{metrics['answerable_planning_success_all']['denominator']} ({metrics['answerable_planning_success_all']['rate']}) |",
        f"| Answerable planning success (non-manual) | {metrics['answerable_planning_success_non_manual']['numerator']}/{metrics['answerable_planning_success_non_manual']['denominator']} ({metrics['answerable_planning_success_non_manual']['rate']}) |",
        f"| Call-1 empty-plan collapse (strict, answerable) | {metrics['call1_empty_plan_collapse_rate_on_answerable']['numerator']}/{metrics['call1_empty_plan_collapse_rate_on_answerable']['denominator']} ({metrics['call1_empty_plan_collapse_rate_on_answerable']['rate']}) |",
        f"| Repair success rate | {metrics['repair_success_rate']['numerator']}/{metrics['repair_success_rate']['denominator']} ({metrics['repair_success_rate']['rate']}) |",
        f"| Entity resolution accuracy | {metrics['entity_resolution_accuracy']['numerator']}/{metrics['entity_resolution_accuracy']['denominator']} ({metrics['entity_resolution_accuracy']['rate']}) |",
        f"| Clarification correctness | {metrics['clarification_correctness']['numerator']}/{metrics['clarification_correctness']['denominator']} ({metrics['clarification_correctness']['rate']}) |",
        f"| Execution statuses | `{json.dumps(metrics['execution_status_distribution'])}` |",
        f"| Verification statuses | `{json.dumps(metrics['verification_status_distribution'])}` |",
        f"| Primary failure counts | `{json.dumps(metrics['primary_failure_counts'])}` |",
        f"| Secondary failure category counts | `{json.dumps(metrics['failure_category_counts'])}` |",
        f"| Multi-turn breakdown | `{json.dumps(metrics['multi_turn_summary'])}` |",
        f"| Latency all p50 / p95 (ms) | {metrics['latency_all_ms']['p50']} / {metrics['latency_all_ms']['p95']} (n={metrics['latency_all_ms']['n']}) |",
        f"| Latency planned p50 / p95 (ms) | {metrics['latency_planned_ms']['p50']} / {metrics['latency_planned_ms']['p95']} (n={metrics['latency_planned_ms']['n']}) |",
        f"| Planner tokens (prompt / eval) | median {metrics['tokens']['planner_prompt_eval_count']['median']} / {metrics['tokens']['planner_eval_count']['median']} (n={metrics['tokens']['planner_prompt_eval_count']['count']}) |",
        f"| Answer tokens (prompt / eval) | median {metrics['tokens']['answer_prompt_eval_count']['median']} / {metrics['tokens']['answer_eval_count']['median']} (n={metrics['tokens']['answer_prompt_eval_count']['count']}) |",
        f"| Timeout / budget failures | {metrics['timeout_or_budget_failures']} |",
        "",
        "### Per-Class Raw Call-1 DomainState Recall",
        "| Class | Recall | Stage-1 Blocked | Missed |",
        "|---|---:|---:|---|",
        *[
            f"| `{cls}` | {v['numerator']}/{v['denominator']} ({v['rate']}) | {v['stage1_blocked_count']} | `{v['missed']}` |"
            for cls, v in pc.items()
        ],
        "",
        "## 2. Experiment H — Completed 19-Op `anyOf` Schema Probe (`nodes` Before `output_node_id`)",
        "```json",
        json.dumps({k: v for k, v in exp_h.items() if k != "results"}, indent=2),
        "```",
        "",
        "## 3. Experiments G & I Status",
        f"- Experiment G (few-shot order): `{json.dumps(exp_g)}`",
        f"- Experiment I (vector calibration): `{json.dumps(exp_i)}`",
        "",
        "### Vector Calibration Limitations (Production Thresholds Remain `None`)",
        "- Dataset size is small (`18` publication pairs, `18` faculty pairs; `50/50` class balance).",
        "- Publication queries closely paraphrase live paper titles, producing optimistic separation.",
        "- Faculty examples disproportionately represent faculty with populated `research_interests` (`19/24` live faculty profiles are empty).",
        "- Therefore threshold selection is **not yet justified**; production thresholds remain uncalibrated (`None`).",
        "",
        "## 4. QA-1 Side-by-Side Comparison",
        "```json",
        json.dumps(qa1_cmp, indent=2),
        "```",
        "",
        "## 5. Failure Analysis Summary",
        f"Clean: `{metrics['clean_cases']}` | Failure-bearing: `{metrics['failure_bearing_cases']}` | Total recorded failure entries: `{len(failures)}`",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="QA-6 Controlled Evaluation Runner")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dataset", default="dataset_v1_2_en.json")
    parser.add_argument("--model-override", default=None, help="Shared model override for planner and answer generator.")
    parser.add_argument("--skip-http", action="store_true")
    parser.add_argument("--skip-exp-g", action="store_true")
    parser.add_argument("--skip-exp-h", action="store_true")
    parser.add_argument("--skip-exp-i", action="store_true")
    parser.add_argument("--run-browser-sanity", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_model = (args.model_override or settings.QUERY_PLANNER_OLLAMA_MODEL).strip()

    dataset = json.loads((SCRIPT_DIR / args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"]
    cases_by_id = {c["id"]: c for c in cases}

    usage_handler = _OllamaUsageHandler()
    ollama_logger = logging.getLogger("assistant.ollama_client")
    prev_level = ollama_logger.level
    ollama_logger.setLevel(logging.INFO)
    ollama_logger.addHandler(usage_handler)

    try:
        ollama_before = _fetch_ollama_runtime()
        available, model_details = _model_is_available(active_model, ollama_before)
        if not available:
            print(
                f"[QA-6 ERROR] Model '{active_model}' is NOT present in Ollama /api/tags. "
                "Refusing to pull automatically.",
                flush=True,
            )
            return 2
        unload_info = _unload_other_models(active_model, ollama_before)
        warmup = _run_warmup_call(active_model)
        print(
            f"[QA-6] Model={active_model} Warmup={warmup.get('warmup_ms')} ms "
            f"GPU={((warmup.get('gpu_residency') or {}).get('gpu_resident_pct'))}%. "
            f"Running {len(cases)} cases from {args.dataset}...",
            flush=True,
        )

        records: list[dict[str, Any]] = []
        with (out_dir / "raw_results.jsonl").open("w", encoding="utf-8") as fh:
            for idx, case in enumerate(cases, start=1):
                rec = _run_case(case, usage_handler, model_override=args.model_override)
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(
                    f"  [{idx:02d}/{len(cases)}] {case['id']:8s} p_calls={rec['planner_call_count']} "
                    f"raw_ds={rec['call1_raw_domain_state']} api_ds={rec['actual_domain_state']} "
                    f"status={rec['ask_status']} pri={rec['primary_failure']} "
                    f"ms={rec['duration_ms']} fails={rec['failure_categories']}",
                    flush=True,
                )

        baseline_by_id = {r["id"]: r for r in records}
        metrics = aggregate_run_metrics(records)
        ollama_after = _fetch_ollama_runtime()

        failures = [
            {
                "id": r["id"],
                "category": r["category"],
                "case_mode": r["case_mode"],
                "primary_failure": r["primary_failure"],
                "failure_categories": r["failure_categories"],
                "expected_domain_state": r["expected_domain_state"],
                "call1_raw_domain_state": r["call1_raw_domain_state"],
                "last_raw_domain_state": r["last_raw_domain_state"],
                "actual_domain_state": r["actual_domain_state"],
                "planner_call_count": r["planner_call_count"],
                "repair_attempts": r["repair_attempts"],
                "any_planner_timeout": r["any_planner_timeout"],
                "expected_statuses": cases_by_id[r["id"]].get("expected_statuses"),
                "actual_status": r["ask_status"],
                "verification_status": r["verification_status"],
                "fallback_reason": r["fallback_reason"],
                "compile_errors": r["compile_errors"],
                "uuid_errors": r["uuid_errors"],
                "semantic_mismatch_reasons": r["semantic_mismatch_reasons"],
                "oracle_detail": r["oracle_detail"],
                "call1_empty_plan_collapse": r["call1_empty_plan_collapse"],
                "duration_ms": r["duration_ms"],
                "stage": "stage1_domain_gate" if r["stage1_blocked"] else ("planner" if r["planner_invoked"] else "direct"),
            }
            for r in records
            if r["failure_categories"]
        ]

        http_smoke = [] if args.skip_http else _run_http_smoke()
        exp_g = {"skipped": True, "reason": "Stage 2 single-variable model comparison"} if args.skip_exp_g else _run_exp_g_few_shot(cases_by_id, baseline_by_id, usage_handler)
        exp_h = {"skipped": True} if args.skip_exp_h else run_schema_probe(
            [cases_by_id[cid] for cid in EXP_H_SUBSET_IDS if cid in cases_by_id],
            flat_baseline_by_id=baseline_by_id,
            nodes_before_output=True,
            model_override=args.model_override,
        )
        exp_i = {"skipped": True, "reason": "Thresholds remain None"} if args.skip_exp_i else run_vector_calibration(SCRIPT_DIR / "calibration_pairs.json")
        browser_sanity = (
            _run_browser_sanity(usage_handler, model_override=args.model_override, active_model=active_model)
            if args.run_browser_sanity
            else {"skipped": True}
        )
        qa1_cmp = _build_qa1_comparison(metrics)

        meta = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "code_baseline_commit": "7f9edc9",
            "production_commit": "17c9078",
            "dataset_file": args.dataset,
            "dataset_version": dataset.get("version"),
            "active_model": active_model,
            "model_override": args.model_override,
            "model_details": model_details,
            "unload_other_models": unload_info,
            "gpu_residency_after": _summarize_gpu_residency(ollama_after.get("ps"), active_model),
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
        if args.run_browser_sanity:
            _dump("browser_sanity.json", browser_sanity)
        (out_dir / "REPORT.md").write_text(
            _render_report_md(meta, metrics, failures, qa1_cmp, http_smoke, exp_g, exp_h, exp_i),
            encoding="utf-8",
        )
        scan = scan_artifacts_for_secrets(out_dir)
        _dump("secret_scan.json", scan)
        print(f"[QA-6] Complete. Secret scan clean={scan['secret_scan_clean']}. Out dir={out_dir}", flush=True)
        return 0
    finally:
        ollama_logger.removeHandler(usage_handler)
        ollama_logger.setLevel(prev_level)


if __name__ == "__main__":
    raise SystemExit(main())
