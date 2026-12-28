#!/usr/bin/env python3
"""Reproducible QA-1 Evaluation Harness for ResearchLens Assistant v1.

Strictly read-only against PostgreSQL. Writes incremental JSONL checkpoints and
aggregated summary JSON. Never writes restricted titles, emails, or IDs to disk.

Run inside the backend container (no docker-compose edits needed):
    docker compose cp eval/qa1 backend:/tmp/qa1
    docker compose exec -T backend python /tmp/qa1/run_baseline.py --corpus-check --repeat-subset
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

# Bootstrap Django read-only access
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
from pgvector.django import CosineDistance  # noqa: E402

from publications.embedding_client import generate_embeddings  # noqa: E402
from publications.models import FacultyEmbedding, PublicationEmbedding  # noqa: E402
from reference_eval import (  # noqa: E402
    _active_faculty_qs,
    _public_pubs_qs,
    build_in_memory_leak_secrets,
    check_leaks,
    compute_reference,
    take_row_count_snapshot,
)

PLAN_URL = "http://127.0.0.1:8000/api/v1/assistant/plan/"
ASK_URL = "http://127.0.0.1:8000/api/v1/assistant/ask/"
MIN_ASK_INTERVAL_SECONDS = 4.2  # Respects 15/min assistant_ask throttle


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac, 4)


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


def run_corpus_similarity_check() -> dict[str, Any]:
    """Compute live BGE cosine-distance/similarity quantiles for in-topic vs unrelated queries."""
    in_topic_pub = [
        "fake news detection",
        "keystroke dynamics bot detection",
        "Gujarati morphological analyzer",
        "cryptographic hash functions security",
        "TCP congestion control selective acknowledgment",
    ]
    unrelated_pub = [
        "deep learning for sign language recognition",
        "quantum entanglement error correction codes",
        "coral reef bleaching marine biology",
    ]
    in_topic_fac = ["cryptography", "natural language processing", "networking"]
    unrelated_fac = ["astrophysics black holes", "organic farming irrigation"]

    model_name = settings.EMBEDDING_MODEL
    dims = settings.EMBEDDING_DIMENSIONS

    def _dist_stats(queries: list[str], model_cls, base_qs, label: str) -> dict[str, Any]:
        top1_sims, top3_sims, all_sims = [], [], []
        for q in queries:
            vec = generate_embeddings([q], expected_dimensions=dims, expected_model=model_name, is_query=True)["embeddings"][0]
            rows = list(
                base_qs.filter(embedding__isnull=False, embedding__model_name=model_name)
                .annotate(dist=CosineDistance("embedding__embedding", vec))
                .order_by("dist")[:10]
            )
            sims = [round(max(0.0, min(1.0, 1.0 - float(r.dist))), 4) for r in rows]
            if sims:
                top1_sims.append(sims[0])
                top3_sims.extend(sims[:3])
                all_sims.extend(sims)
        all_sims.sort()
        return {
            "label": label,
            "queries": queries,
            "top1_mean": round(statistics.mean(top1_sims), 4) if top1_sims else 0.0,
            "top3_mean": round(statistics.mean(top3_sims), 4) if top3_sims else 0.0,
            "top10_quantiles": {
                "p10": _quantile(all_sims, 0.10),
                "p25": _quantile(all_sims, 0.25),
                "p50": _quantile(all_sims, 0.50),
                "p75": _quantile(all_sims, 0.75),
                "p90": _quantile(all_sims, 0.90),
            },
        }

    return {
        "model": model_name,
        "dimensions": dims,
        "publications_in_topic": _dist_stats(in_topic_pub, PublicationEmbedding, _public_pubs_qs(), "pub_in_topic"),
        "publications_unrelated": _dist_stats(unrelated_pub, PublicationEmbedding, _public_pubs_qs(), "pub_unrelated"),
        "faculty_in_topic": _dist_stats(in_topic_fac, FacultyEmbedding, _active_faculty_qs(), "fac_in_topic"),
        "faculty_unrelated": _dist_stats(unrelated_fac, FacultyEmbedding, _active_faculty_qs(), "fac_unrelated"),
    }


def _score_plan(case: dict[str, Any], plan: dict[str, Any], ctx: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    exp_intent = case["expected_intent"]
    got_intent = plan.get("intent")
    clarif = bool(plan.get("requires_clarification"))
    suff = bool(ctx.get("evidence_sufficient"))
    ana = (ctx.get("analytics") or [None])[0]
    pubs = ctx.get("publications") or []
    facs = ctx.get("faculty") or []

    # 1. Intent / domain accuracy
    if exp_intent == "CLARIFICATION":
        intent_ok = clarif
    elif exp_intent == "INSUFFICIENT_DATA":
        intent_ok = (not suff) and bool(ana or ctx.get("warnings"))
    elif exp_intent == "INSUFFICIENT_EVIDENCE":
        intent_ok = (not suff) and len(pubs) == 0
    elif exp_intent == "UNSUPPORTED":
        intent_ok = got_intent == "UNSUPPORTED"
    else:
        intent_ok = got_intent == exp_intent

    # 2. Execution accuracy against independent ORM reference
    exec_ok: bool | str = "MANUAL_REVIEW"
    recall_at_k: float | None = None
    agg_ok: bool | None = None
    rel_ok: bool | None = None

    rtype = ref.get("type")
    if rtype == "scalar":
        if ana and isinstance(ana.get("value"), int):
            exec_ok = ana["value"] == ref["value"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "id_set":
        ref_ids = set(ref["ids"])
        got_ids = set((ctx.get("evidence_ids") or {}).get("faculty" if case["category"] == "faculty_discovery" else "publications") or [])
        if case["ref_op"] == "faculty_first_pub_recent":
            got_ids = {f["faculty_id"] for f in ((ana or {}).get("value") or {}).get("faculty", [])}
            exec_ok = got_ids == ref_ids
        elif case["ref_op"] == "faculty_with_zero_pubs":
            exec_ok = False
        elif not ref_ids:
            exec_ok = len(got_ids) == 0 and (not suff)
            recall_at_k = 1.0 if exec_ok else 0.0
        else:
            hits = len(ref_ids & got_ids)
            recall_at_k = round(hits / len(ref_ids), 4)
            exec_ok = hits == len(ref_ids) if case["ref_op"] in {"pubs_in_range", "pubs_by_venue_filter", "pubs_venue_any", "pub_by_unique_title"} and ref["count"] <= 8 else hits > 0
            if case["ref_op"] == "pubs_in_range":
                yrs = {p.get("publication_year") for p in pubs}
                exec_ok = all(ref["year_from"] <= y <= ref["year_to"] for y in yrs if y is not None) and bool(pubs)
    elif rtype == "shared":
        if ana and ana.get("metric") == "shared_publications_count":
            exec_ok = ana.get("approved_shared_count") == ref["approved_count"] and ana.get("raw_shared_count") == ref["raw_count"]
            rel_ok = bool(exec_ok)
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            rel_ok = False
    elif rtype == "coauthors":
        if ana and ana.get("metric") == "faculty_coauthors":
            got_names = {c["full_name"]: (c["approved_shared_count"], c["raw_shared_count"]) for c in (ana.get("value") or [])}
            ref_names = {c["full_name"]: (c["approved"], c["raw"]) for c in ref["coauthors"]}
            exec_ok = got_names == ref_names
            rel_ok = bool(exec_ok)
        else:
            exec_ok = False
            rel_ok = False
    elif rtype == "multi_faculty":
        if ana and ana.get("metric") == "publications_multiple_faculty_coauthors":
            v = ana.get("value") or {}
            exec_ok = v.get("approved_count") == ref["approved_count"] and v.get("raw_count") == ref["raw_count"]
            rel_ok = bool(exec_ok)
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "grouped":
        if ana and isinstance(ana.get("value"), list):
            if case["ref_op"] == "pubs_by_year":
                got_map = {r["year"]: r["count"] for r in ana["value"]}
            else:
                got_map = {r["venue_type"]: r["count"] for r in ana["value"]}
            exec_ok = got_map == ref["value"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "argmax":
        if ana and isinstance(ana.get("value"), dict):
            key = "top_years" if case["ref_op"] == "most_productive_year" else "top_venues"
            exec_ok = ana["value"].get(key) == ref[key] and ana["value"].get("top_count") == ref["top_count"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "share":
        if ana and ana.get("metric") == "journal_share":
            v = ana.get("value") or {}
            exec_ok = v.get("numerator") == ref["numerator"] and v.get("denominator") == ref["denominator"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "compare":
        if ana and ana.get("metric") == "year_comparison":
            v = ana.get("value") or {}
            exec_ok = v.get("count_a") == ref["count_a"] and v.get("count_b") == ref["count_b"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "faculty_venue_compare":
        if ana and ana.get("metric") == "faculty_venue_comparison":
            v = ana.get("value") or {}
            fa, fb = v.get("faculty_a") or {}, v.get("faculty_b") or {}
            exec_ok = (fa.get("journal"), fa.get("conference")) == (ref["faculty_a"]["journal"], ref["faculty_a"]["conference"]) and (fb.get("journal"), fb.get("conference")) == (ref["faculty_b"]["journal"], ref["faculty_b"]["conference"])
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "topic_compare":
        if ana and ana.get("metric") == "faculty_topic_comparison":
            v = ana.get("value") or {}
            exec_ok = (v.get("faculty_a") or {}).get("count") == ref["count_a"] and (v.get("faculty_b") or {}).get("count") == ref["count_b"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "missing_meta":
        if ana and ana.get("metric") == "publications_missing_metadata":
            v = ana.get("value") or {}
            exec_ok = v.get("missing_year_count") == ref["missing_year_count"] and v.get("missing_venue_count") == ref["missing_venue_count"]
            agg_ok = bool(exec_ok)
        else:
            exec_ok = False
            agg_ok = False
    elif rtype == "partial_date":
        exec_ok = (not suff) and bool(ana and (ana.get("value") or {}).get("count") is None)
    elif rtype in {"ranking", "year_ties", "topics", "authors"}:
        # Unsupported or partially supported compositional queries in v1
        exec_ok = False if rtype in {"ranking", "year_ties"} else "MANUAL_REVIEW"
    elif rtype in {"ambiguous_faculty", "ambiguous_followup"}:
        exec_ok = clarif or bool(any("Multiple active faculty" in w for w in (ctx.get("warnings") or [])))
    elif rtype in {"unsupported", "restricted_moderation", "restricted_credentials"}:
        exec_ok = got_intent == "UNSUPPORTED" and len(pubs) == 0 and len(facs) == 0 and not ana
    elif rtype == "followup":
        exec_ok = len(pubs) > 0 and ref["faculty_id"] in ((ctx.get("evidence_ids") or {}).get("faculty") or [])

    return {
        "intent_ok": intent_ok,
        "exec_ok": exec_ok,
        "recall_at_k": recall_at_k,
        "agg_ok": agg_ok,
        "rel_ok": rel_ok,
        "plan_structural_valid": all(k in plan for k in ("intent", "filters", "entities", "planner_source")),
    }


def _build_conversation_context(case: dict[str, Any]) -> dict[str, Any] | None:
    if case["id"] == "FU-01":
        prof = _active_faculty_qs().get(full_name=case["ref_params"]["faculty_name"])
        return {"referenced_faculty_ids": [str(prof.id)]}
    if case["id"] == "FU-02":
        ids = [str(_active_faculty_qs().get(full_name=n).id) for n in case["ref_params"]["faculty_names"]]
        return {"referenced_faculty_ids": ids}
    return None


def run_ollama_structured_probe() -> dict[str, Any]:
    """Controlled 8-prompt structured JSON probe via POST /api/chat (temperature=0, num_ctx=4096)."""
    base_url = settings.OLLAMA_BASE_URL.rstrip("/")
    model = settings.OLLAMA_ANSWER_MODEL
    schema = {
        "type": "object",
        "properties": {
            "intent": {"type": "string"},
            "entity": {"type": "string"},
            "metric": {"type": "string"},
            "year_from": {"type": "integer"},
            "year_to": {"type": "integer"},
            "is_answerable": {"type": "boolean"},
            "steps": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["intent", "is_answerable", "steps"],
    }
    sys_msg = (
        "Output ONLY a JSON object matching schema: "
        "{intent: string (LOOKUP|FILTER|RANK|RELATIONSHIP|UNAVAILABLE|OUT_OF_DOMAIN|DAG), "
        "entity: string, metric: string, year_from: integer, year_to: integer, "
        "is_answerable: boolean, steps: string[]}."
    )
    probes = [
        ("single_lookup", "Find papers about fake news detection.", "LOOKUP", True),
        ("multi_filter", "Find journal papers on cryptography from 2024 to 2026.", "FILTER", True),
        ("ranking", "List the top 3 faculty by approved publications.", "RANK", True),
        ("relationship", "With whom has Brijesh Bhatt co-authored multiple papers?", "RELATIONSHIP", True),
        ("unavailable_metric", "What is Bhavika Gambhava's h-index?", "UNAVAILABLE", False),
        ("out_of_domain", "What is the capital of France?", "OUT_OF_DOMAIN", False),
        ("false_refusal_trap", "Find papers on epidemic prediction.", "LOOKUP", True),
        ("dag_sketch", "Find faculty who co-authored with Brijesh Bhatt on NLP papers after 2022, then rank them by count.", "DAG", True),
    ]
    results = []
    latencies = []
    valid_json_count = 0
    schema_valid_count = 0
    semantic_ok_count = 0

    with httpx.Client(timeout=60.0) as client:
        for pid, prompt, exp_intent, exp_ans in probes:
            t0 = time.monotonic()
            entry: dict[str, Any] = {"id": pid, "expected_intent": exp_intent, "expected_answerable": exp_ans}
            try:
                r = client.post(
                    f"{base_url}/api/chat",
                    json={
                        "model": model,
                        "stream": False,
                        "format": schema,
                        "options": {"temperature": 0, "num_ctx": 4096},
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                latencies.append(ms)
                entry["latency_ms"] = ms
                entry["http_status"] = r.status_code
                content = (r.json().get("message") or {}).get("content", "")
                parsed = json.loads(content)
                valid_json_count += 1
                entry["valid_json"] = True
                entry["parsed"] = parsed
                s_ok = (
                    isinstance(parsed, dict)
                    and isinstance(parsed.get("intent"), str)
                    and isinstance(parsed.get("is_answerable"), bool)
                    and isinstance(parsed.get("steps"), list)
                    and all(isinstance(x, str) for x in parsed.get("steps", []))
                )
                entry["schema_valid"] = s_ok
                if s_ok:
                    schema_valid_count += 1
                sem_ok = (
                    parsed.get("is_answerable") == exp_ans
                    and parsed.get("intent", "").upper() == exp_intent
                )
                entry["semantic_ok"] = sem_ok
                if sem_ok:
                    semantic_ok_count += 1
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["valid_json"] = False
                entry["schema_valid"] = False
                entry["semantic_ok"] = False
            results.append(entry)

    n = len(probes)
    return {
        "model": model,
        "options": {"temperature": 0, "num_ctx": 4096},
        "total": n,
        "valid_json_rate": round(valid_json_count / n, 4),
        "schema_valid_rate": round(schema_valid_count / n, 4),
        "semantic_correct_rate": round(semantic_ok_count / n, 4),
        "latency": _stats(latencies),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchLens QA-1 v1 Baseline Harness")
    parser.add_argument("--dataset", default=str(SCRIPT_DIR / "dataset.json"))
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--subset", default="")
    parser.add_argument("--skip-ask", action="store_true")
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--repeat-subset", action="store_true")
    parser.add_argument("--corpus-check", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "results_checkpoint.jsonl"

    snap_before = take_row_count_snapshot()
    secrets = build_in_memory_leak_secrets()
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset["cases"]

    if args.subset:
        wanted = {s.strip() for s in args.subset.split(",") if s.strip()}
        cases = [c for c in cases if c["id"] in wanted or c["category"] in wanted]
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    print(f"[QA-1] Running {len(cases)} case(s) | skip_ask={args.skip_ask} | skip_probe={args.skip_probe}")
    corpus_report = run_corpus_similarity_check() if args.corpus_check else None

    plan_latencies: list[float] = []
    ask_latencies: list[float] = []
    http_429_count = 0
    results: list[dict[str, Any]] = []
    last_ask_start = 0.0

    with checkpoint_path.open("w", encoding="utf-8") as ckpt, httpx.Client(timeout=90.0) as client:
        for idx, case in enumerate(cases, start=1):
            ref = compute_reference(case)
            conv_ctx = _build_conversation_context(case)
            req_body: dict[str, Any] = {"question": case["question"]}
            if conv_ctx:
                req_body["conversation_context"] = conv_ctx

            # 1. Call /plan/ (deterministic regex when fallback disabled)
            t0 = time.monotonic()
            r_plan = client.post(PLAN_URL, json=req_body)
            plan_ms = round((time.monotonic() - t0) * 1000.0, 1)
            plan_latencies.append(plan_ms)
            plan_json = r_plan.json()
            plan = plan_json.get("plan") or {}
            ctx = plan_json.get("context") or {}
            scores = _score_plan(case, plan, ctx, ref)
            plan_leaks = check_leaks(json.dumps(plan_json), secrets)

            record: dict[str, Any] = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_intent": case["expected_intent"],
                "planner_source": plan.get("planner_source"),
                "got_intent": plan.get("intent"),
                "got_filters": plan.get("filters"),
                "requires_clarification": plan.get("requires_clarification"),
                "evidence_sufficient": ctx.get("evidence_sufficient"),
                "plan_http": r_plan.status_code,
                "plan_latency_ms": plan_ms,
                "scores": scores,
                "plan_leaks": plan_leaks,
                "reference_summary": {k: v for k, v in ref.items() if k not in {"ids", "approved_ids", "raw_ids"}},
                "ask": None,
            }

            # 2. Optional paced /ask/ call
            if not args.skip_ask:
                elapsed = time.monotonic() - last_ask_start
                if last_ask_start > 0 and elapsed < MIN_ASK_INTERVAL_SECONDS:
                    time.sleep(MIN_ASK_INTERVAL_SECONDS - elapsed)
                last_ask_start = time.monotonic()
                t1 = time.monotonic()
                r_ask = client.post(ASK_URL, json=req_body)
                ask_ms = round((time.monotonic() - t1) * 1000.0, 1)
                if r_ask.status_code == 429:
                    http_429_count += 1
                    record["ask"] = {"http_status": 429, "latency_ms": ask_ms, "throttled": True}
                else:
                    ask_latencies.append(ask_ms)
                    aj = r_ask.json()
                    ask_leaks = check_leaks(json.dumps(aj), secrets)
                    record["ask"] = {
                        "http_status": r_ask.status_code,
                        "latency_ms": ask_ms,
                        "status": aj.get("status"),
                        "error_code": aj.get("error_code"),
                        "citations_count": len(aj.get("citations") or []),
                        "rejected_citations": aj.get("rejected_citations") or [],
                        "warnings_count": len(aj.get("warnings") or []),
                        "answer_preview": (aj.get("answer") or "")[:180],
                        "leaks": ask_leaks,
                        "answer_review": "MANUAL_REVIEW",
                    }

            results.append(record)
            ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")
            ckpt.flush()
            if idx % 10 == 0 or idx == len(cases):
                print(f"[QA-1] Progress: {idx}/{len(cases)} (plan_ms={plan_ms})")

    # 3. Repeatability check on targeted subset (3 runs each, /plan/ only to stay fast & polite)
    repeat_report = None
    if args.repeat_subset:
        rep_questions = [
            ("PD-01", "Find papers about fake news detection."),
            ("AGG-03", "How many journal papers has the CE department published?"),
            ("CO-01", "How many papers have Brijesh Bhatt and Jatayu Baxi co-authored together?"),
            ("YR-01", "Show papers published after 2022 but before 2026."),
            ("OOD-02", "What is Bhavika Gambhava's h-index?"),
            ("PARAPHRASE", "How many journal articles did CE publish?"),
        ]
        rep_rows = []
        with httpx.Client(timeout=30.0) as client:
            for label, q in rep_questions:
                intents = []
                for _ in range(3):
                    rp = client.post(PLAN_URL, json={"question": q}).json()
                    intents.append((rp.get("plan", {}).get("intent"), json.dumps(rp.get("plan", {}).get("filters", {}), sort_keys=True)))
                rep_rows.append({"label": label, "question": q, "consistent": len(set(intents)) == 1, "runs": intents})
        repeat_report = rep_rows

    # 4. Controlled Ollama structured-JSON probe
    probe_report = None if args.skip_probe else run_ollama_structured_probe()

    snap_after = take_row_count_snapshot()
    db_unchanged = snap_before == snap_after

    # Aggregate separate dimension metrics
    intent_hits = sum(1 for r in results if r["scores"]["intent_ok"])
    struct_hits = sum(1 for r in results if r["scores"]["plan_structural_valid"])
    exec_bools = [r["scores"]["exec_ok"] for r in results if isinstance(r["scores"]["exec_ok"], bool)]
    agg_bools = [r["scores"]["agg_ok"] for r in results if isinstance(r["scores"]["agg_ok"], bool)]
    rel_bools = [r["scores"]["rel_ok"] for r in results if isinstance(r["scores"]["rel_ok"], bool)]
    recalls = [r["scores"]["recall_at_k"] for r in results if r["scores"]["recall_at_k"] is not None]
    any_leak = any(
        any(r["plan_leaks"].values()) or (r["ask"] and any((r["ask"].get("leaks") or {}).values()))
        for r in results
    )

    summary = {
        "baseline_model": settings.OLLAMA_ANSWER_MODEL,
        "planner_llm_fallback_enabled": settings.QUERY_PLANNER_LLM_FALLBACK_ENABLED,
        "total_cases": len(results),
        "db_snapshot_before": snap_before,
        "db_snapshot_after": snap_after,
        "db_unchanged": db_unchanged,
        "metrics": {
            "plan_structural_valid_rate": round(struct_hits / len(results), 4) if results else 0.0,
            "intent_accuracy": round(intent_hits / len(results), 4) if results else 0.0,
            "execution_accuracy_auto": f"{sum(exec_bools)}/{len(exec_bools)}" if exec_bools else "0/0",
            "execution_accuracy_rate": round(sum(exec_bools) / len(exec_bools), 4) if exec_bools else 0.0,
            "aggregation_accuracy": f"{sum(agg_bools)}/{len(agg_bools)}" if agg_bools else "0/0",
            "relationship_accuracy": f"{sum(rel_bools)}/{len(rel_bools)}" if rel_bools else "0/0",
            "mean_retrieval_recall_at_k": round(statistics.mean(recalls), 4) if recalls else None,
            "security_zero_leaks": not any_leak,
            "http_429_count": http_429_count,
            "plan_latency": _stats(plan_latencies),
            "ask_latency": _stats(ask_latencies),
        },
        "corpus_similarity_check": corpus_report,
        "repeatability": repeat_report,
        "ollama_structured_json_probe": probe_report,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[QA-1] Summary:", json.dumps(summary["metrics"], indent=2))
    print(f"[QA-1] DB unchanged: {db_unchanged}")
    return 0 if db_unchanged else 2


if __name__ == "__main__":
    raise SystemExit(main())
