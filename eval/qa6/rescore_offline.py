#!/usr/bin/env python3
"""Offline zero-Ollama re-scorer for QA-6 runs (e.g. `v1.1` -> `v1.2-en` `n=41`).

Reads an archived `raw_results.jsonl` (without modifying it), filters to a target
dataset's case IDs, recomputes `primary_failure` and aggregate metrics using the
current `eval/qa6/metrics.py`, and writes a clean summary directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

QA6_DIR = Path(__file__).resolve().parent
if str(QA6_DIR) not in sys.path:
    sys.path.insert(0, str(QA6_DIR))

from metrics import aggregate_run_metrics, determine_primary_failure  # noqa: E402


def rescore_run(
    *,
    source_jsonl: Path,
    dataset_path: Path,
    out_dir: Path,
    retired_ids: tuple[str, ...] = ("GUJ-01", "GUJ-02"),
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in dataset["cases"]}
    raw_lines = [
        json.loads(line)
        for line in source_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kept: list[dict[str, Any]] = []
    excluded: list[str] = []
    for rec in raw_lines:
        cid = rec["id"]
        if cid in retired_ids or cid not in cases_by_id:
            excluded.append(cid)
            continue
        rec_copy = dict(rec)
        rec_copy["primary_failure"] = determine_primary_failure(cases_by_id[cid], rec_copy)
        kept.append(rec_copy)

    metrics = aggregate_run_metrics(kept)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_rescore_zero_ollama_calls",
        "source_raw_results": str(source_jsonl),
        "dataset_file": str(dataset_path),
        "dataset_version": dataset.get("version"),
        "model": "llama3.2:latest",
        "excluded_ids": excluded,
        "retained_count": len(kept),
        "note": (
            "Re-scored offline from 20261229T1806Z_bfbee20_v1_1/raw_results.jsonl "
            "excluding GUJ-01 and GUJ-02. In that archived run, MT-01's planner_attempts "
            "contains only Turn 2 while planner_call_count=5 and duration_ms=26083.22 "
            "already sum Turns 1 and 2."
        ),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "rescored_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n",
        encoding="utf-8",
    )
    return {"meta": meta, "metrics": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline QA-6 JSONL re-scorer")
    parser.add_argument("--source-jsonl", required=True)
    parser.add_argument("--dataset", default=str(QA6_DIR / "dataset_v1_2_en.json"))
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    res = rescore_run(
        source_jsonl=Path(args.source_jsonl),
        dataset_path=Path(args.dataset),
        out_dir=Path(args.out_dir),
    )
    print(json.dumps({
        "retained_count": res["meta"]["retained_count"],
        "excluded_ids": res["meta"]["excluded_ids"],
        "primary_failure_counts": res["metrics"]["primary_failure_counts"],
        "schema_validation_breakdown": res["metrics"]["schema_validation_breakdown"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
