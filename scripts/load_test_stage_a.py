#!/usr/bin/env python3
"""Safe, repeatable Stage A availability-isolation load-test script.

Safety defaults:
- Requires an explicit --base-url (no hardcoded production target).
- Read-only against ordinary portal endpoints (health, departments, faculty, publications).
- Never creates, updates, or deletes portal records.
- Q&A POSTs require --allow-qa-posts; NLP POSTs require --allow-nlp-posts.

Examples:
  # Scenario A: Ordinary read-only API traffic only
  python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario A

  # Scenario D: Ordinary API traffic + burst Q&A requests beyond admission limit
  python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario D --allow-qa-posts

  # Scenario E: Internal/test NLP burst beyond NLP_MAX_CONCURRENT_REQUESTS
  python scripts/load_test_stage_a.py --base-url http://localhost:8080 --nlp-url http://127.0.0.1:8001 --scenario E --allow-nlp-posts

Record host CPU/RAM alongside any run with:
  docker stats --no-stream
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import sys
import time
import urllib.error
import urllib.request


@dataclass
class SampleResult:
    group: str
    status: int | str
    latency_ms: float
    error: str | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 2)


def _http_request(
    *,
    group: str,
    method: str,
    url: str,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> SampleResult:
    req_headers = {"Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return SampleResult(
                group=group,
                status=int(resp.status),
                latency_ms=round((time.monotonic() - started) * 1000.0, 2),
            )
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:
            pass
        return SampleResult(
            group=group,
            status=int(exc.code),
            latency_ms=round((time.monotonic() - started) * 1000.0, 2),
        )
    except Exception as exc:
        return SampleResult(
            group=group,
            status="error",
            latency_ms=round((time.monotonic() - started) * 1000.0, 2),
            error=f"{type(exc).__name__}: {exc}",
        )


def _summarize(group: str, results: list[SampleResult]) -> None:
    statuses = Counter(r.status for r in results)
    latencies = [r.latency_ms for r in results]
    rejected = sum(c for s, c in statuses.items() if s in (429, 503))
    failures = sum(c for s, c in statuses.items() if s == "error")
    print(f"\n[{group}]")
    print(f"  requests:           {len(results)}")
    print(f"  status_distribution: {dict(sorted((str(k), v) for k, v in statuses.items()))}")
    print(f"  rejected_429_503:   {rejected}")
    print(f"  conn_timeout_errs:  {failures}")
    print(f"  p50_ms:             {_percentile(latencies, 50)}")
    print(f"  p95_ms:             {_percentile(latencies, 95)}")
    print(f"  max_ms:             {round(max(latencies), 2) if latencies else 0.0}")


def main() -> int:
    parser = argparse.ArgumentParser(description="ResearchLens Stage A availability-isolation load probe.")
    parser.add_argument("--base-url", required=True, help="Explicit portal/Nginx base URL (e.g. http://localhost:8080).")
    parser.add_argument("--nlp-url", default="", help="Optional NLP base URL for Scenario E (internal/test endpoint only).")
    parser.add_argument("--scenario", choices=["A", "B", "C", "D", "E"], required=True)
    parser.add_argument("--ordinary-requests", type=int, default=40, help="Read-only ordinary API requests.")
    parser.add_argument("--ordinary-concurrency", type=int, default=10, help="Concurrent ordinary API workers.")
    parser.add_argument("--qa-requests", type=int, default=6, help="Total Q&A POSTs for Scenario D.")
    parser.add_argument("--nlp-requests", type=int, default=6, help="Total NLP POSTs for Scenario E.")
    parser.add_argument("--auth-token", default="", help="Optional Bearer JWT for authenticated read-only checks.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument("--allow-qa-posts", action="store_true", help="Explicit opt-in required for Q&A POST scenarios B/C/D.")
    parser.add_argument("--allow-nlp-posts", action="store_true", help="Explicit opt-in required for NLP POST scenario E.")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.auth_token}"} if args.auth_token.strip() else {}

    ordinary_paths = [
        "/api/v1/health/",
        "/api/v1/departments/",
        "/api/v1/faculty/",
        "/api/v1/publications/",
    ]
    qa_count = {"A": 0, "B": 1, "C": 2, "D": max(3, args.qa_requests), "E": 0}[args.scenario]
    nlp_count = args.nlp_requests if args.scenario == "E" else 0

    if qa_count > 0 and not args.allow_qa_posts:
        print("Refusing to send Q&A POST requests without --allow-qa-posts.", file=sys.stderr)
        return 2
    if nlp_count > 0:
        if not args.allow_nlp_posts:
            print("Refusing to send NLP POST requests without --allow-nlp-posts.", file=sys.stderr)
            return 2
        if not args.nlp_url.strip():
            print("Scenario E requires --nlp-url pointing to an internal or test NLP endpoint.", file=sys.stderr)
            return 2

    print(
        f"Running Scenario {args.scenario} against {base} "
        f"(ordinary={args.ordinary_requests}, qa={qa_count}, nlp={nlp_count})."
    )
    print("Tip: run `docker stats` in another terminal to record CPU and RAM during the run.")

    total_workers = max(1, args.ordinary_concurrency + qa_count + nlp_count)
    results: list[SampleResult] = []
    with ThreadPoolExecutor(max_workers=total_workers) as pool:
        futures = []
        for idx in range(args.ordinary_requests):
            path = ordinary_paths[idx % len(ordinary_paths)]
            futures.append(
                pool.submit(
                    _http_request,
                    group="ordinary",
                    method="GET",
                    url=f"{base}{path}",
                    headers=headers,
                    timeout=min(args.timeout, 30.0),
                )
            )
        for idx in range(qa_count):
            futures.append(
                pool.submit(
                    _http_request,
                    group="qa",
                    method="POST",
                    url=f"{base}/api/v1/assistant/v2/ask/",
                    payload={"question": f"How many publications are listed in total? (probe {idx + 1})"},
                    headers=headers,
                    timeout=args.timeout,
                )
            )
        if nlp_count > 0:
            nlp_base = args.nlp_url.rstrip("/")
            for idx in range(nlp_count):
                futures.append(
                    pool.submit(
                        _http_request,
                        group="nlp",
                        method="POST",
                        url=f"{nlp_base}/nlp/embeddings/generate/",
                        payload={"texts": [f"Stage A load probe text {idx + 1}"]},
                        timeout=min(args.timeout, 30.0),
                    )
                )
        for fut in as_completed(futures):
            results.append(fut.result())

    for grp in ("ordinary", "qa", "nlp"):
        subset = [r for r in results if r.group == grp]
        if subset:
            _summarize(grp, subset)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
