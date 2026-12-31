#!/usr/bin/env python3
"""Test-only delayed mock Ollama HTTP server (stdlib only, no extra deps).

Implements POST /api/chat matching core-backend/assistant/ollama_client.py and
exposes GET /__mock_stats for deterministic test synchronization.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time

DELAY_SECONDS = float(os.getenv("MOCK_DELAY_SECONDS", "4.0"))
PORT = int(os.getenv("MOCK_PORT", "11434"))

_lock = threading.Lock()
_seq = 0
_in_flight = 0
_max_in_flight = 0
_arrivals = 0
_completions = 0
_events: list[dict[str, object]] = []


def _build_query_spec_payload() -> dict[str, object]:
    """Return a schema-valid QuerySpec counting all public publications."""
    return {
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "intent": "count",
        "target_entity": "Publication",
        "subject_entities": [],
        "topic_query": None,
        "topic_match_basis": None,
        "filters": [],
        "relationship": None,
        "relationship_direction": None,
        "min_count": None,
        "max_count": None,
        "author_role": None,
        "depth": None,
        "group_by": None,
        "include_zero_entities": None,
        "count_unit": "UNIQUE_PUBLICATIONS",
        "metric_unit": None,
        "association_scope": None,
        "requested_k": None,
        "descending": None,
        "include_ties": None,
        "compare": None,
        "explain_target": None,
        "include_related_faculty": None,
    }


def _build_answer_payload() -> dict[str, object]:
    """Return a schema-valid grounded QA-5 answer matching 1 seeded publication."""
    return {
        "segments": [{"text": "There is 1 publication.", "citations": []}],
        "limitations_note": None,
    }


def _choose_response_kind(req_body: dict[str, object]) -> tuple[str, dict[str, object]]:
    fmt = req_body.get("format")
    props = fmt.get("properties") if isinstance(fmt, dict) else None
    if isinstance(props, dict) and "segments" in props:
        return "answer", _build_answer_payload()
    return "planner", _build_query_spec_payload()


class MockOllamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, body: dict[str, object]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/__mock_stats":
            with _lock:
                payload = {
                    "in_flight": _in_flight,
                    "max_in_flight": _max_in_flight,
                    "arrivals": _arrivals,
                    "completions": _completions,
                    "events": list(_events),
                }
            self._send_json(200, payload)
            return
        if self.path == "/api/tags":
            self._send_json(200, {"models": []})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        global _seq, _in_flight, _max_in_flight, _arrivals, _completions
        if self.path != "/api/chat":
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            req_body = json.loads(raw_body.decode("utf-8"))
        except ValueError:
            self._send_json(400, {"error": "invalid json"})
            return

        kind, content_obj = _choose_response_kind(req_body)
        arrived_at = time.time()
        with _lock:
            _seq += 1
            req_id = _seq
            _arrivals += 1
            _in_flight += 1
            if _in_flight > _max_in_flight:
                _max_in_flight = _in_flight

        try:
            time.sleep(DELAY_SECONDS)
            envelope = {
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content_obj),
                },
                "prompt_eval_count": 42,
                "eval_count": 18,
            }
            self._send_json(200, envelope)
        finally:
            completed_at = time.time()
            with _lock:
                _in_flight -= 1
                _completions += 1
                _events.append(
                    {
                        "id": req_id,
                        "kind": kind,
                        "arrived_at": round(arrived_at, 3),
                        "completed_at": round(completed_at, 3),
                        "duration_s": round(completed_at - arrived_at, 3),
                    }
                )


def main() -> int:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), MockOllamaHandler)
    print(f"mock-ollama listening on 0.0.0.0:{PORT} delay={DELAY_SECONDS}s", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
