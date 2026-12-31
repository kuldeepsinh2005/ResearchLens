#!/usr/bin/env python3
"""Isolated end-to-end Stage A saturation integration test (`rlstagea_sat`).

Exercises the full path:
  Nginx -> backend-qa -> admission.py -> ollama_client.py -> delayed mock-ollama

Safety guarantees:
- Uses dedicated Compose project `rlstagea_sat` with isolated volumes and network.
- Never touches `researchlens_*` or `rlprod_*` volumes or host Ollama port 11434.
- Always executes `docker compose -p rlstagea_sat down -v` in `finally:`.
- Uses only Python standard library modules.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT = "rlstagea_sat"
FRONTEND_PORT = 18080
BASE_URL = f"http://127.0.0.1:{FRONTEND_PORT}"

_ADMISSION_RE = re.compile(
    r"qa_admission event=(\S+) active=(\d+) waiting=(\d+) max_concurrent=(\d+) max_waiting=(\d+)"
)


def _run(cmd: list[str], *, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _http_call(
    method: str,
    url: str,
    payload: dict | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
) -> dict[str, object]:
    hdrs = {"Accept": "application/json", **(headers or {})}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            return {
                "status": int(resp.status),
                "headers": {k.lower(): v for k, v in resp.headers.items()},
                "body": raw,
                "ms": elapsed,
            }
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "status": int(exc.code),
            "headers": {k.lower(): v for k, v in exc.headers.items()},
            "body": raw,
            "ms": elapsed,
        }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _http_call_no_redirect(method: str, url: str, payload: dict, *, timeout: float = 10.0) -> dict[str, object]:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method=method,
    )
    started = time.perf_counter()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return {"status": int(resp.status), "headers": {k.lower(): v for k, v in resp.headers.items()}, "ms": round((time.perf_counter() - started) * 1000.0, 2)}
    except urllib.error.HTTPError as exc:
        return {"status": int(exc.code), "headers": {k.lower(): v for k, v in exc.headers.items()}, "ms": round((time.perf_counter() - started) * 1000.0, 2)}


def _parse_json_safe(raw: str) -> dict[str, object] | None:
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def _compose_cmd(env_path: Path, override_path: Path, *args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "-p",
        PROJECT,
        "--env-file",
        str(env_path),
        "-f",
        str(REPO_ROOT / "docker-compose.prod.yml"),
        "-f",
        str(override_path),
        *args,
    ]


def _get_mock_stats(env_path: Path, override_path: Path) -> dict[str, object]:
    proc = _run(
        _compose_cmd(
            env_path,
            override_path,
            "exec",
            "-T",
            "mock-ollama",
            "python",
            "-c",
            "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:11434/__mock_stats', timeout=3).read().decode())",
        ),
        timeout=15,
    )
    return json.loads(proc.stdout.strip())


def _get_admission_log_events(env_path: Path, override_path: Path) -> list[tuple[str, int, int]]:
    proc = _run(_compose_cmd(env_path, override_path, "logs", "--no-color", "backend-qa"), timeout=15)
    events: list[tuple[str, int, int]] = []
    for line in proc.stdout.splitlines() + proc.stderr.splitlines():
        m = _ADMISSION_RE.search(line)
        if m:
            events.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return events


def _probe_qa_health_direct(env_path: Path, override_path: Path) -> tuple[int, str]:
    proc = _run(
        _compose_cmd(
            env_path,
            override_path,
            "exec",
            "-T",
            "backend-qa",
            "python",
            "-c",
            "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/', timeout=3); print(r.status, r.read().decode())",
        ),
        timeout=15,
    )
    line = proc.stdout.strip()
    code_str, body = line.split(" ", 1)
    return int(code_str), body


def _get_container_health_status(env_path: Path, override_path: Path, service: str) -> str:
    cid = _run(_compose_cmd(env_path, override_path, "ps", "-q", service), timeout=15).stdout.strip()
    status = _run(
        ["docker", "inspect", "--format", "{{.State.Health.Status}}", cid],
        timeout=15,
    ).stdout.strip()
    return status


def _check_qa_startup_rejection() -> None:
    """Verify real container startup fails before serving on invalid threads or worker override."""
    bad_cases = [
        ("threads_too_low", ["-e", "QA_MAX_CONCURRENT=3", "-e", "QA_MAX_WAITING=2", "-e", "QA_GUNICORN_THREADS=6"]),
        ("web_concurrency_2", ["-e", "WEB_CONCURRENCY=2"]),
    ]
    for label, extra_env in bad_cases:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-e",
                "DJANGO_SETTINGS_MODULE=config.settings_prod",
                "-e",
                "BACKEND_SERVICE_ROLE=qa",
                "-e",
                "DJANGO_SECRET_KEY=sat-only-secret-key-at-least-50-characters-long-12345",
                "-e",
                "DJANGO_DEBUG=False",
                "-e",
                "DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,backend-qa",
                "-e",
                "POSTGRES_PASSWORD=sat-only-not-real-password-12345",
                *extra_env,
                "researchlens-backend:prod",
                "python",
                "-c",
                "import config.wsgi",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode != 0, f"Expected startup failure for {label}"
        assert "ImproperlyConfigured" in proc.stderr, f"Missing ImproperlyConfigured for {label}: {proc.stderr}"
        print(f"STARTUP_REJECTION_OK {label}: {proc.stderr.strip().splitlines()[-1]}")


def main() -> int:
    mock_script = str((REPO_ROOT / "scripts" / "mock_ollama_server.py").resolve()).replace("\\", "/")
    with tempfile.TemporaryDirectory(prefix="rlstagea_sat_") as tmpdir:
        tmp = Path(tmpdir)
        env_path = tmp / ".env.sat"
        override_path = tmp / "docker-compose.sat.yml"

        env_path.write_text(
            "\n".join(
                [
                    "POSTGRES_DB=researchlens_sat",
                    "POSTGRES_USER=rl_sat",
                    "POSTGRES_PASSWORD=sat-only-not-real-password-12345",
                    "DJANGO_SECRET_KEY=sat-only-django-secret-key-at-least-50-characters-long-12345",
                    "DJANGO_DEBUG=False",
                    "DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,backend-web,backend-qa",
                    f"DJANGO_CSRF_TRUSTED_ORIGINS={BASE_URL}",
                    "CORS_ALLOWED_ORIGINS=",
                    "OLLAMA_BASE_URL=http://mock-ollama:11434",
                    "ASSISTANT_V2_PLANNER_MODE=query_spec",
                    "ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS=25.0",
                    "ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS=25.0",
                    "OLLAMA_CONNECT_TIMEOUT_SECONDS=5.0",
                    "QA_MAX_CONCURRENT=2",
                    "QA_MAX_WAITING=2",
                    "QA_QUEUE_WAIT_SECONDS=2.0",
                    "QA_GUNICORN_THREADS=6",
                    "WEB_GUNICORN_WORKERS=3",
                    "WEB_GUNICORN_THREADS=4",
                    "ASSISTANT_ASK_THROTTLE_RATE=1000/min",
                    "ASSISTANT_V2_PLAN_THROTTLE_RATE=1000/min",
                    "ASSISTANT_V2_ASK_THROTTLE_RATE=1000/min",
                    "EMBEDDING_LOAD_ON_STARTUP=false",
                    "NLP_MAX_CONCURRENT_REQUESTS=2",
                    f"FRONTEND_PORT={FRONTEND_PORT}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        override_path.write_text(
            f"""services:
  mock-ollama:
    image: python:3.11-slim
    restart: "no"
    environment:
      MOCK_DELAY_SECONDS: "4.0"
      MOCK_PORT: "11434"
    volumes:
      - "{mock_script}:/app/mock_ollama_server.py:ro"
    command: ["python", "/app/mock_ollama_server.py"]
    networks:
      - internal
  backend-qa:
    depends_on:
      mock-ollama:
        condition: service_started
""",
            encoding="utf-8",
        )

        try:
            print("=== Building isolated images (backend-qa/web/migrate, frontend) ===")
            _run(_compose_cmd(env_path, override_path, "build", "backend-web", "frontend"), timeout=240)
            _check_qa_startup_rejection()

            print("=== Starting isolated rlstagea_sat stack ===")
            _run(
                _compose_cmd(
                    env_path,
                    override_path,
                    "up",
                    "-d",
                    "db",
                    "nlp",
                    "mock-ollama",
                    "backend-migrate",
                    "backend-web",
                    "backend-qa",
                    "frontend",
                ),
                timeout=180,
            )

            # Wait explicitly for backend-web, backend-qa, and frontend to report healthy.
            deadline = time.monotonic() + 90.0
            while True:
                statuses = {
                    svc: _get_container_health_status(env_path, override_path, svc)
                    for svc in ("backend-web", "backend-qa", "frontend")
                }
                if all(v == "healthy" for v in statuses.values()):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Timed out waiting for healthy stack: {statuses}")
                time.sleep(1.0)
            print("STACK_HEALTHY:", statuses)

            # Seed minimal valid public records inside isolated DB.
            seed_code = (
                "from departments.models import Department; "
                "from accounts.models import User, UserRole; "
                "from faculty.models import FacultyProfile; "
                "from publications.models import Publication, PublicationAuthor, ApprovalStatus, MetadataSource; "
                "d, _ = Department.objects.get_or_create(code='CE', defaults={'name':'Computer Engineering','is_active':True}); "
                "u, created = User.objects.get_or_create(email='sat.fac@ddu.ac.in', defaults={'role':UserRole.FACULTY,'is_active':True}); "
                "u.set_password('SatOnlyPass123!'); u.save(); "
                "f, _ = FacultyProfile.objects.get_or_create(user=u, defaults={'department':d,'full_name':'Sat Faculty','designation':'Professor','is_active':True}); "
                "p, _ = Publication.objects.get_or_create(title='Saturation Test Paper', defaults={'publication_year':2025,'venue_name':'SatConf','metadata_source':MetadataSource.MANUAL}); "
                "PublicationAuthor.objects.get_or_create(publication=p, faculty=f, defaults={'author_name':'Sat Faculty','author_position':1,'approval_status':ApprovalStatus.APPROVED}); "
                "print('SEED_OK')"
            )
            seed_out = _run(
                _compose_cmd(env_path, override_path, "exec", "-T", "backend-web", "python", "manage.py", "shell", "-c", seed_code),
                timeout=30,
            )
            assert "SEED_OK" in seed_out.stdout

            qa_url = f"{BASE_URL}/api/v1/assistant/v2/ask/"
            qa_payload = {"question": "How many publications exist?"}
            results: dict[str, dict[str, object]] = {}

            with ThreadPoolExecutor(max_workers=14) as pool:
                # Step 1: Fire R1 and R2 and wait deterministically until BOTH are pending in mock-ollama.
                t0 = time.monotonic()
                f_r1 = pool.submit(_http_call, "POST", qa_url, qa_payload, timeout=45.0)
                f_r2 = pool.submit(_http_call, "POST", qa_url, qa_payload, timeout=45.0)

                deadline_active = time.monotonic() + 15.0
                while True:
                    stats = _get_mock_stats(env_path, override_path)
                    if stats["in_flight"] == 2 and stats["arrivals"] >= 2:
                        break
                    if time.monotonic() > deadline_active:
                        raise RuntimeError(f"R1/R2 did not reach mock-ollama simultaneously: {stats}")
                    time.sleep(0.1)
                print(f"ACTIVE_CONFIRMED at +{round(time.monotonic()-t0,2)}s: {stats}")

                # Step 2: Fire R3 and R4 and wait deterministically until backend-qa logs waiting=2.
                f_r3 = pool.submit(_http_call, "POST", qa_url, qa_payload, timeout=45.0)
                f_r4 = pool.submit(_http_call, "POST", qa_url, qa_payload, timeout=45.0)

                deadline_wait = time.monotonic() + 10.0
                while True:
                    events = _get_admission_log_events(env_path, override_path)
                    if any(ev == "queued" and w == 2 for ev, _a, w in events):
                        break
                    if time.monotonic() > deadline_wait:
                        raise RuntimeError(f"R3/R4 did not fill waiting queue: {events}")
                    time.sleep(0.1)
                print(f"WAITING_CONFIRMED at +{round(time.monotonic()-t0,2)}s: events={events}")

                # Step 3: While active=2 and waiting=2 are ALL occupied:
                #   - Probe backend-qa direct healthcheck + Docker health status
                #   - Probe ordinary APIs through Nginx
                #   - Fire overflow burst R5-R8 simultaneously via Barrier(4)
                barrier = threading.Barrier(4, timeout=5.0)

                def _burst_call():
                    barrier.wait()
                    return _http_call("POST", qa_url, qa_payload, timeout=20.0)

                f_ord_health = pool.submit(_http_call, "GET", f"{BASE_URL}/api/v1/health/", timeout=10.0)
                f_ord_fac = pool.submit(_http_call, "GET", f"{BASE_URL}/api/v1/faculty/", timeout=10.0)
                f_ord_pub = pool.submit(_http_call, "GET", f"{BASE_URL}/api/v1/publications/", timeout=10.0)
                f_qa_health_direct = pool.submit(_probe_qa_health_direct, env_path, override_path)
                f_qa_health_docker = pool.submit(_get_container_health_status, env_path, override_path, "backend-qa")

                burst_futures = {f"R{i}": pool.submit(_burst_call) for i in (5, 6, 7, 8)}

                for label, fut in burst_futures.items():
                    results[label] = fut.result()

                ord_results = {
                    "/api/v1/health/": f_ord_health.result(),
                    "/api/v1/faculty/": f_ord_fac.result(),
                    "/api/v1/publications/": f_ord_pub.result(),
                }
                qa_direct_status, qa_direct_body = f_qa_health_direct.result()
                qa_docker_health = f_qa_health_docker.result()

                results["R1"] = f_r1.result()
                results["R2"] = f_r2.result()
                results["R3"] = f_r3.result()
                results["R4"] = f_r4.result()

            # Step 4: Inspect mock stats and admission log peaks.
            final_mock = _get_mock_stats(env_path, override_path)
            all_events = _get_admission_log_events(env_path, override_path)
            max_active = max((a for _ev, a, _w in all_events), default=-1)
            max_waiting = max((w for _ev, _a, w in all_events), default=-1)
            last_event = all_events[-1] if all_events else ("none", -1, -1)

            # Verify no HTML/traceback in any Q&A response and inspect error codes.
            print("\n=== Q&A REQUEST RESULTS ===")
            django_503_count = 0
            nginx_429_count = 0
            for key in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"):
                res = results[key]
                body_str = str(res["body"])
                assert "<html" not in body_str.lower(), f"HTML returned for {key}: {body_str[:200]}"
                assert "traceback" not in body_str.lower(), f"Traceback returned for {key}: {body_str[:200]}"
                parsed = _parse_json_safe(body_str)
                assert parsed is not None, f"Non-JSON returned for {key}: {body_str[:200]}"
                err_code = parsed.get("error_code")
                retry_after = res["headers"].get("retry-after")
                if res["status"] == 503:
                    assert err_code == "qa_overloaded", f"Unexpected 503 code for {key}: {parsed}"
                    assert retry_after, f"Missing Retry-After on 503 for {key}"
                    django_503_count += 1
                elif res["status"] == 429:
                    assert err_code == "qa_edge_overloaded", f"Unexpected 429 code for {key}: {parsed}"
                    assert retry_after, f"Missing Retry-After on 429 for {key}"
                    assert "application/json" in res["headers"].get("content-type", "")
                    nginx_429_count += 1
                print(
                    f"  {key}: status={res['status']} error_code={err_code} "
                    f"retry_after={retry_after} ms={res['ms']}"
                )

            # Verify active R1/R2 succeeded with verified count answer.
            for key in ("R1", "R2"):
                assert results[key]["status"] == 200, f"{key} failed: {results[key]}"
                data = _parse_json_safe(str(results[key]["body"]))
                assert data and data.get("status") == "ok", f"{key} body unexpected: {data}"
            # Verify waiting R3/R4 got controlled 503 (since mock delays 4s > 2s queue wait).
            for key in ("R3", "R4"):
                assert results[key]["status"] == 503, f"{key} expected 503 timeout: {results[key]}"
            # Verify overflow burst produced both Django 503 and Nginx 429 (or log honestly).
            assert django_503_count >= 3, f"Expected >=3 Django 503s (R3, R4, + burst), got {django_503_count}"
            assert max_active == 2, f"Expected max_active==2, got {max_active}"
            assert max_waiting == 2, f"Expected max_waiting==2, got {max_waiting}"
            assert last_event[1] == 0 and last_event[2] == 0, f"Counters leaked: {last_event}"

            print("\n=== ORDINARY API RESULTS DURING SATURATION ===")
            for path, res in ord_results.items():
                assert res["status"] == 200, f"Ordinary API {path} failed: {res}"
                print(f"  {path}: status={res['status']} ms={res['ms']}")

            print("\n=== BACKEND-QA HEALTH DURING SATURATION ===")
            print(f"  direct_probe: status={qa_direct_status} body={qa_direct_body}")
            print(f"  docker_health_status: {qa_docker_health}")
            assert qa_direct_status == 200
            assert qa_docker_health == "healthy"

            # Verify Authorization + proxy header forwarding works and ordinary API is outside limit_conn.
            print("\n=== RECOVERY CHECK (R9) ===")
            r9 = _http_call("POST", qa_url, qa_payload, timeout=45.0)
            r9_body = _parse_json_safe(str(r9["body"]))
            assert r9["status"] == 200 and r9_body and r9_body.get("status") == "ok", f"Recovery R9 failed: {r9}"
            print(f"  R9: status={r9['status']} ms={r9['ms']} answer={r9_body.get('answer')!r}")

            # Verify Authorization header forwarding through Nginx to backend-qa (invalid JWT -> 401).
            r_auth = _http_call(
                "POST",
                qa_url,
                qa_payload,
                headers={"Authorization": "Bearer invalid.jwt.token"},
                timeout=10.0,
            )
            assert r_auth["status"] == 401, f"Authorization header not forwarded to backend-qa: {r_auth}"
            print(f"  AUTH_HEADER_FORWARD: status={r_auth['status']} ms={r_auth['ms']}")

            # Verify no-trailing-slash path hits Q&A location directly and returns APPEND_SLASH 301
            # to the trailing-slash Q&A path (also covered by limit_conn — no bypass).
            r_noslash = _http_call_no_redirect("POST", f"{BASE_URL}/api/v1/assistant/v2/ask", qa_payload)
            assert r_noslash["status"] == 301, f"No-slash variant expected 301: {r_noslash}"
            loc = r_noslash["headers"].get("location", "")
            assert loc.endswith("/api/v1/assistant/v2/ask/"), f"Unexpected redirect location: {loc}"
            print(f"  NO_SLASH: status={r_noslash['status']} location={loc} ms={r_noslash['ms']}")

            # Verify mock saw ONLY R1, R2, and R9 (never R3-R8, invalid auth, or no-slash!).
            # Each full v2/ask query_spec call hits /api/chat twice (planner + synthesizer).
            final_mock = _get_mock_stats(env_path, override_path)
            post_events = _get_admission_log_events(env_path, override_path)
            post_last = post_events[-1] if post_events else ("none", -1, -1)
            print("\n=== SUMMARY ===")
            print(f"  max_observed_active:  {max_active}")
            print(f"  max_observed_waiting: {max_waiting}")
            print(f"  last_admission_event: {last_event}")
            print(f"  post_recovery_event:  {post_last}")
            print(f"  django_503_count:     {django_503_count}")
            print(f"  nginx_429_count:      {nginx_429_count}")
            print(f"  mock_max_in_flight:   {final_mock['max_in_flight']}")
            print(f"  mock_arrivals:        {final_mock['arrivals']}")
            print(f"  mock_completions:     {final_mock['completions']}")
            print(f"  mock_events:          {json.dumps(final_mock['events'])}")
            assert post_last[1] == 0 and post_last[2] == 0, f"Post-recovery counters leaked: {post_last}"
            assert final_mock["max_in_flight"] == 2
            assert final_mock["arrivals"] == final_mock["completions"]
            assert final_mock["arrivals"] == 6  # (R1, R2, R9) x 2 calls each
            return 0
        finally:
            print("=== Tearing down isolated rlstagea_sat stack ===")
            subprocess.run(
                _compose_cmd(env_path, override_path, "down", "-v"),
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )


if __name__ == "__main__":
    raise SystemExit(main())
