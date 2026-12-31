# ResearchLens — Containerization & Deployment Guide

This guide covers the separate **development** (`docker-compose.yml`) and **production** (`docker-compose.prod.yml`) Docker setups. Production containers are prepared locally; cloud deployment, DNS, and TLS termination are performed outside this repository.

## 1. Development vs Production

| Aspect | Development (`docker-compose.yml`) | Production (`docker-compose.prod.yml`) |
|---|---|---|
| Backend | `core-backend/Dockerfile` (`manage.py runserver`, root, bind mount) | Same `core-backend/Dockerfile.prod` image (`gunicorn` `gthread`, non-root `app`) split into `backend-migrate` (one-shot), `backend-web`, and `backend-qa` |
| Django settings | `config.settings` (`DEBUG=True` default) | `config.settings_prod` (`DEBUG=False`, strict secret/host checks) |
| NLP service | `nlp-service/Dockerfile` (`pytest` included, bind mount) | `nlp-service/Dockerfile.prod` (`requirements-prod.txt` only, `--workers 1`, non-root `app`, `app/` only) |
| Frontend | `frontend/Dockerfile` (Vite dev server `:5173`, bind mount) | `frontend/Dockerfile.prod` (multi-stage Node 22 build → non-root Nginx `:8080`) |
| API routing | Cross-origin `http://localhost:8000/api/v1` | Same-origin `/api/v1` via Nginx reverse proxy (`backend-qa` for exact Ollama Q&A routes, `backend-web` for all other APIs) |
| Exposed host ports | `5173`, `8000`, `5433` (`8001` internal only) | `${FRONTEND_PORT:-8080}` only (`db`, `backend-web`, `backend-qa`, `nlp` internal only) |
| Volumes | `pgdata`, `nlp_model_cache`, `frontend_node_modules` | `pgdata_prod`, `nlp_model_cache_prod`, `backend_staticfiles` |

## 2. Production Build & Startup Commands

1. Copy the production env template and replace all placeholders (never commit `.env.prod`):

```bash
cp .env.prod.example .env.prod
```

2. Validate the resolved configuration:

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml config --quiet
```

3. Build production images:

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml build
```

4. Start the stack (`backend-migrate` runs once after `db` is healthy, then exits before `backend-web` and `backend-qa` start):

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d
```

To re-run migrations and static collection explicitly after an upgrade without starting duplicate workers:

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml run --rm backend-migrate
```

## 3. Environment Files & Loading

Tracked templates (safe placeholders only) vs private local files (Git-ignored, never committed):

| Tracked Template | Private File | Consumer & Loading Behavior |
|---|---|---|
| `.env.example` | `.env` (optional; not created by default) | Root `docker-compose.yml` `${VAR:-default}` interpolation only. Values under `backend.environment:` override `core-backend/.env`. |
| `core-backend/.env.example` | `core-backend/.env` | Loaded directly by Django via `python-dotenv` (`override=False`) for development backend settings (SMTP, `OPENALEX_API_KEY`, `FRONTEND_BASE_URL`, Ollama, Assistant V2). |
| `frontend/.env.example` | `frontend/.env` (optional) | Host-only Vite dev/build overrides. Vite embeds `VITE_*` variables statically at **build time**; never put secrets in them. |
| `.env.prod.example` | `.env.prod` | Passed explicitly to `docker-compose.prod.yml` via `--env-file .env.prod`. Injects **all** runtime Django/NLP variables directly (production images contain no `.env` files and no source bind mounts). |

In production, `frontend/Dockerfile.prod` receives `VITE_API_URL=/api/v1` as a Docker build `ARG` and bakes it into the static bundle at image build time — no `frontend/.env.prod` file is needed. Rebuild the `frontend` image whenever `VITE_API_URL` changes.

## 4. Required & Stage A Environment Variables

See `.env.prod.example` for the complete documented template. Mandatory variables enforced by Compose and `config.settings_prod`:

- `POSTGRES_PASSWORD` — unique strong PostgreSQL password.
- `DJANGO_SECRET_KEY` — random string, at least 32 characters (placeholders rejected when `DJANGO_DEBUG=False`).
- `DJANGO_ALLOWED_HOSTS` — explicit comma-separated hostnames (wildcards rejected when `DJANGO_DEBUG=False`; include `backend-web`, `backend-qa`, and `127.0.0.1` for Nginx proxy and container healthchecks).

Stage A availability-isolation variables (validated on startup; non-numeric, `NaN`, `Inf`, zero/negative where invalid, and out-of-range values are rejected):

| Variable | Default | Valid Range | Purpose |
|---|---:|---:|---|
| `QA_MAX_CONCURRENT` | `2` | integer `1–8` | Maximum simultaneous active Q&A requests in `backend-qa`. |
| `QA_MAX_WAITING` | `2` | integer `0–8` | Maximum queued Q&A requests waiting for an active slot. |
| `QA_QUEUE_WAIT_SECONDS` | `2.0` | float `0.5–30.0` | Maximum time a queued Q&A request waits before returning HTTP `503` + `Retry-After`. Keep below Nginx headroom when combined with the `90s` Q&A budget. |
| `QA_GUNICORN_THREADS` | `6` | `>= QA_MAX_CONCURRENT + QA_MAX_WAITING + 2` | `backend-qa` Gunicorn `gthread` threads (explicitly validated at startup when `BACKEND_SERVICE_ROLE=qa`; headroom for health checks and fast `503` rejections). |
| `BACKEND_SERVICE_ROLE` | `qa` (`backend-qa` only) | unset on `web`/`migrate`/dev | Enables the `backend-qa` single-worker and thread-headroom startup check in `config.settings_prod`. Never set on `backend-web`, `backend-migrate`, or dev `runserver`. |
| `WEB_GUNICORN_WORKERS` | `3` | initial default | `backend-web` Gunicorn worker processes (conservative for 16 GB RAM). |
| `WEB_GUNICORN_THREADS` | `4` | initial default | `backend-web` threads per worker (`3 × 4 = 12` concurrent ordinary requests). |
| `OLLAMA_CONNECT_TIMEOUT_SECONDS` | `5.0` | float `1.0–15.0` | Fast-fail TCP/TLS connect timeout for host Ollama calls. |
| `EMBEDDING_SYNC_READ_TIMEOUT_SECONDS` | `5.0` | float `1.0–30.0` | Best-effort post-commit embedding sync read timeout (nonfatal on failure). |
| `NLP_MAX_CONCURRENT_REQUESTS` | `2` | integer `1–16` | Maximum simultaneous PyTorch `model.encode()` calls in single-worker `nlp`. |
| `DB_CONN_MAX_AGE` | `0` | integer `0–600` | DB connection persistence for `backend-web`; `backend-qa` always forces `0`. |

When terminating HTTPS in front of Nginx, also configure:

- `DJANGO_CSRF_TRUSTED_ORIGINS=https://your-domain.example`
- `DJANGO_SECURE_SSL_REDIRECT=True` (only if redirecting HTTP→HTTPS at Django instead of your edge proxy)
- `DJANGO_SESSION_COOKIE_SECURE=True`
- `DJANGO_CSRF_COOKIE_SECURE=True`
- `DJANGO_SECURE_HSTS_SECONDS=31536000` (once HTTPS is verified)

## 5. Service Responsibilities, Exact Nginx Routing & Health Checks

```text
Browser ──► Nginx (:8080, server_name _)
              ├── GET /healthz                            → Nginx health ("ok")
              ├── GET /static/*                           → Django collected static files (read-only volume)
              ├── GET /*                                  → React SPA static build (fallback /index.html)
              ├── ~ ^/api/v1/assistant/(?:v2/)?(?:ask|plan)/?$ → backend-qa (:8000, 1 worker × 6 gthread)
              │                                               ├── PostgreSQL 16 + pgvector (DB_CONN_MAX_AGE=0)
              │                                               ├── FastAPI NLP (:8001, query vectors)
              │                                               └── Ollama (host.docker.internal:11434)
              └── /api/* (all other APIs + /api/v1/health/)    → backend-web (:8000, 3 workers × 4 gthread)
                                                              ├── PostgreSQL 16 + pgvector
                                                              ├── FastAPI NLP (:8001, search/topics/sync)
                                                              └── External metadata APIs (Crossref/OpenAlex/ORCID)
```

Exact routes forwarded to `backend-qa` (with or without trailing slash; never a broad `/api/v1/assistant/` prefix):

- `/api/v1/assistant/plan/` (`publications.assistant_views.AssistantPlanView` — acquires Q&A slot only when `QUERY_PLANNER_LLM_FALLBACK_ENABLED=True` triggers Ollama)
- `/api/v1/assistant/ask/` (`publications.assistant_views.AssistantAskView`)
- `/api/v1/assistant/v2/plan/` (`assistant.views.AssistantV2PlanView`)
- `/api/v1/assistant/v2/ask/` (`assistant.views.AssistantV2AskView`)

All other endpoints (auth, departments, faculty, publications CRUD, analytics, CSV exports, discovery/enrichment, vector/hybrid search, `extract-topics`, and `/api/v1/health/`) route exclusively to `backend-web`.

Health checks:

- **Frontend / Nginx:** `GET /healthz` → HTTP `200 ok`
- **Backend (`backend-web` and `backend-qa`):** `GET /api/v1/health/` → checks **only** PostgreSQL connectivity (`"status": "ok" | "degraded"`). Never depends on Ollama or NLP availability.
- **NLP (internal only):** `async def` `GET /health/` (process liveness) and `GET /health/ready/` (model readiness, `503` until loaded), running directly on the Uvicorn event loop so saturation of inference worker threads cannot stall probes.

## 6. Concurrency Enforcement & Migration Ownership

- **Why `backend-qa` uses exactly 1 worker process:** Q&A admission control is process-local and thread-safe (`threading.Condition` tracking active and waiting counts with idempotent single-release slot leases). Running `--workers 1 --worker-class gthread` guarantees the configured `QA_MAX_CONCURRENT` and `QA_MAX_WAITING` limits hold across the entire `backend-qa` service without introducing Redis or external coordinators. On `backend-qa` (`BACKEND_SERVICE_ROLE=qa`), `config.settings_prod` validates `QA_GUNICORN_THREADS >= QA_MAX_CONCURRENT + QA_MAX_WAITING + 2` and rejects worker overrides (`QA_GUNICORN_WORKERS`, `WEB_CONCURRENCY`, or `GUNICORN_CMD_ARGS` `-w`/`--workers` != `1`) before Gunicorn serves traffic.
- **Global Nginx Q&A connection limit:** `frontend/nginx.conf` declares `limit_conn_zone $server_name zone=qa_global_conn:10m;` in the `http` context (using `$server_name`, **not** `$binary_remote_addr`, so NAT-shared lab clients are neither unfairly blocked per-IP nor able to bypass aggregate capacity across multiple IPs) and applies `limit_conn qa_global_conn 5;` **only** to the exact four Q&A routes (`/api/v1/assistant/(v2/)?(ask|plan)/?`), never to `/api/v1/health/`, `/api/v1/faculty/`, `/api/v1/publications/`, or other routes. With defaults `QA_MAX_CONCURRENT=2`, `QA_MAX_WAITING=2`, and `QA_GUNICORN_THREADS=6`: `5` allows 2 active + 2 waiting + 1 request to reach Django's structured `503`, while reserving 1 thread for direct Docker container healthchecks (which hit `backend-qa:8000` bypassing Nginx). Because `nginxinc/nginx-unprivileged` does not expand arbitrary env vars in static `nginx.conf`, update `limit_conn qa_global_conn` manually whenever `QA_MAX_CONCURRENT + QA_MAX_WAITING` changes. Note that `limit_conn` counts active Nginx request-processing connections (depending on HTTP protocol and connection behavior), so treat `5` as a coarse edge cap rather than an exact application-request counter.
- **Request ordering:** DRF authentication, permissions, throttles, and payload validation run **before** acquiring a Q&A slot, so unauthenticated or malformed requests never consume LLM capacity.
- **Overload responses:** When Nginx rejects excess Q&A connections, `@qa_overloaded` returns JSON HTTP `429` with `Retry-After: 2` and `error_code: "qa_edge_overloaded"` (distinct from Django `503` `"qa_overloaded"` and DRF throttle `429`). When Django admission is full (or queue wait expires), Django returns JSON HTTP `503` with `Retry-After` and no stack traces, prompts, or hostnames. Nginx sets `proxy_next_upstream off` (no retries of non-idempotent POSTs) and keeps `proxy_intercept_errors off` so Django's structured `503` and DRF `429` bodies pass through intact; Nginx-originated `502`/`503`/`504` responses use `@qa_unavailable` / `@api_unavailable` JSON handlers with `Retry-After: 3`.
- **NLP concurrency & cancellation safety:** `nlp-service` runs Uvicorn with `--workers 1`. `/nlp/embeddings/generate/` is a synchronous `def` endpoint executed in Starlette's worker threadpool. It acquires a `threading.BoundedSemaphore` non-blockingly (`503` + `Retry-After: 1` immediately when full) and releases its idempotent permit in a synchronous `finally` block **inside the worker thread**, so client disconnects or coroutine cancellation never free a slot while PyTorch `model.encode()` is still running.
- **Migration & collectstatic ownership:** `backend-migrate` is the sole container running `migrate --noinput` and `collectstatic --noinput` (with `restart: "no"`). Both `backend-web` and `backend-qa` wait for `backend-migrate` (`service_completed_successfully`). `backend-web` mounts `backend_staticfiles` read-only (`:ro`), and `backend-qa` does not mount it at all.
- **DB connection hygiene:** `backend-qa` enforces `DB_CONN_MAX_AGE=0`, and Q&A Ollama callers close idle non-atomic DB connections immediately before blocking on Ollama HTTP calls.

## 7. Timeout Hierarchy

| Layer | Connect | Read / Budget | Rationale |
|---|---:|---:|---|
| Ollama (v1 planner fallback) | `5s` (`OLLAMA_CONNECT_TIMEOUT_SECONDS`) | `5s` | Fast-fail dead Ollama; bounded fallback. |
| Ollama (v2 planner / v2 answer) | `5s` | `25s` | Inner call completes before `90s` request budget. |
| Ollama (v1 answer) | `5s` | `60s` | Fits inside Django/Nginx timeouts. |
| Django Q&A overall budget | — | `90s` (`OVERALL_REQUEST_TIMEOUT_S`) | Allows bounded retries/synthesis within outer limits. |
| Nginx Q&A proxy (`backend-qa`) | `5s` | `105s` | Exceeds `90s` + default `2s` queue wait; stays below Gunicorn `120s`. |
| `backend-qa` Gunicorn worker | — | `120s` | Prevents worker kills before Django/Nginx finish responding. |
| Nginx ordinary API (`backend-web`) | `5s` | `110s` | Protects bulk imports/discovery while staying below Gunicorn `120s`. |
| `backend-web` Gunicorn worker | — | `120s` | Safe headroom above Nginx `110s` read timeout. |
| Post-commit `embedding_sync` | `3s` | `5s` (`EMBEDDING_SYNC_READ_TIMEOUT_SECONDS`) | Nonfatal, logged; prevents NLP outages from stalling CRUD. |
| Search query embeddings | `2s` | `5s` | Degrades hybrid search cleanly to lexical results. |
| Batch `backfill_embeddings` | `3s` | `30s` | Explicit CLI batch command keeps longer tolerance. |
| `nlp_client` (`author-match`, `extract-topics`) | `2s` | `3s` | Optional advisory calls degrade quickly. |
| External APIs (Crossref, OpenAlex, ORCID) | `3s` | `8s` | Fast-fail unreachable hosts during onboarding/enrichment. |

Note: If you raise `QA_QUEUE_WAIT_SECONDS` substantially above `2.0s` (e.g., toward `30s`), raise Nginx `proxy_read_timeout` and `backend-qa` Gunicorn `--timeout` proportionally so `QA_QUEUE_WAIT_SECONDS + 90s < proxy_read_timeout < gunicorn_timeout`.

## 8. Diagnosing Ollama & NLP Outages + Linux Host Connectivity

Ollama runs on the Docker host (not inside Docker Compose). Only `backend-qa` configures `extra_hosts: ["host.docker.internal:host-gateway"]` for Linux compatibility; keep port `11434` bound/firewalled so it is not accessible directly from the department LAN.

Quick diagnostics:

```bash
# Check container states and healthchecks
docker compose --env-file .env.prod -f docker-compose.prod.yml ps

# Inspect backend-qa / NLP logs for timeouts or 503 overload spikes
docker compose --env-file .env.prod -f docker-compose.prod.yml logs --tail=50 backend-qa nlp

# Test host Ollama reachability from backend-qa only
docker compose --env-file .env.prod -f docker-compose.prod.yml exec backend-qa python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:11434/api/tags', timeout=3).status)"

# Test internal NLP liveness and model readiness
docker compose --env-file .env.prod -f docker-compose.prod.yml exec nlp python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8001/health/ready/', timeout=3).read().decode())"
```

## 9. Repeatable Stage A Load-Test Procedure

Use `scripts/load_test_stage_a.py` (explicit `--base-url` required; read-only against portal endpoints; Q&A/NLP POSTs require explicit opt-in flags). Run `docker stats` in a second terminal to capture CPU and RAM during each scenario:

```bash
# Scenario A: ordinary read-only API traffic only
python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario A

# Scenario B/C/D: ordinary traffic + 1 / 2 / burst Q&A requests
python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario B --allow-qa-posts
python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario C --allow-qa-posts
python scripts/load_test_stage_a.py --base-url http://localhost:8080 --scenario D --qa-requests 6 --allow-qa-posts

# Scenario E: NLP concurrency saturation against an internal or test NLP URL
python scripts/load_test_stage_a.py --base-url http://localhost:8080 --nlp-url http://127.0.0.1:8001 --scenario E --nlp-requests 6 --allow-nlp-posts
```

The script reports request count, status distribution, `429`/`503` rejection count, p50/p95/max latency, and connection/timeout errors. Do **not** treat unit tests or small local probes as proof of 400-user capacity; benchmark on the actual department Linux PC (16 GB RAM, CPU-only unless GPU confirmed) before finalizing worker counts.

For deterministic end-to-end saturation verification with a delayed mock Ollama upstream in an isolated Compose project (`rlstagea_sat`, never touching `researchlens_*` or `rlprod_*` volumes):

```bash
python scripts/test_stage_a_saturation.py
```

## 10. Security & Static/Media Notes

- **No paper/file uploads:** ResearchLens stores metadata and external links only; no `MEDIA_ROOT` volume is required.
- **Static files:** Collected once by `backend-migrate` into `STATIC_ROOT=/app/staticfiles`, mounted read-only by `backend-web` and Nginx (`/var/www/static/`).
- **Non-root containers:** `backend-migrate`/`backend-web`/`backend-qa` (`uid 10001`), `nlp` (`uid 10001`), and `frontend` (`nginxinc/nginx-unprivileged`, `uid 101`) all run as non-root users.
- **No secrets in image layers:** `VITE_API_URL=/api/v1` is a public relative path; all credentials are runtime environment variables only.
- **Never run `docker compose down -v`** against an environment holding data you want to keep.
- **Backups, restore drills, systemd scheduling & log rotation:** See [BACKUP_AND_RECOVERY.md](./BACKUP_AND_RECOVERY.md).
