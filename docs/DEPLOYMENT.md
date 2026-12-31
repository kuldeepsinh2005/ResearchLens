# ResearchLens — Containerization & Deployment Guide

This guide covers the separate **development** (`docker-compose.yml`), **base HTTP production** (`docker-compose.prod.yml`), and **LAN TLS production overlay** (`docker-compose.prod.yml` + `docker-compose.tls.yml`) Docker setups for a private department LAN (not public internet exposure).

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

The base `docker-compose.prod.yml` intentionally remains usable over HTTP without TLS certificates so isolated verification and maintenance tooling (`scripts/test_stage_a_saturation.py`, `scripts/backup.sh`, `scripts/restore_drill.sh`) continue working unchanged. **Actual department LAN deployment should use the TLS overlay (`docker-compose.tls.yml`).**

1. Copy the production env template and replace all placeholders (never commit `.env.prod`):

```bash
cp .env.prod.example .env.prod
```

2. Run the read-only preflight check before deploying (add `--tls` for LAN HTTPS and `--check-ollama` when verifying host Ollama models; never pulls models). On bare-metal Linux, `--check-ollama` defaults to `http://127.0.0.1:11434` (override via `--ollama-url URL`) without altering container-side `OLLAMA_BASE_URL`:

```bash
./scripts/preflight_check.sh --env-file .env.prod --tls
./scripts/preflight_check.sh --env-file .env.prod --tls --check-ollama --ollama-url http://127.0.0.1:11434
```

3. Validate the resolved configuration:

```bash
# Base HTTP production config (for isolated testing / maintenance)
docker compose --env-file .env.prod -f docker-compose.prod.yml config --quiet

# LAN TLS production config (recommended department deployment)
docker compose --env-file .env.prod -f docker-compose.prod.yml -f docker-compose.tls.yml config --quiet
```

4. Build production images:

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml build
```

5. Start the stack (`backend-migrate` runs once after `db` is healthy, then exits before `backend-web` and `backend-qa` start):

```bash
# Base HTTP mode (testing/maintenance only)
docker compose -p rlprod --env-file .env.prod -f docker-compose.prod.yml up -d

# LAN TLS mode (department deployment; fails immediately if cert/key files are missing)
docker compose -p rlprod --env-file .env.prod \
  -f docker-compose.prod.yml \
  -f docker-compose.tls.yml \
  up -d
```

To re-run migrations and static collection explicitly after an upgrade without starting duplicate workers:

```bash
docker compose -p rlprod --env-file .env.prod -f docker-compose.prod.yml run --rm backend-migrate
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

- `POSTGRES_PASSWORD` — unique strong PostgreSQL password (`>= 16` chars; exact weak/placeholder values rejected in production).
- `DJANGO_SECRET_KEY` — random string, at least 32 characters (placeholders rejected when `DJANGO_DEBUG=False`).
- `DJANGO_ALLOWED_HOSTS` — explicit comma-separated hostnames (wildcards rejected when `DJANGO_DEBUG=False`; include `backend-web`, `backend-qa`, `127.0.0.1`, and the LAN hostname/IP).
- `OLLAMA_ANSWER_MODEL` and `QUERY_PLANNER_OLLAMA_MODEL` — explicit non-empty model tags (never queried over the network during Django startup).
- `EMAIL_PORT` (`1–65535`), `PASSWORD_RESET_TIMEOUT` (`60–86400`), `JWT_ACCESS_TOKEN_MINUTES` (`1–1440`), `JWT_REFRESH_TOKEN_DAYS` (`1–90`), `EMBEDDING_DIMENSIONS` (`1–4096`), `PUBLICATION_VECTOR_MIN_SIMILARITY` / `FACULTY_VECTOR_MIN_SIMILARITY` (`0.0–1.0`), `OLLAMA_ANSWER_TIMEOUT_SECONDS` (`1.0–300.0`), `QUERY_PLANNER_TIMEOUT_SECONDS` / `ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS` / `ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS` (`1.0–120.0`), `OLLAMA_BASE_URL` / `NLP_SERVICE_URL` (valid `http://` or `https://` URLs), `DJANGO_NUM_PROXIES` (`0–5`, default `1`), and `DJANGO_SECURE_HSTS_SECONDS` (`0–63072000`, default `0`) are all strictly validated (`NaN`, `Inf`, malformed values, and out-of-range values raise `ImproperlyConfigured` without printing secret values).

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

When deploying on the department LAN with `docker-compose.tls.yml`, configure:

- `TLS_CERT_FILE=/etc/researchlens/tls/server.crt`
- `TLS_KEY_FILE=/etc/researchlens/tls/server.key`
- `FRONTEND_HTTP_PORT=80` and `FRONTEND_HTTPS_PORT=443` (mapped to non-root Nginx container ports `8080` and `8443`)
- `DJANGO_ALLOWED_HOSTS=localhost,127.0.0.1,backend-web,backend-qa,researchlens.ddu.lan,192.168.x.x`
- `DJANGO_CSRF_TRUSTED_ORIGINS=https://researchlens.ddu.lan` (HTTPS origins are required when `DJANGO_SECURE_SSL_REDIRECT=True`; add `https://192.168.x.x` if IP access is supported)
- `CORS_ALLOWED_ORIGINS=` (leave empty for same-origin `/api/v1/` Nginx routing; set explicit HTTPS origins only if cross-origin access is required)
- `DJANGO_NUM_PROXIES=1` and `DJANGO_USE_X_FORWARDED_PROTO=True` (direct LAN Nginx edge proxy; set `0` if bypassing a reverse proxy)
- `DJANGO_SECURE_SSL_REDIRECT=True` (`SECURE_REDIRECT_EXEMPT = [r"^api/v1/health/?$"]` keeps internal HTTP healthchecks returning `200`)
- `DJANGO_SESSION_COOKIE_SECURE=True` and `DJANGO_CSRF_COOKIE_SECURE=True`
- `DJANGO_SECURE_HSTS_SECONDS=0` (keep disabled until internal CA trust is verified on all lab PCs; never enable `DJANGO_SECURE_HSTS_PRELOAD=True` or `includeSubDomains` for private LAN domains)

`docker-compose.tls.yml` also sets `:-True` defaults on `backend-web` and `backend-qa` for `DJANGO_SECURE_SSL_REDIRECT`, `DJANGO_SESSION_COOKIE_SECURE`, and `DJANGO_CSRF_COOKIE_SECURE`, and fails startup immediately if `TLS_CERT_FILE` or `TLS_KEY_FILE` is missing (`bind.create_host_path: false`).

## 5. LAN TLS Certificates, Internal CA, Trust & Renewal

Browser access URL on the department LAN: `https://researchlens.ddu.lan` (or `https://<LAN-IP>` if included in the certificate IP SAN and `DJANGO_ALLOWED_HOSTS`). Never place certificates or private keys inside Git, Docker image layers, or `BACKUP_DIR`, and never mount private keys into Django, NLP, or migration containers.

### 5.1 Create an Internal CA and SAN Server Certificate

Modern browsers reject CN-only certificates; include **both** a DNS SAN (and IP SAN if direct LAN IP access is used):

```bash
sudo mkdir -p /etc/researchlens/tls
sudo chmod 0750 /etc/researchlens/tls

# 1. Generate internal CA key and certificate (store ca.key securely offline/root-only 0600)
openssl genrsa -out /etc/researchlens/tls/ca.key 4096
openssl req -x509 -new -nodes -key /etc/researchlens/tls/ca.key -sha256 -days 1825 \
  -subj "/CN=ResearchLens Internal LAN CA" \
  -out /etc/researchlens/tls/ca.crt

# 2. Generate server key and CSR
openssl genrsa -out /etc/researchlens/tls/server.key 2048
openssl req -new -key /etc/researchlens/tls/server.key \
  -subj "/CN=researchlens.ddu.lan" \
  -out /etc/researchlens/tls/server.csr

# 3. Create SAN extension config (adjust DNS/IP to match deployment hostname and static LAN IP)
cat <<'EOF' | sudo tee /etc/researchlens/tls/san.ext >/dev/null
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=@alt_names

[alt_names]
DNS.1=researchlens.ddu.lan
IP.1=192.168.1.50
EOF

# 4. Sign server certificate (valid 397 days)
openssl x509 -req -in /etc/researchlens/tls/server.csr \
  -CA /etc/researchlens/tls/ca.crt -CAkey /etc/researchlens/tls/ca.key -CAcreateserial \
  -out /etc/researchlens/tls/server.crt -days 397 -sha256 \
  -extfile /etc/researchlens/tls/san.ext
```

### 5.2 Non-Root Nginx Certificate Permissions

`nginxinc/nginx-unprivileged:1.27-alpine` runs as **`uid=101(nginx) gid=101(nginx)`** and binds unprivileged container ports `8080` (HTTP redirect + `/healthz`) and `8443` (HTTPS, with `http2 off;` mitigating CVE-2026-123007 and CVE-2026-123633 until a patched `>= 1.30.7` stable or `>= 1.31.9` mainline unprivileged tag is published and verified):

```bash
sudo chown root:101 /etc/researchlens/tls /etc/researchlens/tls/server.crt /etc/researchlens/tls/server.key
sudo chmod 0750 /etc/researchlens/tls
sudo chmod 0644 /etc/researchlens/tls/server.crt
sudo chmod 0640 /etc/researchlens/tls/server.key
sudo chmod 0600 /etc/researchlens/tls/ca.key
```

Because `/etc/researchlens/tls` uses mode `0750` (`root:101`) and `server.key` uses mode `0640` (`root:101`), running `./scripts/preflight_check.sh --tls` as an ordinary user reports a clean permission error without a traceback; run it with `sudo` or as a user authorized to traverse/read those paths.

### 5.2.1 Offline Image Transfer (No Internet on Target College PC)

If the deployment PC has no internet access, pull/build the verified images on a connected machine and transfer them via archive files (do not introduce a new image registry or modify backup scripts):

```bash
# On a connected machine after building production images
docker save -o researchlens-prod-images.tar \
  researchlens-backend:prod \
  pgvector/pgvector:pg16 \
  nginxinc/nginx-unprivileged:1.27-alpine

# Copy researchlens-prod-images.tar securely to the department PC, then load:
docker load -i researchlens-prod-images.tar
```

Once a patched `nginxinc/nginx-unprivileged` tag (`>= 1.30.7` stable or `>= 1.31.9` mainline) is published, update `frontend/Dockerfile.prod`, rebuild with `docker compose build --pull frontend`, verify `nginx -v`, transfer the updated image if offline, and consider re-enabling `http2 on;`.

### 5.3 Install Internal CA Trust on Department Computers

Distribute **only `ca.crt`** (never `ca.key` or `server.key`):

- **Ubuntu / Linux Mint / Debian:** Copy `ca.crt` to `/usr/local/share/ca-certificates/researchlens-ca.crt` and run `sudo update-ca-certificates`.
- **Windows:** Import `ca.crt` into **Local Computer → Trusted Root Certification Authorities** (`certlm.msc`, or `certutil -addstore Root ca.crt` from an elevated prompt).
- **Firefox:** Firefox maintains its own NSS trust store by default; either import `ca.crt` via *Settings → Privacy & Security → Certificates → View Certificates → Authorities*, or enable `security.enterprise_roots.enabled=true` via enterprise policy / `about:config`.

### 5.4 Certificate Renewal & Replacement

Re-run steps 2–4 above (reusing `ca.key`/`ca.crt`), apply `root:101` + `0640` permissions on the new `server.key`, then reload or recreate `frontend`:

```bash
docker compose -p rlprod --env-file .env.prod -f docker-compose.prod.yml -f docker-compose.tls.yml exec frontend nginx -t
docker compose -p rlprod --env-file .env.prod -f docker-compose.prod.yml -f docker-compose.tls.yml exec frontend nginx -s reload
```

### 5.5 Firewall Restrictions (Department LAN Only)

- Permit inbound TCP `80` (HTTP→HTTPS redirect) and `443` (HTTPS) **only from the department LAN subnet** (e.g., `ufw allow from 192.168.0.0/16 to any port 443 proto tcp` and port `80`).
- Do **not** expose ports `5432` (PostgreSQL), `8000` (Django), `8001` (NLP), or `11434` (Ollama) to the LAN or internet; bind Ollama to localhost / Docker bridge only.

## 6. Service Responsibilities, Exact Nginx Routing, Proxy Trust & Throttling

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

- **Trusted proxy & forwarded headers:** Nginx is the direct LAN edge proxy, so **every** proxied location explicitly sets `proxy_set_header X-Forwarded-For $remote_addr;` and `proxy_set_header X-Forwarded-Proto $scheme;` (never `$proxy_add_x_forwarded_for` or raw `$http_x_forwarded_proto`). Django uses `DJANGO_NUM_PROXIES=1` (`REST_FRAMEWORK["NUM_PROXIES"]`), disables `USE_X_FORWARDED_HOST`, and sets `SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")` only when `DJANGO_USE_X_FORWARDED_PROTO=True` and `DJANGO_NUM_PROXIES >= 1`. If an additional upstream reverse proxy is ever inserted ahead of Nginx, explicitly configure `set_real_ip_from` / `real_ip_header` and adjust `DJANGO_NUM_PROXIES`.
- **Shared edge authentication throttling + DRF throttling:** Because DRF `LocMemCache` is process-local per Gunicorn worker, `frontend/nginx.conf` and `frontend/nginx.tls.conf` enforce shared edge throttling on `location ~ ^/api/v1/auth/(?:login|refresh)/?$` via `limit_req_zone $binary_remote_addr zone=auth_per_ip:10m rate=15r/s;` with `burst=30 nodelay` (NAT-safe for shared lab IPs) returning JSON HTTP `429` with `Retry-After: 2` (`@auth_rate_limited`). Process-local DRF `ScopedRateThrottle` additionally protects `LoginView` (`AUTH_LOGIN_THROTTLE_RATE=30/min`), `RefreshView` (`AUTH_REFRESH_THROTTLE_RATE=60/min`), password-reset endpoints, all `AllowAny` search views (`RETRIEVAL_SEARCH_THROTTLE_RATE=60/min`), legacy `AssistantPlanView` (`ASSISTANT_PLAN_THROTTLE_RATE=30/min`), and Q&A endpoints (`15/min`). `frontend/src/api/client.js` preserves tokens and avoids logout/retry loops on `429` and `5xx` responses.
- **Security headers:** `server_tokens off`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` (with `proxy_hide_header X-Frame-Options` preventing duplicate upstream headers), and `Referrer-Policy: strict-origin-when-cross-origin` are applied consistently across normal, static/asset, and error responses.

## 7. Concurrency Enforcement & Migration Ownership

- **Why `backend-qa` uses exactly 1 worker process:** Q&A admission control is process-local and thread-safe (`threading.Condition` tracking active and waiting counts with idempotent single-release slot leases). Running `--workers 1 --worker-class gthread` guarantees the configured `QA_MAX_CONCURRENT` and `QA_MAX_WAITING` limits hold across the entire `backend-qa` service without introducing Redis or external coordinators. On `backend-qa` (`BACKEND_SERVICE_ROLE=qa`), `config.settings_prod` validates `QA_GUNICORN_THREADS >= QA_MAX_CONCURRENT + QA_MAX_WAITING + 2` and rejects worker overrides (`QA_GUNICORN_WORKERS`, `WEB_CONCURRENCY`, or `GUNICORN_CMD_ARGS` `-w`/`--workers` != `1`) before Gunicorn serves traffic.
- **Global Nginx Q&A connection limit:** `frontend/nginx.conf` declares `limit_conn_zone $server_name zone=qa_global_conn:10m;` in the `http` context (using `$server_name`, **not** `$binary_remote_addr`, so NAT-shared lab clients are neither unfairly blocked per-IP nor able to bypass aggregate capacity across multiple IPs) and applies `limit_conn qa_global_conn 5;` **only** to the exact four Q&A routes (`/api/v1/assistant/(v2/)?(ask|plan)/?`), never to `/api/v1/health/`, `/api/v1/faculty/`, `/api/v1/publications/`, or other routes. With defaults `QA_MAX_CONCURRENT=2`, `QA_MAX_WAITING=2`, and `QA_GUNICORN_THREADS=6`: `5` allows 2 active + 2 waiting + 1 request to reach Django's structured `503`, while reserving 1 thread for direct Docker container healthchecks (which hit `backend-qa:8000` bypassing Nginx). Because `nginxinc/nginx-unprivileged` does not expand arbitrary env vars in static `nginx.conf`, update `limit_conn qa_global_conn` manually whenever `QA_MAX_CONCURRENT + QA_MAX_WAITING` changes. Note that `limit_conn` counts active Nginx request-processing connections (depending on HTTP protocol and connection behavior), so treat `5` as a coarse edge cap rather than an exact application-request counter.
- **Request ordering:** DRF authentication, permissions, throttles, and payload validation run **before** acquiring a Q&A slot, so unauthenticated or malformed requests never consume LLM capacity.
- **Overload responses:** When Nginx rejects excess Q&A connections, `@qa_overloaded` returns JSON HTTP `429` with `Retry-After: 2` and `error_code: "qa_edge_overloaded"` (distinct from Django `503` `"qa_overloaded"` and DRF throttle `429`). When Django admission is full (or queue wait expires), Django returns JSON HTTP `503` with `Retry-After` and no stack traces, prompts, or hostnames. Nginx sets `proxy_next_upstream off` (no retries of non-idempotent POSTs) and keeps `proxy_intercept_errors off` so Django's structured `503` and DRF `429` bodies pass through intact; Nginx-originated `502`/`503`/`504` responses use `@qa_unavailable` / `@api_unavailable` JSON handlers with `Retry-After: 3`.
- **NLP concurrency & cancellation safety:** `nlp-service` runs Uvicorn with `--workers 1`. `/nlp/embeddings/generate/` is a synchronous `def` endpoint executed in Starlette's worker threadpool. It acquires a `threading.BoundedSemaphore` non-blockingly (`503` + `Retry-After: 1` immediately when full) and releases its idempotent permit in a synchronous `finally` block **inside the worker thread**, so client disconnects or coroutine cancellation never free a slot while PyTorch `model.encode()` is still running.
- **Migration & collectstatic ownership:** `backend-migrate` is the sole container running `migrate --noinput` and `collectstatic --noinput` (with `restart: "no"`). Both `backend-web` and `backend-qa` wait for `backend-migrate` (`service_completed_successfully`). `backend-web` mounts `backend_staticfiles` read-only (`:ro`), and `backend-qa` does not mount it at all.
- **DB connection hygiene:** `backend-qa` enforces `DB_CONN_MAX_AGE=0`, and Q&A Ollama callers close idle non-atomic DB connections immediately before blocking on Ollama HTTP calls.

## 8. Timeout Hierarchy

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

## 9. Diagnosing Startup, Health, Ollama & NLP Outages + Linux Host Connectivity

Ollama runs on the Docker host (not inside Docker Compose). Only `backend-qa` configures `extra_hosts: ["host.docker.internal:host-gateway"]` for Linux compatibility; keep port `11434` bound/firewalled so it is not accessible directly from the department LAN. **Django never calls Ollama `/api/tags` during import or startup**, so `backend-web`, `backend-qa`, `/api/v1/health/`, and ordinary portal APIs continue working even while Ollama is stopped.

Run the read-only preflight script to verify env configuration and (optionally) confirm configured Ollama models exist without pulling:

```bash
# Portal + TLS config check (does NOT contact Ollama)
./scripts/preflight_check.sh --env-file .env.prod --tls

# Include read-only Ollama /api/tags verification for configured models
./scripts/preflight_check.sh --env-file .env.prod --tls --check-ollama
```

- **Missing model reported by `--check-ollama`:** Run `ollama pull <model>` manually on the host (exact tag matching `OLLAMA_ANSWER_MODEL` / `QUERY_PLANNER_OLLAMA_MODEL`), then re-run `--check-ollama`.
- **Startup failure with `ImproperlyConfigured`:** Check which setting name is named in `docker compose logs backend-web backend-qa` (secret values are never printed).
- **TLS startup failure:** Confirm `TLS_CERT_FILE` and `TLS_KEY_FILE` exist on the host, are non-empty, and are readable by `gid 101` (`root:101`, mode `0640`).
- **Health check returning `301` or `400`:** Ensure `DJANGO_ALLOWED_HOSTS` includes `127.0.0.1`, `backend-web`, and `backend-qa`; internal HTTP `/healthz` (Nginx) and `/api/v1/health/` (Django `SECURE_REDIRECT_EXEMPT`) never redirect.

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

## 10. Repeatable Stage A Load-Test Procedure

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

## 11. Security & Static/Media Notes

- **No paper/file uploads:** ResearchLens stores metadata and external links only; no `MEDIA_ROOT` volume is required.
- **Static files:** Collected once by `backend-migrate` into `STATIC_ROOT=/app/staticfiles`, mounted read-only by `backend-web` and Nginx (`/var/www/static/`).
- **Non-root containers:** `backend-migrate`/`backend-web`/`backend-qa` (`uid 10001`), `nlp` (`uid 10001`), and `frontend` (`nginxinc/nginx-unprivileged`, `uid 101`) all run as non-root users.
- **No secrets in image layers:** `VITE_API_URL=/api/v1` is a public relative path; all credentials are runtime environment variables only.
- **Never run `docker compose down -v`** against an environment holding data you want to keep.
- **Backups, restore drills, systemd scheduling & log rotation:** See [BACKUP_AND_RECOVERY.md](./BACKUP_AND_RECOVERY.md).
