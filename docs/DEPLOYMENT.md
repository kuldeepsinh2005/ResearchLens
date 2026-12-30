# ResearchLens — Containerization & Deployment Guide

This guide covers the separate **development** (`docker-compose.yml`) and **production** (`docker-compose.prod.yml`) Docker setups. Production containers are prepared locally; cloud deployment, DNS, and TLS termination are performed outside this repository.

## 1. Development vs Production

| Aspect | Development (`docker-compose.yml`) | Production (`docker-compose.prod.yml`) |
|---|---|---|
| Backend | `core-backend/Dockerfile` (`manage.py runserver`, root, bind mount) | `core-backend/Dockerfile.prod` (`gunicorn`, non-root `app`, no bind mount) |
| Django settings | `config.settings` (`DEBUG=True` default) | `config.settings_prod` (`DEBUG=False`, strict secret/host checks) |
| NLP service | `nlp-service/Dockerfile` (`pytest` included, bind mount) | `nlp-service/Dockerfile.prod` (`requirements-prod.txt` only, non-root `app`, `app/` only) |
| Frontend | `frontend/Dockerfile` (Vite dev server `:5173`, bind mount) | `frontend/Dockerfile.prod` (multi-stage Node 22 build → non-root Nginx `:8080`) |
| API routing | Cross-origin `http://localhost:8000/api/v1` | Same-origin `/api/v1` via Nginx reverse proxy |
| Exposed host ports | `5173`, `8000`, `5433` (`8001` internal only) | `${FRONTEND_PORT:-8080}` only (`db`, `backend`, `nlp` internal only) |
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

4. Start the stack:

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml up -d
```

5. Apply database migrations and collect static files explicitly (migrations are **never** run automatically on container restart):

```bash
docker compose --env-file .env.prod -f docker-compose.prod.yml run --rm backend python manage.py migrate
docker compose --env-file .env.prod -f docker-compose.prod.yml run --rm backend python manage.py collectstatic --noinput
```

## 3. Required Environment Variables

See `.env.prod.example` for the complete documented template. Mandatory variables enforced by Compose and `config.settings_prod`:

- `POSTGRES_PASSWORD` — unique strong PostgreSQL password.
- `DJANGO_SECRET_KEY` — random string, at least 32 characters (placeholders rejected when `DJANGO_DEBUG=False`).
- `DJANGO_ALLOWED_HOSTS` — explicit comma-separated hostnames (wildcards rejected when `DJANGO_DEBUG=False`; include `backend` and `127.0.0.1` for Nginx proxy and container healthchecks).

When terminating HTTPS in front of Nginx, also configure:

- `DJANGO_CSRF_TRUSTED_ORIGINS=https://your-domain.example`
- `DJANGO_SECURE_SSL_REDIRECT=True` (only if redirecting HTTP→HTTPS at Django instead of your edge proxy)
- `DJANGO_SESSION_COOKIE_SECURE=True`
- `DJANGO_CSRF_COOKIE_SECURE=True`
- `DJANGO_SECURE_HSTS_SECONDS=31536000` (once HTTPS is verified)

## 4. Health Endpoints & Architecture

```text
Browser ──► Nginx (:8080)
              ├── GET /healthz          → Nginx health ("ok")
              ├── GET /static/*         → Django collected static files (read-only volume)
              ├── GET /*                → React SPA static build (fallback /index.html)
              └── /api/*                → Gunicorn backend (:8000, internal)
                                            ├── PostgreSQL 16 + pgvector (:5432, internal)
                                            ├── FastAPI NLP (:8001, internal; /health/ready/)
                                            └── Ollama (OLLAMA_BASE_URL; external or host-based)
```

- **Frontend / Nginx:** `GET /healthz` → HTTP `200 ok`
- **Backend (internal, or via Nginx):** `GET /api/v1/health/` → JSON `{"service":"backend","status":"ok"|"degraded","database":"connected"|"unreachable"}`
- **NLP (internal only):** `GET /health/` (process liveness) and `GET /health/ready/` (model readiness, `503` until loaded)

## 5. Ollama Connectivity

Ollama is **not** run as a Docker container. Configure `OLLAMA_BASE_URL` to point to:

- A reachable external Ollama service URL, **or**
- `http://host.docker.internal:11434` when Ollama runs on the Docker host (`extra_hosts: host.docker.internal:host-gateway` is configured for Linux compatibility).

Do not expose Ollama publicly. If Ollama is unreachable, existing application-level fallbacks and error handling remain unchanged.

## 6. Security & Static/Media Notes

- **No paper/file uploads:** ResearchLens stores metadata and external links only; no `MEDIA_ROOT` volume is required.
- **Static files:** Collected into `STATIC_ROOT=/app/staticfiles` and shared read-only with Nginx at `/var/www/static/`.
- **Non-root containers:** `backend` (`uid 10001`), `nlp` (`uid 10001`), and `frontend` (`nginxinc/nginx-unprivileged`, `uid 101`) all run as non-root users.
- **No secrets in image layers:** `VITE_API_URL=/api/v1` is a public relative path; all credentials are runtime environment variables only.
- **Never run `docker compose down -v`** against an environment holding data you want to keep.
