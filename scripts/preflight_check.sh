#!/usr/bin/env bash
# ResearchLens — Read-only production preflight check (Stage B2).
#
# Never sources ENV_FILE on the host, never prints secret values, never pulls
# Ollama models, and never modifies containers, volumes, or files.
# Ollama /api/tags is queried ONLY when --check-ollama is explicitly passed.

set -Eeuo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROJECT_DIR="${PROJECT_DIR:-${DEFAULT_PROJECT_DIR}}"
ENV_FILE="${PROJECT_DIR}/.env.prod"
COMPOSE_FILE="${COMPOSE_FILE:-${PROJECT_DIR}/docker-compose.prod.yml}"
TLS_COMPOSE_FILE="${TLS_COMPOSE_FILE:-${PROJECT_DIR}/docker-compose.tls.yml}"
CHECK_TLS=0
CHECK_OLLAMA=0
OLLAMA_HOST_URL="http://127.0.0.1:11434"
OLLAMA_URL_EXPLICIT=0

usage() {
    cat <<'EOF'
Usage: preflight_check.sh [options]

Options:
  --env-file <PATH>   Path to production env file (default: <PROJECT_DIR>/.env.prod).
  --tls               Validate TLS overlay Compose config and cert/key files.
  --check-ollama      Query host-side GET <OLLAMA_URL>/api/tags and verify configured models exist
                      (never pulls models; omit for portal-only checks).
  --ollama-url <URL>  Host-side URL for --check-ollama only (default: http://127.0.0.1:11434).
                      Does not alter container-side OLLAMA_BASE_URL in ENV_FILE.
  -h, --help          Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-file)
            [[ $# -ge 2 ]] || { echo "ERROR: --env-file requires a path." >&2; exit 2; }
            ENV_FILE="$2"
            shift 2
            ;;
        --env-file=*)
            ENV_FILE="${1#--env-file=}"
            shift
            ;;
        --tls)
            CHECK_TLS=1
            shift
            ;;
        --check-ollama)
            CHECK_OLLAMA=1
            shift
            ;;
        --ollama-url)
            [[ $# -ge 2 && -n "$2" ]] || { echo "ERROR: --ollama-url requires a non-empty URL." >&2; exit 2; }
            OLLAMA_HOST_URL="$2"
            OLLAMA_URL_EXPLICIT=1
            shift 2
            ;;
        --ollama-url=*)
            OLLAMA_HOST_URL="${1#--ollama-url=}"
            [[ -n "$OLLAMA_HOST_URL" ]] || { echo "ERROR: --ollama-url requires a non-empty URL." >&2; exit 2; }
            OLLAMA_URL_EXPLICIT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required." >&2; exit 127; }
command -v docker >/dev/null 2>&1 || { echo "ERROR: docker is required." >&2; exit 127; }
[[ -f "$ENV_FILE" && -r "$ENV_FILE" ]] || { echo "ERROR: ENV_FILE is missing or unreadable: ${ENV_FILE}" >&2; exit 2; }
[[ -f "$COMPOSE_FILE" ]] || { echo "ERROR: COMPOSE_FILE not found: ${COMPOSE_FILE}" >&2; exit 2; }
if [[ "$CHECK_TLS" -eq 1 ]]; then
    [[ -f "$TLS_COMPOSE_FILE" ]] || { echo "ERROR: TLS_COMPOSE_FILE not found: ${TLS_COMPOSE_FILE}" >&2; exit 2; }
fi

if [[ "$OLLAMA_URL_EXPLICIT" -eq 1 ]]; then
    RL_OLLAMA_HOST_URL="$OLLAMA_HOST_URL" python3 - <<'PY' || exit 2
import os, sys
from urllib.parse import urlparse

raw = os.environ["RL_OLLAMA_HOST_URL"].strip()
if not raw or any(ch.isspace() or ord(ch) < 0x20 for ch in raw):
    print("ERROR: --ollama-url must be a valid HTTP(S) URL.", file=sys.stderr)
    raise SystemExit(2)
p = urlparse(raw)
if p.scheme.lower() not in {"http", "https"} or not p.hostname:
    print("ERROR: --ollama-url must use http:// or https:// with a valid hostname.", file=sys.stderr)
    raise SystemExit(2)
if p.username or p.password:
    print("ERROR: --ollama-url must not contain embedded credentials.", file=sys.stderr)
    raise SystemExit(2)
try:
    _ = p.port
except ValueError:
    print("ERROR: --ollama-url contains an invalid port.", file=sys.stderr)
    raise SystemExit(2)
PY
fi

RL_ENV_FILE="$ENV_FILE" \
RL_CHECK_TLS="$CHECK_TLS" \
RL_CHECK_OLLAMA="$CHECK_OLLAMA" \
RL_OLLAMA_HOST_URL="$OLLAMA_HOST_URL" \
python3 - <<'PY'
import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

DISALLOWED_SECRETS = {
    "",
    "dev-insecure-change-me",
    "dev-insecure-change-me-at-least-32-bytes-long",
    "replace-with-a-long-random-django-secret-key",
    "replace-with-a-50-plus-char-random-secret-key",
}
DISALLOWED_DB_PASSWORDS = {
    "",
    "postgres",
    "password",
    "admin",
    "changeme",
    "changeme_local_admin",
    "replace-with-strong-unique-db-password",
}

def load_dotenv_safe(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values

def parse_bool(env: dict[str, str], name: str, default: bool) -> bool:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes"}

def check_int(env: dict[str, str], name: str, default: int, lo: int, hi: int, errors: list[str]) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        if raw.strip().lower() in {"true", "false"}:
            raise ValueError("bool")
        val = int(raw.strip(), 10)
    except ValueError:
        errors.append(f"{name} must be an integer between {lo} and {hi}.")
        return default
    if val < lo or val > hi:
        errors.append(f"{name} must be between {lo} and {hi} (got {val}).")
    return val

def check_float(
    env: dict[str, str], name: str, default: float, lo: float, hi: float, errors: list[str], *, allow_zero: bool = False
) -> float:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        val = float(raw.strip())
    except ValueError:
        errors.append(f"{name} must be a finite number between {lo} and {hi}.")
        return default
    if not math.isfinite(val):
        errors.append(f"{name} must be finite (NaN/Inf rejected).")
        return default
    if not allow_zero and val <= 0.0:
        errors.append(f"{name} must be greater than 0.")
        return default
    if val < lo or val > hi:
        errors.append(f"{name} must be between {lo} and {hi} (got {val}).")
    return val

def check_url(name: str, raw: str, errors: list[str]) -> str | None:
    val = (raw or "").strip()
    if not val or any(ch.isspace() or ord(ch) < 0x20 for ch in val):
        errors.append(f"{name} must be a valid HTTP(S) URL.")
        return None
    p = urlparse(val)
    if p.scheme.lower() not in {"http", "https"} or not p.hostname:
        errors.append(f"{name} must use http:// or https:// with a valid hostname.")
        return None
    if p.username or p.password:
        errors.append(f"{name} must not contain embedded credentials.")
        return None
    try:
        _ = p.port
    except ValueError:
        errors.append(f"{name} contains an invalid port.")
        return None
    return val.rstrip("/")

def normalize_ollama_model(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        return ""
    last_segment = cleaned.rsplit("/", 1)[-1]
    if ":" not in last_segment:
        return f"{cleaned}:latest"
    return cleaned

env = load_dotenv_safe(Path(os.environ["RL_ENV_FILE"]))
check_tls = os.environ["RL_CHECK_TLS"] == "1"
check_ollama = os.environ["RL_CHECK_OLLAMA"] == "1"

errors: list[str] = []
warnings: list[str] = []

# Required secret/database/host checks (never echo secret values!).
secret_key = env.get("DJANGO_SECRET_KEY", "").strip()
if secret_key in DISALLOWED_SECRETS or len(secret_key) < 32:
    errors.append("DJANGO_SECRET_KEY must be set to a strong random value (>= 32 characters).")

db_url = env.get("DATABASE_URL", "").strip()
if db_url:
    parsed_db = urlparse(db_url)
    db_pw = (parsed_db.password or "").strip()
    pw_label = "DATABASE_URL password"
else:
    db_pw = env.get("POSTGRES_PASSWORD", "").strip()
    pw_label = "POSTGRES_PASSWORD"

if db_pw.lower() in DISALLOWED_DB_PASSWORDS:
    errors.append(f"{pw_label} is missing or uses a known weak/placeholder value.")
elif len(db_pw) < 16:
    errors.append(f"{pw_label} must be at least 16 characters long.")

allowed_hosts = [h.strip() for h in env.get("DJANGO_ALLOWED_HOSTS", "").split(",") if h.strip()]
if not allowed_hosts:
    errors.append("DJANGO_ALLOWED_HOSTS must list explicit hostnames.")
elif any("*" in h for h in allowed_hosts):
    errors.append("DJANGO_ALLOWED_HOSTS must not contain wildcards in production.")

ssl_redirect = parse_bool(env, "DJANGO_SECURE_SSL_REDIRECT", check_tls)
csrf_raw = env.get("DJANGO_CSRF_TRUSTED_ORIGINS", "")
for origin in [o.strip() for o in csrf_raw.split(",") if o.strip()]:
    p = urlparse(origin)
    if p.scheme.lower() not in {"http", "https"} or not p.hostname or p.path not in {"", "/"} or p.query or p.fragment:
        errors.append("DJANGO_CSRF_TRUSTED_ORIGINS contains a malformed origin (expected scheme://host[:port]).")
    elif ssl_redirect and p.scheme.lower() != "https":
        errors.append("DJANGO_CSRF_TRUSTED_ORIGINS origins must use https:// when DJANGO_SECURE_SSL_REDIRECT=True.")

# Numeric settings and Stage A concurrency invariant.
check_int(env, "DJANGO_NUM_PROXIES", 1, 0, 5, errors)
check_int(env, "DB_CONN_MAX_AGE", 0, 0, 600, errors)
check_int(env, "DJANGO_SECURE_HSTS_SECONDS", 0, 0, 63072000, errors)
check_int(env, "EMAIL_PORT", 587, 1, 65535, errors)
check_int(env, "PASSWORD_RESET_TIMEOUT", 3600, 60, 86400, errors)
check_int(env, "JWT_ACCESS_TOKEN_MINUTES", 30, 1, 1440, errors)
check_int(env, "JWT_REFRESH_TOKEN_DAYS", 7, 1, 90, errors)
check_int(env, "EMBEDDING_DIMENSIONS", 384, 1, 4096, errors)
check_float(env, "PUBLICATION_VECTOR_MIN_SIMILARITY", 0.62, 0.0, 1.0, errors, allow_zero=True)
check_float(env, "FACULTY_VECTOR_MIN_SIMILARITY", 0.60, 0.0, 1.0, errors, allow_zero=True)
check_float(env, "OLLAMA_ANSWER_TIMEOUT_SECONDS", 60.0, 1.0, 300.0, errors)
check_float(env, "OLLAMA_CONNECT_TIMEOUT_SECONDS", 5.0, 1.0, 15.0, errors)
check_float(env, "QUERY_PLANNER_TIMEOUT_SECONDS", 5.0, 1.0, 120.0, errors)
check_float(env, "ASSISTANT_V2_PLANNER_TIMEOUT_SECONDS", 25.0, 1.0, 120.0, errors)
check_float(env, "ASSISTANT_V2_ANSWER_TIMEOUT_SECONDS", 25.0, 1.0, 120.0, errors)
check_float(env, "EMBEDDING_SYNC_READ_TIMEOUT_SECONDS", 5.0, 1.0, 30.0, errors)
qa_conc = check_int(env, "QA_MAX_CONCURRENT", 2, 1, 8, errors)
qa_wait = check_int(env, "QA_MAX_WAITING", 2, 0, 8, errors)
check_float(env, "QA_QUEUE_WAIT_SECONDS", 2.0, 0.5, 30.0, errors)
qa_threads = check_int(env, "QA_GUNICORN_THREADS", 6, 1, 128, errors)
if qa_threads < qa_conc + qa_wait + 2:
    errors.append(
        f"QA_GUNICORN_THREADS ({qa_threads}) must be >= QA_MAX_CONCURRENT + QA_MAX_WAITING + 2 ({qa_conc + qa_wait + 2})."
    )

# Container-side URL validation (always checked independently of --ollama-url).
check_url("OLLAMA_BASE_URL", env.get("OLLAMA_BASE_URL", "http://host.docker.internal:11434"), errors)
check_url("NLP_SERVICE_URL", env.get("NLP_SERVICE_URL", "http://nlp:8001"), errors)

# Host-side Ollama URL used strictly by --check-ollama (defaults to http://127.0.0.1:11434).
host_ollama_url = check_url("--ollama-url", os.environ["RL_OLLAMA_HOST_URL"], errors)

answer_model = env.get("OLLAMA_ANSWER_MODEL", "qwen3:4b-instruct-2507-q4_K_M").strip()
planner_model = env.get("QUERY_PLANNER_OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M").strip()
if not answer_model:
    errors.append("OLLAMA_ANSWER_MODEL must be explicitly set and non-empty.")
if not planner_model:
    errors.append("QUERY_PLANNER_OLLAMA_MODEL must be explicitly set and non-empty.")

# Optional TLS certificate/key presence check (never read private key contents!).
if check_tls:
    for var_name in ("TLS_CERT_FILE", "TLS_KEY_FILE"):
        p_raw = env.get(var_name, "").strip()
        if not p_raw:
            errors.append(f"{var_name} must be set when running with --tls.")
            continue
        p = Path(p_raw)
        try:
            if not p.is_file():
                errors.append(f"{var_name} does not exist or is not a regular file: {p_raw}")
                continue
            size = p.stat().st_size
        except PermissionError:
            errors.append(
                f"{var_name} is inaccessible due to permissions: {p_raw}. "
                "Run with sudo or as a user in the authorized group (e.g. root:101)."
            )
            continue
        except OSError as exc:
            errors.append(
                f"{var_name} could not be inspected ({exc.strerror or type(exc).__name__}): {p_raw}. "
                "Verify the path and permissions; sudo or authorized group access may be required."
            )
            continue
        if size == 0:
            errors.append(f"{var_name} is empty: {p_raw}")

# Optional read-only host-side Ollama /api/tags verification (only when --check-ollama is passed).
if check_ollama and host_ollama_url:
    tags_url = f"{host_ollama_url}/api/tags"
    configured_models = list(dict.fromkeys([m for m in (answer_model, planner_model) if m]))
    try:
        req = urllib.request.Request(tags_url, method="GET", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                errors.append(f"Ollama /api/tags returned HTTP {resp.status} at {tags_url}.")
            else:
                data = json.loads(resp.read().decode("utf-8"))
                models_raw = data.get("models")
                if not isinstance(models_raw, list):
                    errors.append(f"Ollama /api/tags at {tags_url} returned an unexpected JSON shape (missing 'models' list).")
                else:
                    available = {
                        normalize_ollama_model(str(item.get("name") or item.get("model") or ""))
                        for item in models_raw
                        if isinstance(item, dict)
                    }
                    available.discard("")
                    for model_name in configured_models:
                        if normalize_ollama_model(model_name) not in available:
                            errors.append(
                                f"Configured Ollama model '{model_name}' is not installed at {host_ollama_url}. "
                                f"Pull it manually on the host with: ollama pull {model_name}"
                            )
                        else:
                            print(f"OLLAMA_MODEL_OK: {model_name} (checked at {host_ollama_url})")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        errors.append(
            f"Ollama is unreachable at {tags_url} ({type(exc).__name__}). "
            "Ordinary portal APIs still work without Ollama; start Ollama on the host for Q&A."
        )

if warnings:
    for w in warnings:
        print(f"WARN: {w}", file=sys.stderr)

if errors:
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    raise SystemExit(1)

print("ENV_PREFLIGHT_OK")
PY

COMPOSE_ARGS=(--env-file "$ENV_FILE" -f "$COMPOSE_FILE")
if [[ "$CHECK_TLS" -eq 1 ]]; then
    COMPOSE_ARGS+=(-f "$TLS_COMPOSE_FILE")
fi
docker compose "${COMPOSE_ARGS[@]}" config --quiet
echo "COMPOSE_CONFIG_OK"
if [[ "$CHECK_TLS" -eq 1 ]]; then
    echo "TLS_OVERLAY_OK"
fi
echo "PREFLIGHT_OK"
