#!/usr/bin/env bash
# ResearchLens — Automated PostgreSQL backup script (Stage B1).
#
# Creates a custom-format pg_dump (-Fc) archive including pgvector embeddings,
# verifies it with pg_restore --list, writes a final-basename SHA-256 checksum,
# promotes weekly archives, enforces deterministic retention, and atomically
# records machine-readable status in last_backup_status.json.
#
# Never sources ENV_FILE on the host, never falls back to development Compose,
# and never stores backups inside Git or Docker application volumes by default.

set -Eeuo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROJECT_DIR="${PROJECT_DIR:-${DEFAULT_PROJECT_DIR}}"
COMPOSE_PROJECT="${COMPOSE_PROJECT:-rlprod}"
COMPOSE_FILE="${COMPOSE_FILE:-${PROJECT_DIR}/docker-compose.prod.yml}"
ENV_FILE="${ENV_FILE:-${PROJECT_DIR}/.env.prod}"
DB_SERVICE="${DB_SERVICE:-db}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/researchlens}"
LOCK_DIR="${LOCK_DIR:-/tmp}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
WEEKLY_RETENTION="${WEEKLY_RETENTION:-4}"
MIN_FREE_GIB="${MIN_FREE_GIB:-2}"
MIN_CONTAINER_FREE_MIB="${MIN_CONTAINER_FREE_MIB:-512}"

BACKUP_LABEL=""
BACKUP_TYPE="daily"
STATUS_WRITTEN=0
LOCK_ACQUIRED=0
HOST_TMP_DUMP=""
HOST_TMP_SHA=""
WEEKLY_TMP_DUMP=""
WEEKLY_TMP_SHA=""
CONTAINER_TMP=""
FINAL_NAME=""
FINAL_DUMP=""
FINAL_SHA=""
WEEKLY_NAME=""
SHA256_HEX=""
BACKUP_SIZE_BYTES=""
AVAILABLE_KIB=""
LAST_ERROR=""

die() {
    LAST_ERROR="$1"
    printf 'ERROR: %s\n' "$1" >&2
    exit "${2:-1}"
}

usage() {
    cat <<'EOF'
Usage: backup.sh [--label <LABEL>]

Options:
  --label <LABEL>   Create a labelled backup exempt from daily/weekly pruning.
                    Must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$.
  -h, --help        Show this help text.
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --label)
                [[ $# -ge 2 ]] || die "--label requires a value." 2
                BACKUP_LABEL="$2"
                BACKUP_TYPE="label"
                shift 2
                ;;
            --label=*)
                BACKUP_LABEL="${1#--label=}"
                BACKUP_TYPE="label"
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown argument: $1" 2
                ;;
        esac
    done

    if [[ "$BACKUP_TYPE" == "label" ]]; then
        if [[ ! "$BACKUP_LABEL" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$ ]]; then
            die "Invalid --label '${BACKUP_LABEL}'. Expected ^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$." 2
        fi
    fi
}

require_pos_int() {
    local name="$1"
    local val="$2"
    if [[ ! "$val" =~ ^[1-9][0-9]*$ ]]; then
        die "${name} must be a positive integer, got '${val}'." 2
    fi
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1" 127
}

compose_cmd() {
    docker compose \
        -p "$COMPOSE_PROJECT" \
        --env-file "$ENV_FILE" \
        -f "$COMPOSE_FILE" \
        "$@"
}

nearest_existing_parent() {
    local p="$1"
    while [[ ! -e "$p" ]]; do
        local parent
        parent="$(dirname "$p")"
        [[ "$parent" != "$p" ]] || break
        p="$parent"
    done
    printf '%s\n' "$p"
}

get_free_kib() {
    local target="$1"
    df -Pk "$target" | awk 'NR==2 {print $4}'
}

write_status_file() {
    local status_val="$1"
    local err_msg="${2:-}"
    local ts_iso ts_unix status_tmp

    [[ -d "$BACKUP_DIR" && -w "$BACKUP_DIR" ]] || return 0
    ts_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    ts_unix="$(date -u +%s)"
    status_tmp="$(mktemp "${BACKUP_DIR}/.last_backup_status.XXXXXX")" || return 0
    chmod 600 "$status_tmp" || true

    RL_STATUS="$status_val" \
    RL_TS_ISO="$ts_iso" \
    RL_TS_UNIX="$ts_unix" \
    RL_BACKUP_TYPE="$BACKUP_TYPE" \
    RL_LABEL="$BACKUP_LABEL" \
    RL_PROJECT="$COMPOSE_PROJECT" \
    RL_FILENAME="$FINAL_NAME" \
    RL_WEEKLY_FILENAME="$WEEKLY_NAME" \
    RL_SIZE="$BACKUP_SIZE_BYTES" \
    RL_SHA256="$SHA256_HEX" \
    RL_AVAIL_KIB="$AVAILABLE_KIB" \
    RL_ERROR="$err_msg" \
    python3 - "$status_tmp" <<'PY' || { rm -f "$status_tmp"; return 0; }
import json, os, sys

def opt_str(k):
    v = os.environ.get(k, "")
    return v if v != "" else None

def opt_int(k):
    v = os.environ.get(k, "")
    return int(v) if v.isdigit() else None

payload = {
    "timestamp_utc": os.environ["RL_TS_ISO"],
    "unix_timestamp": int(os.environ["RL_TS_UNIX"]),
    "status": os.environ["RL_STATUS"],
    "backup_type": os.environ["RL_BACKUP_TYPE"],
    "label": opt_str("RL_LABEL"),
    "compose_project": os.environ["RL_PROJECT"],
    "backup_filename": opt_str("RL_FILENAME"),
    "weekly_filename": opt_str("RL_WEEKLY_FILENAME"),
    "backup_size_bytes": opt_int("RL_SIZE"),
    "sha256": opt_str("RL_SHA256"),
    "available_kib": opt_int("RL_AVAIL_KIB"),
    "error": opt_str("RL_ERROR"),
}

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, sort_keys=True)
    f.write("\n")
PY
    chmod 600 "$status_tmp"
    mv -f "$status_tmp" "${BACKUP_DIR}/last_backup_status.json"
    STATUS_WRITTEN=1
}

cleanup_on_exit() {
    local rc=$?
    set +e

    if [[ -n "$CONTAINER_TMP" ]]; then
        compose_cmd exec -T "$DB_SERVICE" rm -f "$CONTAINER_TMP" >/dev/null 2>&1 || true
    fi
    [[ -n "$HOST_TMP_DUMP" ]] && rm -f "$HOST_TMP_DUMP"
    [[ -n "$HOST_TMP_SHA" ]] && rm -f "$HOST_TMP_SHA"
    [[ -n "$WEEKLY_TMP_DUMP" ]] && rm -f "$WEEKLY_TMP_DUMP"
    [[ -n "$WEEKLY_TMP_SHA" ]] && rm -f "$WEEKLY_TMP_SHA"

    if [[ "$LOCK_ACQUIRED" -eq 1 && "$STATUS_WRITTEN" -eq 0 ]]; then
        if [[ "$rc" -eq 0 ]]; then
            write_status_file "success" ""
        else
            local err="${LAST_ERROR:-Backup exited unexpectedly with code ${rc}.}"
            write_status_file "failed" "$err"
        fi
    fi

    exit "$rc"
}

prune_backups() {
    BACKUP_DIR="$BACKUP_DIR" \
    RETENTION_DAYS="$RETENTION_DAYS" \
    WEEKLY_RETENTION="$WEEKLY_RETENTION" \
    CURRENT_FINAL="$FINAL_NAME" \
    CURRENT_WEEKLY="$WEEKLY_NAME" \
    python3 - <<'PY'
import datetime
import os
import re
from pathlib import Path

backup_dir = Path(os.environ["BACKUP_DIR"])
retention_days = int(os.environ["RETENTION_DAYS"])
weekly_retention = int(os.environ["WEEKLY_RETENTION"])
current_final = os.environ.get("CURRENT_FINAL", "")
current_weekly = os.environ.get("CURRENT_WEEKLY", "")

DAILY_RE = re.compile(r"^researchlens_daily_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")
WEEKLY_RE = re.compile(r"^researchlens_weekly_(\d{4}W\d{2})_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")
LABEL_RE = re.compile(r"^researchlens_label_([A-Za-z0-9][A-Za-z0-9_-]{0,47})_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")

def parse_ts(raw: str) -> datetime.datetime:
    return datetime.datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc)

dailies = []
weeklies = []
labels = []

for entry in backup_dir.iterdir():
    if not entry.is_file() or entry.is_symlink():
        continue
    name = entry.name
    m = DAILY_RE.match(name)
    if m:
        dailies.append((parse_ts(m.group(1)), name, entry))
        continue
    m = WEEKLY_RE.match(name)
    if m:
        weeklies.append((parse_ts(m.group(2)), name, entry))
        continue
    m = LABEL_RE.match(name)
    if m:
        labels.append((parse_ts(m.group(2)), name, entry))

all_valid = sorted(dailies + weeklies + labels, key=lambda x: (x[0], x[1]), reverse=True)
if not all_valid:
    raise SystemExit(0)
newest_overall = all_valid[0][1]

protected = {newest_overall}
if current_final:
    protected.add(current_final)
if current_weekly:
    protected.add(current_weekly)

cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=retention_days)

def remove_pair(dump_path: Path) -> None:
    sha_path = dump_path.with_name(dump_path.name[:-5] + ".sha256")
    dump_path.unlink(missing_ok=True)
    sha_path.unlink(missing_ok=True)
    print(f"PRUNED: {dump_path.name}")

# Daily retention: strictly older than RETENTION_DAYS, never newest overall or current.
for ts, name, path in sorted(dailies, key=lambda x: (x[0], x[1])):
    if name in protected:
        continue
    if ts < cutoff:
        remove_pair(path)

# Weekly retention: keep newest WEEKLY_RETENTION weekly archives (never newest overall or current).
weeklies_sorted = sorted(weeklies, key=lambda x: (x[0], x[1]), reverse=True)
for ts, name, path in weeklies_sorted[weekly_retention:]:
    if name in protected:
        continue
    remove_pair(path)
PY
}

promote_weekly_if_needed() {
    local iso_week existing weekly_final weekly_sha_final weekly_sha_hex
    iso_week="$(date -u +%GW%V)"
    existing="$(find "$BACKUP_DIR" -maxdepth 1 -type f -name "researchlens_weekly_${iso_week}_*.dump" | head -n 1 || true)"
    if [[ -n "$existing" ]]; then
        return 0
    fi

    WEEKLY_NAME="researchlens_weekly_${iso_week}_${UTC_STAMP}.dump"
    weekly_final="${BACKUP_DIR}/${WEEKLY_NAME}"
    weekly_sha_final="${BACKUP_DIR}/researchlens_weekly_${iso_week}_${UTC_STAMP}.sha256"
    WEEKLY_TMP_DUMP="$(mktemp "${BACKUP_DIR}/.weekly_tmp.XXXXXX.dump")"
    WEEKLY_TMP_SHA="$(mktemp "${BACKUP_DIR}/.weekly_tmp.XXXXXX.sha256")"
    rm -f "$WEEKLY_TMP_DUMP"

    if ! ln "$FINAL_DUMP" "$WEEKLY_TMP_DUMP" 2>/dev/null; then
        cp -p "$FINAL_DUMP" "$WEEKLY_TMP_DUMP"
    fi
    chmod 600 "$WEEKLY_TMP_DUMP"
    weekly_sha_hex="$(sha256sum "$WEEKLY_TMP_DUMP" | awk '{print $1}')"
    printf '%s  %s\n' "$weekly_sha_hex" "$WEEKLY_NAME" > "$WEEKLY_TMP_SHA"
    chmod 600 "$WEEKLY_TMP_SHA"

    mv -f "$WEEKLY_TMP_DUMP" "$weekly_final"
    WEEKLY_TMP_DUMP=""
    mv -f "$WEEKLY_TMP_SHA" "$weekly_sha_final"
    WEEKLY_TMP_SHA=""

    (cd "$BACKUP_DIR" && sha256sum -c "researchlens_weekly_${iso_week}_${UTC_STAMP}.sha256" >/dev/null) \
        || die "Weekly backup checksum verification failed."
    printf 'WEEKLY_CREATED: %s\n' "$WEEKLY_NAME"
}

main() {
    parse_args "$@"

    for cmd in docker flock sha256sum df awk python3 date mktemp ln cp chmod mv rm find head; do
        require_cmd "$cmd"
    done

    [[ "$COMPOSE_PROJECT" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] \
        || die "Invalid COMPOSE_PROJECT: '${COMPOSE_PROJECT}'." 2
    [[ "$DB_SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] \
        || die "Invalid DB_SERVICE: '${DB_SERVICE}'." 2
    require_pos_int "RETENTION_DAYS" "$RETENTION_DAYS"
    require_pos_int "WEEKLY_RETENTION" "$WEEKLY_RETENTION"
    require_pos_int "MIN_FREE_GIB" "$MIN_FREE_GIB"
    require_pos_int "MIN_CONTAINER_FREE_MIB" "$MIN_CONTAINER_FREE_MIB"

    [[ -d "$PROJECT_DIR" ]] || die "PROJECT_DIR does not exist: ${PROJECT_DIR}" 2
    [[ -f "$COMPOSE_FILE" ]] || die "COMPOSE_FILE does not exist: ${COMPOSE_FILE}" 2
    [[ "$(basename "$COMPOSE_FILE")" != "docker-compose.yml" ]] \
        || die "Refusing to use development Compose file: ${COMPOSE_FILE}" 2
    [[ -f "$ENV_FILE" && -r "$ENV_FILE" ]] || die "ENV_FILE is missing or unreadable: ${ENV_FILE}" 2
    [[ -d "$LOCK_DIR" ]] || die "LOCK_DIR does not exist: ${LOCK_DIR}" 2

    # Acquire project-scoped non-blocking lock BEFORE registering failure status trap.
    # Lock contention exits cleanly without touching an active backup's status file.
    LOCK_FILE="${LOCK_DIR}/researchlens-backup-${COMPOSE_PROJECT}.lock"
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        printf 'INFO: Another backup is already running for project %s; exiting without changing status.\n' "$COMPOSE_PROJECT" >&2
        exit 75
    fi
    LOCK_ACQUIRED=1
    trap cleanup_on_exit EXIT

    # Validate production Compose file and target DB service.
    compose_cmd config --services | grep -Fxq "$DB_SERVICE" \
        || die "Service '${DB_SERVICE}' not found in ${COMPOSE_FILE}." 2

    # Check host destination free space using POSIX df -Pk on nearest existing parent.
    local check_path min_free_kib
    check_path="$(nearest_existing_parent "$BACKUP_DIR")"
    AVAILABLE_KIB="$(get_free_kib "$check_path")"
    [[ "$AVAILABLE_KIB" =~ ^[0-9]+$ ]] || die "Failed to determine free space at ${check_path}."
    min_free_kib=$((MIN_FREE_GIB * 1024 * 1024))
    if (( AVAILABLE_KIB < min_free_kib )); then
        mkdir -p "$BACKUP_DIR" 2>/dev/null || true
        chmod 700 "$BACKUP_DIR" 2>/dev/null || true
        die "Insufficient destination disk space at ${check_path}: ${AVAILABLE_KIB} KiB free, need ${min_free_kib} KiB."
    fi

    mkdir -p "$BACKUP_DIR"
    chmod 700 "$BACKUP_DIR"

    # Confirm DB service is running and accepting SQL queries using container env only.
    local running_id
    running_id="$(compose_cmd ps --status running -q "$DB_SERVICE" 2>/dev/null || true)"
    [[ -n "$running_id" ]] || die "Database service '${DB_SERVICE}' is not running in project '${COMPOSE_PROJECT}'."

    compose_cmd exec -T "$DB_SERVICE" sh -euc \
        'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "SELECT 1" >/dev/null' \
        || die "Database service '${DB_SERVICE}' is not accepting PostgreSQL connections."

    # Check container /tmp free space before dumping.
    local container_free_kib min_container_kib
    container_free_kib="$(compose_cmd exec -T "$DB_SERVICE" df -Pk /tmp | awk 'NR==2 {print $4}')"
    [[ "$container_free_kib" =~ ^[0-9]+$ ]] || die "Failed to determine free /tmp space in ${DB_SERVICE} container."
    min_container_kib=$((MIN_CONTAINER_FREE_MIB * 1024))
    if (( container_free_kib < min_container_kib )); then
        die "Insufficient container /tmp space: ${container_free_kib} KiB free, need ${min_container_kib} KiB."
    fi

    UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)_$(printf '%05d' $$)"
    CONTAINER_TMP="/tmp/rl_backup_${UTC_STAMP}.dump"

    if [[ "$BACKUP_TYPE" == "label" ]]; then
        FINAL_NAME="researchlens_label_${BACKUP_LABEL}_${UTC_STAMP}.dump"
        local final_sha_name="researchlens_label_${BACKUP_LABEL}_${UTC_STAMP}.sha256"
    else
        FINAL_NAME="researchlens_daily_${UTC_STAMP}.dump"
        local final_sha_name="researchlens_daily_${UTC_STAMP}.sha256"
    fi
    FINAL_DUMP="${BACKUP_DIR}/${FINAL_NAME}"
    FINAL_SHA="${BACKUP_DIR}/${final_sha_name}"

    HOST_TMP_DUMP="$(mktemp "${BACKUP_DIR}/.backup_tmp.XXXXXX.dump")"
    HOST_TMP_SHA="$(mktemp "${BACKUP_DIR}/.backup_tmp.XXXXXX.sha256")"
    chmod 600 "$HOST_TMP_DUMP" "$HOST_TMP_SHA"

    # Dump and verify archive inside DB container using container-side POSTGRES_USER / POSTGRES_DB.
    compose_cmd exec -T "$DB_SERVICE" sh -euc \
        'umask 077; pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f "$1"; pg_restore --list "$1" >/dev/null' \
        _ "$CONTAINER_TMP" \
        || die "pg_dump or container-side pg_restore --list verification failed."

    # Binary transfer via docker compose cp (no shell redirection).
    compose_cmd cp "${DB_SERVICE}:${CONTAINER_TMP}" "$HOST_TMP_DUMP" \
        || die "Failed to copy backup archive from container via docker compose cp."
    chmod 600 "$HOST_TMP_DUMP"

    # Clean up container temp file right after copy (also covered by trap on failure).
    compose_cmd exec -T "$DB_SERVICE" rm -f "$CONTAINER_TMP" >/dev/null 2>&1 || true
    CONTAINER_TMP=""

    BACKUP_SIZE_BYTES="$(wc -c < "$HOST_TMP_DUMP" | tr -d ' ')"
    [[ "$BACKUP_SIZE_BYTES" =~ ^[1-9][0-9]*$ ]] || die "Backup archive is empty."

    # Compute SHA-256 referencing FINAL basename (never temporary filename).
    SHA256_HEX="$(sha256sum "$HOST_TMP_DUMP" | awk '{print $1}')"
    [[ "$SHA256_HEX" =~ ^[0-9a-f]{64}$ ]] || die "Failed to compute valid SHA-256 checksum."
    printf '%s  %s\n' "$SHA256_HEX" "$FINAL_NAME" > "$HOST_TMP_SHA"
    chmod 600 "$HOST_TMP_SHA"

    # Atomic finalization: dump first, then checksum.
    mv -f "$HOST_TMP_DUMP" "$FINAL_DUMP"
    HOST_TMP_DUMP=""
    mv -f "$HOST_TMP_SHA" "$FINAL_SHA"
    HOST_TMP_SHA=""

    (cd "$BACKUP_DIR" && sha256sum -c "$final_sha_name" >/dev/null) \
        || die "Final SHA-256 verification failed for ${FINAL_NAME}."

    # Weekly promotion & retention run ONLY after successful verified backup.
    if [[ "$BACKUP_TYPE" == "daily" ]]; then
        promote_weekly_if_needed
        prune_backups
    fi

    AVAILABLE_KIB="$(get_free_kib "$BACKUP_DIR")"
    write_status_file "success" ""
    printf 'BACKUP_OK: %s (size=%s sha256=%s)\n' "$FINAL_NAME" "$BACKUP_SIZE_BYTES" "$SHA256_HEX"
}

main "$@"
