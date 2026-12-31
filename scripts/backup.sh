#!/usr/bin/env bash
# ResearchLens — Automated PostgreSQL backup script (Stage B1).
#
# Creates a custom-format pg_dump (-Fc) archive including pgvector embeddings,
# verifies it with pg_restore --list, writes a final-basename SHA-256 checksum,
# performs integrity-aware weekly promotion and retention, and atomically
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
LOCK_DIR="${LOCK_DIR:-/run/lock/researchlens}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
WEEKLY_RETENTION="${WEEKLY_RETENTION:-4}"
MIN_FREE_GIB="${MIN_FREE_GIB:-2}"
MIN_CONTAINER_FREE_MIB="${MIN_CONTAINER_FREE_MIB:-512}"
PG_IMAGE="${PG_IMAGE:-}"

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
WARNINGS_FILE=""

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

detect_pg_image() {
    if [[ -n "$PG_IMAGE" ]]; then
        printf '%s\n' "$PG_IMAGE"
        return 0
    fi
    [[ -f "$COMPOSE_FILE" ]] || die "COMPOSE_FILE not found: ${COMPOSE_FILE}" 2
    awk -v svc="$DB_SERVICE" '
        $0 == "  " svc ":" { in_db=1; next }
        in_db && /^  [A-Za-z0-9_-]+:/ { in_db=0 }
        in_db && $1 == "image:" { print $2; exit }
    ' "$COMPOSE_FILE"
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

validate_lock_dir() {
    [[ -e "$LOCK_DIR" ]] || die "LOCK_DIR does not exist: ${LOCK_DIR}. Install tmpfiles config or create it with mode 0700." 2
    [[ ! -L "$LOCK_DIR" ]] || die "Refusing symlinked LOCK_DIR: ${LOCK_DIR}" 2
    [[ -d "$LOCK_DIR" ]] || die "LOCK_DIR is not a directory: ${LOCK_DIR}" 2
    [[ -w "$LOCK_DIR" ]] || die "LOCK_DIR is not writable by invoking user ($(id -un)): ${LOCK_DIR}" 2

    local owner_uid dir_mode
    owner_uid="$(stat -c '%u' "$LOCK_DIR")"
    dir_mode="$(stat -c '%a' "$LOCK_DIR")"
    if [[ "$owner_uid" != "$(id -u)" ]]; then
        die "LOCK_DIR (${LOCK_DIR}) is owned by uid ${owner_uid}, expected uid $(id -u)." 2
    fi
    if (( (8#${dir_mode} & 8#0022) != 0 )); then
        die "LOCK_DIR (${LOCK_DIR}) has unsafe group/other write permissions (${dir_mode}); expected 0700." 2
    fi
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
    RL_WARNINGS_FILE="$WARNINGS_FILE" \
    python3 - "$status_tmp" <<'PY' || { rm -f "$status_tmp"; return 0; }
import json, os, sys

def opt_str(k):
    v = os.environ.get(k, "")
    return v if v != "" else None

def opt_int(k):
    v = os.environ.get(k, "")
    return int(v) if v.isdigit() else None

warnings = []
wf = os.environ.get("RL_WARNINGS_FILE", "")
if wf and os.path.isfile(wf):
    with open(wf, "r", encoding="utf-8") as fh:
        warnings = list(dict.fromkeys(line.rstrip("\n") for line in fh if line.strip()))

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
    "integrity_warnings": warnings,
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

    [[ -n "$WARNINGS_FILE" ]] && rm -f "$WARNINGS_FILE"
    exit "$rc"
}

run_maintenance_after_backup() {
    # Performs integrity-aware weekly promotion check and retention pruning.
    # Exits non-zero ONLY on infrastructure/tooling errors (e.g. Docker/image missing),
    # never deleting any archive when validity cannot be established.
    # Older corrupt archives are preserved and recorded in WARNINGS_FILE without
    # turning a successful new backup into status=failed.
    local iso_week="$1"
    local weekly_out

    weekly_out="$(
        BACKUP_DIR="$BACKUP_DIR" \
        PG_IMAGE="$PG_IMAGE" \
        ISO_WEEK="$iso_week" \
        RETENTION_DAYS="$RETENTION_DAYS" \
        WEEKLY_RETENTION="$WEEKLY_RETENTION" \
        CURRENT_FINAL="$FINAL_NAME" \
        WARNINGS_FILE="$WARNINGS_FILE" \
        UTC_STAMP="$UTC_STAMP" \
        python3 - <<'PY'
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

backup_dir = Path(os.environ["BACKUP_DIR"])
pg_image = os.environ["PG_IMAGE"]
iso_week = os.environ["ISO_WEEK"]
retention_days = int(os.environ["RETENTION_DAYS"])
weekly_retention = int(os.environ["WEEKLY_RETENTION"])
current_final = os.environ["CURRENT_FINAL"]
warnings_path = Path(os.environ["WARNINGS_FILE"])

DAILY_RE = re.compile(r"^researchlens_daily_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")
WEEKLY_RE = re.compile(r"^researchlens_weekly_(\d{4}W\d{2})_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")
LABEL_RE = re.compile(r"^researchlens_label_([A-Za-z0-9][A-Za-z0-9_-]{0,47})_(\d{8}T\d{6}Z)(?:_[A-Za-z0-9]+)?\.dump$")
SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")

TYPE_RANK = {"daily": 1, "weekly": 2, "label": 3}

INFRA_MARKERS = (
    "docker:",
    "cannot connect to the docker daemon",
    "is the docker daemon running",
    "error response from daemon",
    "unable to find image",
    "no such image",
    "pull access denied",
    "permission denied",
    "oci runtime",
    "failed to create",
    "failed to start",
    "connection refused",
)

NON_CORRUPTION_PG_RESTORE_MARKERS = (
    "could not open input file",
    "no such file or directory",
    "input/output error",
    "cannot allocate memory",
    "out of memory",
    "too many open files",
    "device or resource busy",
)

warnings = []
def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"WARN: {msg}", file=sys.stderr)

def flush_warnings() -> None:
    if warnings:
        with warnings_path.open("a", encoding="utf-8") as fh:
            for msg in warnings:
                fh.write(msg + "\n")

def parse_ts(raw: str):
    try:
        return datetime.datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return None

def parse_iso_week(raw: str):
    if len(raw) != 7 or raw[4] != "W":
        return None
    try:
        iso_year = int(raw[:4])
        iso_week = int(raw[5:7])
        datetime.date.fromisocalendar(iso_year, iso_week, 1)
    except ValueError:
        return None
    return iso_year, iso_week

def validate_weekly_iso_week(iso_str: str, ts: datetime.datetime) -> tuple[bool, str]:
    parsed = parse_iso_week(iso_str)
    if parsed is None:
        return False, f"invalid ISO week '{iso_str}'"
    expected_year, expected_week = parsed
    actual_iso = ts.isocalendar()
    actual_year, actual_week = actual_iso[0], actual_iso[1]
    if (actual_year, actual_week) != (expected_year, expected_week):
        return False, (
            f"ISO week mismatch: filename declares {expected_year:04d}W{expected_week:02d}, "
            f"UTC timestamp belongs to {actual_year:04d}W{actual_week:02d}"
        )
    return True, ""

def classify_pg_restore_result(returncode: int, stderr_text: str) -> tuple[str, str]:
    """Classify docker/pg_restore --list outcome conservatively.

    Returns ('valid'|'invalid'|'infra_error', reason).
    Only demonstrably pg_restore-reported archive corruption is classified as 'invalid';
    ambiguous exit codes and infrastructure/IO errors are treated as 'infra_error'.
    """
    if returncode == 0:
        return "valid", ""

    err_txt = (stderr_text or "").strip()
    err_low = err_txt.lower()

    if returncode in (125, 126, 127) or returncode < 0 or returncode >= 128:
        return "infra_error", err_txt or f"docker exited {returncode}"
    if any(marker in err_low for marker in INFRA_MARKERS):
        return "infra_error", err_txt or f"docker exited {returncode}"

    has_pg_restore_line = any(
        ln.lstrip().lower().startswith("pg_restore:")
        for ln in err_txt.splitlines()
    )
    if has_pg_restore_line and not any(marker in err_low for marker in NON_CORRUPTION_PG_RESTORE_MARKERS):
        return "invalid", f"pg_restore --list failed: {err_txt}"

    return "infra_error", err_txt or f"ambiguous exit {returncode} without pg_restore archive error"

def check_infra_ready() -> None:
    try:
        r = subprocess.run(
            ["docker", "image", "inspect", pg_image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        print(f"ERROR: Docker image check failed for {pg_image}: {exc}", file=sys.stderr)
        flush_warnings()
        raise SystemExit(20)
    if r.returncode != 0:
        print(
            f"ERROR: PostgreSQL image '{pg_image}' is not available locally; "
            "skipping promotion/pruning without deleting backups.",
            file=sys.stderr,
        )
        flush_warnings()
        raise SystemExit(20)

def validate_checksum_strict(dump_path: Path):
    sha_path = dump_path.with_name(dump_path.name[:-5] + ".sha256")
    if sha_path.is_symlink() or not sha_path.is_file():
        return False, "missing or non-regular checksum file"
    try:
        raw = sha_path.read_text(encoding="utf-8")
    except Exception as exc:
        return False, f"unreadable checksum file ({exc})"
    lines = [ln.rstrip("\r\n") for ln in raw.splitlines() if ln.strip() != ""]
    if len(lines) != 1:
        return False, f"malformed checksum file (expected 1 non-empty line, got {len(lines)})"
    m = SHA_LINE_RE.match(lines[0])
    if not m:
        return False, "malformed checksum line format"
    target_name = m.group(2)
    if "/" in target_name or "\\" in target_name or ".." in target_name.split("/") or target_name != dump_path.name:
        return False, f"checksum target mismatch or unsafe path ({target_name!r})"
    try:
        proc = subprocess.run(
            ["sha256sum", "-c", sha_path.name],
            cwd=str(backup_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return False, f"sha256sum execution failed ({exc})"
    if proc.returncode != 0:
        return False, "SHA-256 checksum mismatch"
    return True, ""

validation_cache: dict[str, tuple[str, str]] = {}
if current_final:
    validation_cache[current_final] = ("valid", "")

def validate_archive(dump_path: Path) -> tuple[str, str]:
    """Return ('valid'|'invalid'|'infra_error', reason)."""
    name = dump_path.name
    if name in validation_cache:
        return validation_cache[name]

    if dump_path.is_symlink() or not dump_path.is_file():
        res = ("invalid", "not a regular non-symlink file")
        validation_cache[name] = res
        return res

    ok_sha, reason = validate_checksum_strict(dump_path)
    if not ok_sha:
        res = ("invalid", reason)
        validation_cache[name] = res
        return res

    try:
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "--pull=never", "--network=none",
                "-v", f"{dump_path}:/backup/target.dump:ro",
                pg_image,
                "pg_restore", "--list", "/backup/target.dump",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        res = ("infra_error", f"docker pg_restore timed out after {exc.timeout}s")
        validation_cache[name] = res
        return res
    except Exception as exc:
        res = ("infra_error", f"docker pg_restore execution failed ({exc})")
        validation_cache[name] = res
        return res

    res = classify_pg_restore_result(proc.returncode, proc.stderr or "")
    validation_cache[name] = res
    return res

def scan_candidates():
    dailies, weeklies, labels = [], [], []
    for entry in backup_dir.iterdir():
        name = entry.name
        if name.startswith(".") or name == "last_backup_status.json":
            continue
        if entry.is_symlink() or not entry.is_file():
            continue
        m = DAILY_RE.match(name)
        if m:
            ts = parse_ts(m.group(1))
            if ts is None:
                warn(f"Ignoring daily backup with invalid UTC timestamp: {name}")
                continue
            dailies.append((ts, TYPE_RANK["daily"], name, entry, None))
            continue
        m = WEEKLY_RE.match(name)
        if m:
            iso_str = m.group(1)
            ts = parse_ts(m.group(2))
            if ts is None:
                warn(f"Ignoring weekly backup with invalid UTC timestamp: {name}")
                continue
            ok_iso, iso_reason = validate_weekly_iso_week(iso_str, ts)
            if not ok_iso:
                warn(f"Preserving weekly backup with invalid ISO week metadata: {name} ({iso_reason})")
                continue
            weeklies.append((ts, TYPE_RANK["weekly"], name, entry, iso_str))
            continue
        m = LABEL_RE.match(name)
        if m:
            ts = parse_ts(m.group(2))
            if ts is None:
                warn(f"Ignoring labelled backup with invalid UTC timestamp: {name}")
                continue
            labels.append((ts, TYPE_RANK["label"], name, entry, m.group(1)))
            continue
        if name.startswith("researchlens_weekly_") and name.endswith(".dump"):
            warn(f"Preserving malformed weekly backup filename: {name}")
    return dailies, weeklies, labels

def abort_infra(reason: str) -> None:
    print(f"ERROR: Validation infrastructure failure (no backups deleted): {reason}", file=sys.stderr)
    flush_warnings()
    raise SystemExit(20)

check_infra_ready()

mode = os.environ.get("PHASE", "all")
dailies, weeklies, labels = scan_candidates()

if mode == "check_weekly":
    # Inspect ALL weekly candidates for current ISO week.
    matches = sorted(
        [item for item in weeklies if item[4] == iso_week],
        key=lambda x: (x[0], x[1], x[2]),
        reverse=True,
    )
    for _ts, _rank, name, path, _wk in matches:
        status, reason = validate_archive(path)
        if status == "infra_error":
            abort_infra(reason)
        if status == "valid":
            flush_warnings()
            print(f"VALID_WEEKLY_EXISTS:{name}")
            raise SystemExit(0)
        warn(f"Preserving invalid weekly candidate for {iso_week}: {name} ({reason})")
    flush_warnings()
    print("WEEKLY_NEEDED")
    raise SystemExit(0)

# Phase: prune
all_candidates = sorted(dailies + weeklies + labels, key=lambda x: (x[0], x[1], x[2]), reverse=True)
newest_valid_overall = None
for _ts, _rank, name, path, _meta in all_candidates:
    status, reason = validate_archive(path)
    if status == "infra_error":
        abort_infra(reason)
    if status == "valid":
        newest_valid_overall = name
        break
    warn(f"Preserving invalid backup candidate: {name} ({reason})")

if newest_valid_overall is None:
    warn("No valid backup anchor found; skipping retention pruning to protect existing files.")
    flush_warnings()
    raise SystemExit(0)

protected = {newest_valid_overall}
if current_final:
    protected.add(current_final)
current_weekly = os.environ.get("CURRENT_WEEKLY", "")
if current_weekly:
    protected.add(current_weekly)

cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=retention_days)

def remove_pair(dump_path: Path) -> None:
    sha_path = dump_path.with_name(dump_path.name[:-5] + ".sha256")
    dump_path.unlink(missing_ok=True)
    if sha_path.exists() and not sha_path.is_symlink():
        sha_path.unlink(missing_ok=True)
    print(f"PRUNED: {dump_path.name}")

# Validate ALL candidate deletions first so an infra_error anywhere during retention
# aborts before deleting any existing dump or checksum.
pairs_to_prune: list[Path] = []

# Daily retention: preserve newest valid overall, current, and any invalid archive.
for ts, _rank, name, path, _meta in sorted(dailies, key=lambda x: (x[0], x[2])):
    if name in protected:
        continue
    if ts < cutoff:
        status, reason = validate_archive(path)
        if status == "infra_error":
            abort_infra(reason)
        if status == "invalid":
            warn(f"Preserving invalid daily backup past retention: {name} ({reason})")
            continue
        pairs_to_prune.append(path)

# Weekly retention: count ONLY valid weekly archives; preserve invalid archives without consuming slots.
valid_weeklies_kept = 0
for ts, _rank, name, path, _wk in sorted(weeklies, key=lambda x: (x[0], x[2]), reverse=True):
    status, reason = validate_archive(path)
    if status == "infra_error":
        abort_infra(reason)
    if status == "invalid":
        warn(f"Preserving invalid weekly backup: {name} ({reason})")
        continue
    if valid_weeklies_kept < weekly_retention or name in protected:
        valid_weeklies_kept += 1
        continue
    pairs_to_prune.append(path)

for path in pairs_to_prune:
    remove_pair(path)

flush_warnings()
PY
    )" || return $?

    printf '%s\n' "$weekly_out"
}

iso_week_from_utc_stamp() {
    local stamp="$1"
    local ts_part="${stamp%%_*}"
    RL_TS_PART="$ts_part" python3 - <<'PY'
import datetime, os, sys
raw = os.environ["RL_TS_PART"]
try:
    ts = datetime.datetime.strptime(raw, "%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc)
except ValueError:
    print(f"Invalid UTC timestamp prefix: {raw!r}", file=sys.stderr)
    raise SystemExit(1)
iso_year, iso_week, _iso_day = ts.isocalendar()
print(f"{iso_year:04d}W{iso_week:02d}")
PY
}

promote_weekly_if_needed() {
    local iso_week="$1"
    local check_out weekly_base weekly_final weekly_sha_final weekly_sha_hex suffix=0

    check_out="$(PHASE=check_weekly run_maintenance_after_backup "$iso_week")" \
        || die "Integrity check for weekly promotion failed; no existing backups were deleted."
    if grep -q '^VALID_WEEKLY_EXISTS:' <<<"$check_out"; then
        return 0
    fi

    weekly_base="researchlens_weekly_${iso_week}_${UTC_STAMP}"
    while [[ -e "${BACKUP_DIR}/${weekly_base}.dump" || -e "${BACKUP_DIR}/${weekly_base}.sha256" ]]; do
        suffix=$((suffix + 1))
        weekly_base="researchlens_weekly_${iso_week}_${UTC_STAMP}r${suffix}"
    done

    WEEKLY_NAME="${weekly_base}.dump"
    weekly_final="${BACKUP_DIR}/${WEEKLY_NAME}"
    weekly_sha_final="${BACKUP_DIR}/${weekly_base}.sha256"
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

    (cd "$BACKUP_DIR" && sha256sum -c "${weekly_base}.sha256" >/dev/null) \
        || die "Weekly backup checksum verification failed."
    printf 'WEEKLY_CREATED: %s\n' "$WEEKLY_NAME"
}

prune_backups() {
    local iso_week="$1"
    PHASE=prune CURRENT_WEEKLY="$WEEKLY_NAME" run_maintenance_after_backup "$iso_week" \
        || die "Integrity-aware retention failed due to validation infrastructure error; no existing backups were deleted."
}

main() {
    parse_args "$@"

    for cmd in docker flock sha256sum df awk python3 date mktemp ln cp chmod mv rm stat id grep wc tr; do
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

    # Persistent lock directory check (must exist, not be a symlink, owned by invoking user, no g+w/o+w).
    validate_lock_dir
    LOCK_FILE="${LOCK_DIR}/researchlens-backup-${COMPOSE_PROJECT}.lock"
    [[ ! -L "$LOCK_FILE" ]] || die "Refusing symlinked lock file: ${LOCK_FILE}" 2

    # Acquire project-scoped non-blocking lock BEFORE registering failure status trap.
    # Lock contention exits cleanly without touching an active backup's status file.
    exec 9>>"$LOCK_FILE"
    chmod 600 "$LOCK_FILE" || true
    if ! flock -n 9; then
        printf 'INFO: Another backup is already running for project %s; exiting without changing status.\n' "$COMPOSE_PROJECT" >&2
        exit 75
    fi
    LOCK_ACQUIRED=1
    WARNINGS_FILE="$(mktemp)"
    trap cleanup_on_exit EXIT

    # Validate production Compose file and target DB service.
    compose_cmd config --services | grep -Fxq "$DB_SERVICE" \
        || die "Service '${DB_SERVICE}' not found in ${COMPOSE_FILE}." 2

    PG_IMAGE="$(detect_pg_image)"
    [[ -n "$PG_IMAGE" ]] || die "Could not determine PostgreSQL image from ${COMPOSE_FILE}." 2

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
    BACKUP_ISO_WEEK="$(iso_week_from_utc_stamp "$UTC_STAMP")" \
        || die "Failed to derive ISO week from backup timestamp '${UTC_STAMP}'."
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

    # Integrity-aware weekly promotion & retention run ONLY after new backup passes verification.
    if [[ "$BACKUP_TYPE" == "daily" ]]; then
        promote_weekly_if_needed "$BACKUP_ISO_WEEK"
        prune_backups "$BACKUP_ISO_WEEK"
    fi

    AVAILABLE_KIB="$(get_free_kib "$BACKUP_DIR")"
    write_status_file "success" ""
    printf 'BACKUP_OK: %s (size=%s sha256=%s)\n' "$FINAL_NAME" "$BACKUP_SIZE_BYTES" "$SHA256_HEX"
}

main "$@"
