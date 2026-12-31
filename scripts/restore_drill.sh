#!/usr/bin/env bash
# ResearchLens — Non-destructive isolated PostgreSQL restore drill (Stage B1).
#
# NEVER restores onto the live production database or touches production volumes.
# Spins up a disposable pgvector/pgvector:pg16 container (--pull=never) with
# unique container/volume/network names, verifies checksum, pg_restore --list,
# full restore, vector extension + cosine-distance query, and exact table counts,
# then cleans up ONLY the resources it created via EXIT trap.

set -Eeuo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
umask 077

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROJECT_DIR="${PROJECT_DIR:-${DEFAULT_PROJECT_DIR}}"
COMPOSE_FILE="${COMPOSE_FILE:-${PROJECT_DIR}/docker-compose.prod.yml}"
BACKUP_DIR="${BACKUP_DIR:-/var/backups/researchlens}"
PROD_DB_NAME="${PROD_DB_NAME:-researchlens}"
DRILL_DB_NAME="${DRILL_DB_NAME:-rl_restore_drill_scratch}"
DRILL_USER="rl_drill"
DRILL_PASS="drill_ephemeral_not_prod"
PG_IMAGE="${PG_IMAGE:-}"

DRILL_CONTAINER=""
DRILL_VOLUME=""
DRILL_NETWORK=""
BACKUP_FILE=""

die() {
    printf 'ERROR: %s\n' "$1" >&2
    exit "${2:-1}"
}

usage() {
    cat <<'EOF'
Usage: restore_drill.sh [BACKUP_FILE]

If BACKUP_FILE is omitted, selects the newest researchlens_*.dump in BACKUP_DIR.
Requires a matching .sha256 file alongside the backup archive.
EOF
}

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1" 127
}

detect_pg_image() {
    if [[ -n "$PG_IMAGE" ]]; then
        printf '%s\n' "$PG_IMAGE"
        return 0
    fi
    [[ -f "$COMPOSE_FILE" ]] || die "COMPOSE_FILE not found: ${COMPOSE_FILE}" 2
    awk '
        /^  db:/ { in_db=1; next }
        in_db && /^  [A-Za-z0-9_-]+:/ { in_db=0 }
        in_db && $1 == "image:" { print $2; exit }
    ' "$COMPOSE_FILE"
}

cleanup_on_exit() {
    local rc=$?
    set +e
    if [[ -n "$DRILL_CONTAINER" ]]; then
        docker rm -f "$DRILL_CONTAINER" >/dev/null 2>&1 || true
    fi
    if [[ -n "$DRILL_NETWORK" ]]; then
        docker network rm "$DRILL_NETWORK" >/dev/null 2>&1 || true
    fi
    if [[ -n "$DRILL_VOLUME" ]]; then
        docker volume rm "$DRILL_VOLUME" >/dev/null 2>&1 || true
    fi
    exit "$rc"
}

wait_for_stable_postgres() {
    local consecutive=0
    local attempts=0
    local max_attempts=60
    while (( attempts < max_attempts )); do
        attempts=$((attempts + 1))
        if docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d postgres -tAc "SELECT 1" >/dev/null 2>&1; then
            consecutive=$((consecutive + 1))
            if (( consecutive >= 3 )); then
                return 0
            fi
        else
            consecutive=0
        fi
        sleep 1
    done
    return 1
}

main() {
    if [[ $# -gt 1 ]]; then
        usage >&2
        exit 2
    fi
    if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
        usage
        exit 0
    fi

    for cmd in docker sha256sum awk grep date head; do
        require_cmd "$cmd"
    done

    # Strict refusal to target production database name.
    [[ "$DRILL_DB_NAME" =~ ^[A-Za-z_][A-Za-z0-9_]{0,62}$ ]] \
        || die "Invalid DRILL_DB_NAME: '${DRILL_DB_NAME}'." 2
    if [[ "$DRILL_DB_NAME" == "$PROD_DB_NAME" || "$DRILL_DB_NAME" == "researchlens" || "$DRILL_DB_NAME" == "postgres" ]]; then
        die "Refusing restore drill: DRILL_DB_NAME ('${DRILL_DB_NAME}') matches a protected database name." 2
    fi

    if [[ $# -eq 1 ]]; then
        BACKUP_FILE="$1"
    else
        [[ -d "$BACKUP_DIR" ]] || die "BACKUP_DIR does not exist: ${BACKUP_DIR}" 2
        BACKUP_FILE="$(
            find "$BACKUP_DIR" -maxdepth 1 -type f -name 'researchlens_*.dump' -printf '%f\n' \
                | sort -r \
                | head -n 1
        )"
        [[ -n "$BACKUP_FILE" ]] || die "No researchlens_*.dump backup found in ${BACKUP_DIR}." 2
        BACKUP_FILE="${BACKUP_DIR}/${BACKUP_FILE}"
    fi

    [[ -f "$BACKUP_FILE" && -r "$BACKUP_FILE" ]] || die "Backup file not found or unreadable: ${BACKUP_FILE}" 2

    local abs_dir base_name sha_name sha_path
    abs_dir="$(cd "$(dirname "$BACKUP_FILE")" && pwd)"
    base_name="$(basename "$BACKUP_FILE")"
    [[ "$base_name" == *.dump ]] || die "Backup file must end with .dump: ${base_name}" 2
    sha_name="${base_name%.dump}.sha256"
    sha_path="${abs_dir}/${sha_name}"

    [[ -f "$sha_path" && -r "$sha_path" ]] || die "Matching checksum file is missing: ${sha_path}" 2
    (cd "$abs_dir" && sha256sum -c "$sha_name") || die "SHA-256 checksum verification failed for ${base_name}."

    PG_IMAGE="$(detect_pg_image)"
    [[ -n "$PG_IMAGE" ]] || die "Could not determine PostgreSQL image from ${COMPOSE_FILE}." 2
    docker image inspect "$PG_IMAGE" >/dev/null 2>&1 \
        || die "PostgreSQL image '${PG_IMAGE}' is not available locally (refusing silent pull)." 2

    # Inspect archive TOC before starting disposable DB (--pull=never, no network).
    docker run --rm --pull=never --network=none \
        -v "${abs_dir}/${base_name}:/backup/target.dump:ro" \
        "$PG_IMAGE" \
        pg_restore --list /backup/target.dump >/dev/null \
        || die "pg_restore --list failed for ${base_name}."
    printf 'TOC_VERIFIED: %s\n' "$base_name"

    local utc_stamp
    utc_stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
    DRILL_CONTAINER="rl_restore_drill_${utc_stamp}"
    DRILL_VOLUME="rl_restore_drill_vol_${utc_stamp}"
    DRILL_NETWORK="rl_restore_drill_net_${utc_stamp}"

    # Refuse any accidental collision with protected production/dev volume prefixes.
    case "$DRILL_VOLUME" in
        pgdata_prod|nlp_model_cache_prod|backend_staticfiles|researchlens_*|rlprod_*)
            die "Refusing to use protected volume name: ${DRILL_VOLUME}" 2
            ;;
    esac

    trap cleanup_on_exit EXIT

    docker network create "$DRILL_NETWORK" >/dev/null
    docker volume create "$DRILL_VOLUME" >/dev/null

    docker run -d --pull=never \
        --name "$DRILL_CONTAINER" \
        --network "$DRILL_NETWORK" \
        -v "${DRILL_VOLUME}:/var/lib/postgresql/data" \
        -v "${abs_dir}/${base_name}:/backup/target.dump:ro" \
        -e "POSTGRES_DB=postgres" \
        -e "POSTGRES_USER=${DRILL_USER}" \
        -e "POSTGRES_PASSWORD=${DRILL_PASS}" \
        "$PG_IMAGE" >/dev/null

    printf 'WAITING_FOR_STABLE_PG: %s\n' "$DRILL_CONTAINER"
    wait_for_stable_postgres || die "Disposable PostgreSQL container failed to reach stable readiness."

    docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d postgres \
        -c "CREATE DATABASE \"${DRILL_DB_NAME}\";" >/dev/null

    docker exec "$DRILL_CONTAINER" pg_restore \
        --no-owner \
        --no-privileges \
        --exit-on-error \
        -U "$DRILL_USER" \
        -d "$DRILL_DB_NAME" \
        /backup/target.dump \
        || die "pg_restore failed against scratch database '${DRILL_DB_NAME}'."
    printf 'RESTORE_OK: %s -> %s\n' "$base_name" "$DRILL_DB_NAME"

    # Verify vector extension exists and record version.
    local ext_version
    ext_version="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
        -tAc "SELECT extversion FROM pg_extension WHERE extname = 'vector';")"
    [[ -n "$ext_version" ]] || die "pgvector extension ('vector') is missing after restore."
    printf 'PGVECTOR_VERSION: %s\n' "$ext_version"

    # Verify actual cosine-distance (<=>) query works on vector(384).
    local cos_zero
    cos_zero="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
        -tAc "SELECT round(((SELECT ('[' || repeat('0,', 383) || '1]')::vector(384)) <=> ('[' || repeat('0,', 383) || '1]')::vector(384))::numeric, 6);")"
    [[ "$cos_zero" == "0.000000" ]] || die "pgvector cosine-distance sanity query failed (got '${cos_zero}')."
    printf 'PGVECTOR_COSINE_SELF_DISTANCE: %s\n' "$cos_zero"

    # Verify ResearchLens tables exist and report row counts.
    local tables=(
        departments
        users
        faculty_profiles
        publications
        publication_authors
        publication_duplicate_decisions
        enrichment_retry_states
        publication_embeddings
        faculty_embeddings
    )
    local tbl exists cnt
    for tbl in "${tables[@]}"; do
        exists="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
            -tAc "SELECT to_regclass('public.${tbl}') IS NOT NULL;")"
        [[ "$exists" == "t" ]] || die "Required table 'public.${tbl}' is missing after restore."
        cnt="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
            -tAc "SELECT count(*) FROM public.\"${tbl}\";")"
        printf 'TABLE_COUNT %s=%s\n' "$tbl" "$cnt"
    done

    # Verify cosine-distance query against restored embedding rows if present.
    local pub_emb_cnt fac_emb_cnt
    pub_emb_cnt="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
        -tAc "SELECT count(*) FROM public.publication_embeddings;")"
    fac_emb_cnt="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
        -tAc "SELECT count(*) FROM public.faculty_embeddings;")"
    if (( pub_emb_cnt > 0 )); then
        local pub_dist
        pub_dist="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
            -tAc "SELECT round((embedding <=> embedding)::numeric, 6) FROM public.publication_embeddings LIMIT 1;")"
        [[ "$pub_dist" == "0.000000" ]] || die "publication_embeddings cosine query failed (got '${pub_dist}')."
        printf 'PGVECTOR_TABLE_QUERY publication_embeddings_self_distance=%s\n' "$pub_dist"
    fi
    if (( fac_emb_cnt > 0 )); then
        local fac_dist
        fac_dist="$(docker exec "$DRILL_CONTAINER" psql -v ON_ERROR_STOP=1 -U "$DRILL_USER" -d "$DRILL_DB_NAME" \
            -tAc "SELECT round((embedding <=> embedding)::numeric, 6) FROM public.faculty_embeddings LIMIT 1;")"
        [[ "$fac_dist" == "0.000000" ]] || die "faculty_embeddings cosine query failed (got '${fac_dist}')."
        printf 'PGVECTOR_TABLE_QUERY faculty_embeddings_self_distance=%s\n' "$fac_dist"
    fi

    printf 'RESTORE_DRILL_OK: %s\n' "$base_name"
}

main "$@"
