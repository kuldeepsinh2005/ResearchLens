"""Phase 4A.5.3 bounded, deterministic repository-wide duplicate discovery service.

Reuses the centralized duplicate matching engine (`duplicate_engine.py`) and persistent
`PublicationDuplicateDecision` workflow (`duplicate_decisions.py`) with UUID keyset
pagination, immutable `scan_started_at` boundaries, strict dry-run mode, and explicit
automated scan provenance (`reported_by=None`, `origin="REPOSITORY_SCAN"`).

No Redis, Celery, background workers, offset pagination, or new database tables.

Known limitation (accepted MVP trade-off):
    Per-source candidate retrieval uses the existing `MAX_CANDIDATES = 100` database-level
    limit from `duplicate_engine.py`. Because candidate retrieval is bounded and may be
    asymmetric above 100 hits, lower-UUID pair ownership can miss a pair when the higher-UUID
    publication retrieves the lower-UUID publication but the lower-UUID publication does not
    retrieve the higher-UUID publication within its top-100 candidates. Repository-wide
    duplicate discovery is therefore bounded and best-effort rather than mathematically
    exhaustive.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from django.core import signing
from django.db import IntegrityError
from django.utils.dateparse import parse_datetime
from rest_framework.exceptions import NotFound, ValidationError

from .duplicate_decisions import canonicalize_pair_uuids, report_duplicate_pair
from .duplicate_engine import (
    evaluate_publication_pair,
    retrieve_duplicate_candidates,
)
from .models import (
    DuplicateWorkflowStatus,
    Publication,
    PublicationDuplicateDecision,
)

logger = logging.getLogger(__name__)

DEFAULT_SCAN_BATCH_SIZE = 50
MAX_SCAN_BATCH_SIZE = 200
MAX_DRY_RUN_PREVIEW_ITEMS = 50
MAX_SCAN_ERRORS = 50
_CONTINUATION_TOKEN_SALT = "publications.duplicate_scan.v1"

_MATCHING_TIERS = (
    "EXACT_DOI_MATCH",
    "STRONG_BIBLIOGRAPHIC_MATCH",
    "FUZZY_DUPLICATE_CANDIDATE",
)


def _parse_uuid_param(value: Any, field_name: str) -> uuid.UUID | None:
    if value is None or value == "":
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value).strip())
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValidationError({field_name: f"Invalid UUID value for '{field_name}'."}) from exc


def _parse_datetime_param(value: Any, field_name: str) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        parsed = parse_datetime(value.strip())
        if parsed is None:
            raise ValidationError(
                {field_name: f"Invalid ISO-8601 timestamp for '{field_name}'."}
            )
        dt = parsed
    else:
        raise ValidationError(
            {field_name: f"Invalid timestamp type for '{field_name}'."}
        )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_batch_size(limit: Any) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValidationError({"limit": "limit must be an integer."})
    if limit < 1 or limit > MAX_SCAN_BATCH_SIZE:
        raise ValidationError(
            {"limit": f"limit must be between 1 and {MAX_SCAN_BATCH_SIZE}."}
        )
    return limit


def _publication_to_candidate_dict(pub: Publication) -> dict[str, Any]:
    """Convert a prefetched Publication row into the engine's candidate dict format."""
    return {
        "title": pub.title,
        "doi": pub.doi,
        "normalized_doi": pub.normalized_doi,
        "normalized_title": pub.normalized_title,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "authors": [
            {"author_name": a.author_name}
            for a in sorted(pub.authors.all(), key=lambda a: a.author_position)
        ],
    }


def _sign_continuation_token(
    *,
    scan_run_id: str,
    scan_started_at: str,
    updated_after: str | None,
    dry_run: bool,
) -> str:
    payload = {
        "scan_run_id": scan_run_id,
        "scan_started_at": scan_started_at,
        "updated_after": updated_after,
        "dry_run": dry_run,
    }
    return signing.dumps(payload, salt=_CONTINUATION_TOKEN_SALT, compress=False)


def _verify_continuation_token(
    token: Any,
    *,
    scan_run_id: str,
    scan_started_at: str,
    updated_after: str | None,
    dry_run: bool,
) -> None:
    if not isinstance(token, str) or not token.strip():
        raise ValidationError(
            {"continuation_token": "continuation_token is required when continuing a scan with after_id."}
        )
    try:
        payload = signing.loads(token.strip(), salt=_CONTINUATION_TOKEN_SALT)
    except signing.BadSignature as exc:
        raise ValidationError(
            {"continuation_token": "Invalid or tampered continuation_token."}
        ) from exc
    if not isinstance(payload, dict):
        raise ValidationError({"continuation_token": "Invalid continuation_token payload."})

    errors: dict[str, str] = {}
    if payload.get("scan_run_id") != scan_run_id:
        errors["scan_run_id"] = "scan_run_id does not match the original scan run."
    if payload.get("scan_started_at") != scan_started_at:
        errors["scan_started_at"] = "scan_started_at does not match the original scan boundary."
    if payload.get("updated_after") != updated_after:
        if payload.get("updated_after") is None and updated_after is not None:
            errors["updated_after"] = (
                "updated_after cannot be introduced on a continuation of a full scan."
            )
        elif payload.get("updated_after") is not None and updated_after is None:
            errors["updated_after"] = (
                "updated_after is required when continuing an incremental scan."
            )
        else:
            errors["updated_after"] = (
                "updated_after must match the original scan value across continuation batches."
            )
    token_dry_run = payload.get("dry_run")
    if not isinstance(token_dry_run, bool) or token_dry_run is not dry_run:
        errors["dry_run"] = (
            "dry_run must match the original scan mode across continuation batches."
        )
    if errors:
        raise ValidationError(errors)


def scan_repository_duplicates(
    *,
    after_id: Any = None,
    limit: int = DEFAULT_SCAN_BATCH_SIZE,
    updated_after: Any = None,
    scan_started_at: Any = None,
    scan_run_id: Any = None,
    continuation_token: Any = None,
    dry_run: bool = False,
    initiated_by_user=None,
) -> dict[str, Any]:
    """Run one bounded, deterministic batch of repository-wide duplicate candidate discovery.

    Uses UUID keyset pagination (`id > after_id`, `ORDER BY id ASC`) bounded by an
    immutable `scan_started_at` timestamp (`created_at <= scan_started_at`).
    """
    if not isinstance(dry_run, bool):
        raise ValidationError({"dry_run": "dry_run must be a boolean."})

    batch_size = _validate_batch_size(limit)
    after_uuid = _parse_uuid_param(after_id, "after_id")

    parsed_run_uuid = _parse_uuid_param(scan_run_id, "scan_run_id")
    parsed_scan_started = _parse_datetime_param(scan_started_at, "scan_started_at")
    updated_after_dt = _parse_datetime_param(updated_after, "updated_after")
    updated_after_iso = updated_after_dt.isoformat() if updated_after_dt else None

    # Continuation batches must preserve the original scan metadata — never silently regenerate.
    if after_uuid is not None:
        missing_meta: dict[str, str] = {}
        if parsed_run_uuid is None:
            missing_meta["scan_run_id"] = (
                "scan_run_id is required when continuing a scan with after_id."
            )
        if parsed_scan_started is None:
            missing_meta["scan_started_at"] = (
                "scan_started_at is required when continuing a scan with after_id."
            )
        if not isinstance(continuation_token, str) or not continuation_token.strip():
            missing_meta["continuation_token"] = (
                "continuation_token is required when continuing a scan with after_id."
            )
        if missing_meta:
            raise ValidationError(missing_meta)

    run_uuid = parsed_run_uuid or uuid.uuid4()
    scan_run_id_str = str(run_uuid)

    scan_started_dt = parsed_scan_started or datetime.now(timezone.utc)
    scan_started_iso = scan_started_dt.isoformat()

    if after_uuid is not None:
        _verify_continuation_token(
            continuation_token,
            scan_run_id=scan_run_id_str,
            scan_started_at=scan_started_iso,
            updated_after=updated_after_iso,
            dry_run=dry_run,
        )
        active_token = continuation_token.strip()
    else:
        active_token = _sign_continuation_token(
            scan_run_id=scan_run_id_str,
            scan_started_at=scan_started_iso,
            updated_after=updated_after_iso,
            dry_run=dry_run,
        )

    qs = (
        Publication.objects.prefetch_related("authors")
        .filter(created_at__lte=scan_started_dt)
        .order_by("id")
    )
    if after_uuid is not None:
        qs = qs.filter(id__gt=after_uuid)
    if updated_after_dt is not None:
        qs = qs.filter(updated_at__gte=updated_after_dt)

    rows = list(qs[: batch_size + 1])
    has_more = len(rows) > batch_size
    publications = rows[:batch_size]

    seen_pairs: set[tuple[uuid.UUID, uuid.UUID]] = set()
    pairs_evaluated = 0
    created_count = 0
    refreshed_count = 0
    would_create_count = 0
    would_refresh_count = 0
    preserved_count = 0
    skipped_count = 0
    error_count = 0
    preview: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for source_pub in publications:
        source_dict = _publication_to_candidate_dict(source_pub)
        candidates = retrieve_duplicate_candidates(
            source_dict,
            exclude_publication_id=source_pub.id,
            created_at_lte=scan_started_dt,
        )
        for cand_pub in candidates:
            if cand_pub.id == source_pub.id:
                skipped_count += 1
                continue

            low_uuid, high_uuid = canonicalize_pair_uuids(source_pub.id, cand_pub.id)
            # Deterministic cross-batch ownership: lower UUID owns the unordered pair.
            # For incremental scans (`updated_after`), allow higher UUID to process only if
            # the lower UUID was not updated within the incremental window.
            if source_pub.id != low_uuid and (
                updated_after_dt is None or cand_pub.updated_at >= updated_after_dt
            ):
                skipped_count += 1
                continue

            pair_key = (low_uuid, high_uuid)
            if pair_key in seen_pairs:
                skipped_count += 1
                continue
            seen_pairs.add(pair_key)

            pair_eval = evaluate_publication_pair(source_dict, cand_pub)
            tier = pair_eval["tier"]
            if tier not in _MATCHING_TIERS:
                skipped_count += 1
                continue

            pairs_evaluated += 1
            existing = (
                PublicationDuplicateDecision.objects.filter(
                    publication_a_uuid=low_uuid,
                    publication_b_uuid=high_uuid,
                )
                .only("id", "decision", "workflow_status")
                .first()
            )

            if dry_run:
                if existing is None:
                    would_create_count += 1
                    planned_action = "WOULD_CREATE"
                elif existing.workflow_status == DuplicateWorkflowStatus.PENDING:
                    would_refresh_count += 1
                    planned_action = "WOULD_REFRESH"
                else:
                    preserved_count += 1
                    planned_action = "WOULD_PRESERVE"

                if len(preview) < MAX_DRY_RUN_PREVIEW_ITEMS:
                    preview.append(
                        {
                            "publication_a_uuid": str(low_uuid),
                            "publication_b_uuid": str(high_uuid),
                            "classification": tier,
                            "existing_decision": existing.decision if existing else None,
                            "existing_workflow_status": (
                                existing.workflow_status if existing else None
                            ),
                            "planned_action": planned_action,
                        }
                    )
                continue

            try:
                _decision_obj, created = report_duplicate_pair(
                    publication_a_id=low_uuid,
                    publication_b_id=high_uuid,
                    actor_user=None,
                    notes="",
                    discovery_origin="REPOSITORY_SCAN",
                    scan_run_id=scan_run_id_str,
                    scan_started_at=scan_started_iso,
                    initiated_by_user=initiated_by_user,
                )
            except NotFound:
                error_count += 1
                if len(errors) < MAX_SCAN_ERRORS:
                    errors.append(
                        {
                            "publication_a_uuid": str(low_uuid),
                            "publication_b_uuid": str(high_uuid),
                            "code": "PUBLICATION_NOT_FOUND",
                            "error": "One or both publications are no longer available.",
                        }
                    )
                continue
            except (ValidationError, IntegrityError):
                error_count += 1
                logger.warning(
                    "Duplicate scan pair conflict/validation error for (%s, %s) in run %s",
                    low_uuid,
                    high_uuid,
                    scan_run_id_str,
                )
                if len(errors) < MAX_SCAN_ERRORS:
                    errors.append(
                        {
                            "publication_a_uuid": str(low_uuid),
                            "publication_b_uuid": str(high_uuid),
                            "code": "PAIR_CONFLICT",
                            "error": "Could not record pair due to a validation or concurrency conflict.",
                        }
                    )
                continue
            except Exception:
                error_count += 1
                logger.exception(
                    "Unexpected error while scanning duplicate pair (%s, %s) in run %s",
                    low_uuid,
                    high_uuid,
                    scan_run_id_str,
                )
                if len(errors) < MAX_SCAN_ERRORS:
                    errors.append(
                        {
                            "publication_a_uuid": str(low_uuid),
                            "publication_b_uuid": str(high_uuid),
                            "code": "INTERNAL_ERROR",
                            "error": "Unexpected error while processing duplicate candidate pair.",
                        }
                    )
                continue

            if created:
                created_count += 1
            elif existing is not None and existing.workflow_status == DuplicateWorkflowStatus.PENDING:
                refreshed_count += 1
            else:
                preserved_count += 1

    last_processed_id = str(publications[-1].id) if publications else None
    next_cursor = last_processed_id if has_more else None

    return {
        "scan_run_id": scan_run_id_str,
        "scan_started_at": scan_started_iso,
        "continuation_token": active_token,
        "dry_run": dry_run,
        "limit": batch_size,
        "after_id": str(after_uuid) if after_uuid is not None else None,
        "updated_after": updated_after_iso,
        "scanned_count": len(publications),
        "pairs_evaluated": pairs_evaluated,
        "created_count": created_count,
        "refreshed_count": refreshed_count,
        "would_create_count": would_create_count,
        "would_refresh_count": would_refresh_count,
        "preserved_count": preserved_count,
        "skipped_count": skipped_count,
        "error_count": error_count,
        "errors_truncated": error_count > len(errors),
        "last_processed_id": last_processed_id,
        "next_cursor": next_cursor,
        "has_more": has_more,
        "preview": preview if dry_run else [],
        "preview_truncated": dry_run and pairs_evaluated > len(preview),
        "errors": errors,
    }
