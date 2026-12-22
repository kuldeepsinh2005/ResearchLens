"""Phase 4A.4.3 transactional service layer for persistent PublicationDuplicateDecision records.

Global lock ordering enforced across every operation:
  1. Publication rows ordered by id.
  2. PublicationDuplicateDecision rows ordered by id.
  3. PublicationAuthor rows ordered by (author_position, created_at, id).

All decision-history mutations go through model `.save()` so strict unchanged-prefix
append-only validation and database CheckConstraints are always enforced.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from django.db import IntegrityError, transaction
from django.db.models import Q
from rest_framework.exceptions import NotFound, ValidationError

from .duplicate_engine import build_comparison_evidence, evaluate_publication_pair
from .models import (
    ApprovalStatus,
    DuplicateDecision,
    DuplicateWorkflowStatus,
    Publication,
    PublicationDuplicateDecision,
)
from .services import _get_constraint_name

MAX_LOCK_ATTEMPTS = 5
MAX_CANONICAL_CHAIN_DEPTH = 20

_UNRESOLVED_DECISIONS = (
    DuplicateDecision.NEEDS_REVIEW,
    DuplicateDecision.REOPENED,
    DuplicateDecision.DEFERRED,
)
_PENDING_DECISIONS = (
    DuplicateDecision.NEEDS_REVIEW,
    DuplicateDecision.REOPENED,
)
_RESOLVED_DECISIONS = (
    DuplicateDecision.CONFIRMED_DISTINCT,
    DuplicateDecision.CONFIRMED_DUPLICATE,
    DuplicateDecision.SUPERSEDED,
)
_MATCHING_TIERS = (
    "EXACT_DOI_MATCH",
    "STRONG_BIBLIOGRAPHIC_MATCH",
    "FUZZY_DUPLICATE_CANDIDATE",
)


def canonicalize_pair_uuids(id_one, id_two) -> tuple[uuid.UUID, uuid.UUID]:
    """Validate two distinct UUIDs and return them ordered deterministically (low, high)."""
    try:
        u1 = id_one if isinstance(id_one, uuid.UUID) else uuid.UUID(str(id_one).strip())
        u2 = id_two if isinstance(id_two, uuid.UUID) else uuid.UUID(str(id_two).strip())
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValidationError({"publication_ids": "Invalid publication UUID."}) from exc

    if u1 == u2:
        raise ValidationError(
            {"publication_b_id": "A publication cannot be paired with itself."}
        )
    return (u1, u2) if str(u1) < str(u2) else (u2, u1)


def _serialize_safe_pub_snapshot(pub: Publication) -> dict[str, Any]:
    """Return safe bibliographic snapshot excluding internal faculty/association fields."""
    return {
        "id": str(pub.id),
        "title": pub.title,
        "doi": pub.doi,
        "publication_year": pub.publication_year,
        "venue_name": pub.venue_name,
        "authors": [
            {
                "author_name": a.author_name,
                "author_position": a.author_position,
            }
            for a in sorted(pub.authors.all(), key=lambda a: a.author_position)
        ],
    }


def build_safe_evidence_snapshot(
    pub_a: Publication,
    pub_b: Publication,
    *,
    discovery_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a pair via the centralized engine and return a public/admin-safe snapshot."""
    pub_a_dict = {
        "title": pub_a.title,
        "doi": pub_a.doi,
        "normalized_doi": pub_a.normalized_doi,
        "normalized_title": pub_a.normalized_title,
        "publication_year": pub_a.publication_year,
        "venue_name": pub_a.venue_name,
        "authors": [
            {"author_name": a.author_name}
            for a in sorted(pub_a.authors.all(), key=lambda a: a.author_position)
        ],
    }
    pub_b_dict = {
        "title": pub_b.title,
        "doi": pub_b.doi,
        "normalized_doi": pub_b.normalized_doi,
        "normalized_title": pub_b.normalized_title,
        "publication_year": pub_b.publication_year,
        "venue_name": pub_b.venue_name,
        "authors": [
            {"author_name": a.author_name}
            for a in sorted(pub_b.authors.all(), key=lambda a: a.author_position)
        ],
    }
    pair_eval = evaluate_publication_pair(pub_a_dict, pub_b)
    comparison = build_comparison_evidence(pub_a_dict, pub_b_dict, pair_eval)
    snapshot = {
        "pair_tier": pair_eval["tier"],
        "safe_to_reuse": pair_eval["safe_to_reuse"],
        "requires_review": pair_eval["requires_review"],
        "evidence": pair_eval["evidence"],
        "comparison": comparison,
        "summary": pair_eval["summary"],
        "publication_a": _serialize_safe_pub_snapshot(pub_a),
        "publication_b": _serialize_safe_pub_snapshot(pub_b),
    }
    if discovery_metadata:
        snapshot["discovery"] = dict(discovery_metadata)
    return snapshot


def collect_department_ids(*publications: Publication) -> list[str]:
    """Collect sorted unique department UUID strings from APPROVED, non-removed associations only."""
    dept_ids: set[str] = set()
    for pub in publications:
        if pub is None:
            continue
        for author in pub.authors.all():
            if (
                author.faculty_id is not None
                and author.approval_status == ApprovalStatus.APPROVED
                and author.is_removed is False
                and author.faculty is not None
                and author.faculty.department_id is not None
            ):
                dept_ids.add(str(author.faculty.department_id))
    return sorted(dept_ids)


def _merge_department_ids(existing: list[str] | None, incoming: list[str]) -> list[str]:
    return sorted(set(existing or []) | set(incoming))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_history_entry(
    decision_obj: PublicationDuplicateDecision,
    *,
    action: str,
    to_decision: str,
    to_status: str,
    actor_user,
    notes: str = "",
    canonical_publication_uuid=None,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a new history list preserving the exact existing prefix."""
    old_history = list(decision_obj.decision_history or [])
    entry: dict[str, Any] = {
        "seq": len(old_history) + 1,
        "action": action,
        "from_decision": decision_obj.decision if not decision_obj._state.adding else None,
        "to_decision": to_decision,
        "from_status": decision_obj.workflow_status if not decision_obj._state.adding else None,
        "to_status": to_status,
        "actor_id": str(actor_user.id) if actor_user is not None else None,
        "actor_role": getattr(actor_user, "role", None) if actor_user is not None else None,
        "notes": (notes or "").strip(),
        "canonical_publication_uuid": (
            str(canonical_publication_uuid) if canonical_publication_uuid is not None else None
        ),
        "timestamp": _now_iso(),
    }
    if extra:
        entry.update(extra)
    return [*old_history, entry]


def _lock_publications_ordered(pub_ids: set[str] | list[str]) -> dict[str, Publication]:
    """Level 1 lock: Publication rows ordered deterministically by id."""
    if not pub_ids:
        return {}
    clean_ids = sorted({str(pid) for pid in pub_ids})
    qs = (
        Publication.objects.select_for_update()
        .prefetch_related("authors__faculty")
        .filter(id__in=clean_ids)
        .order_by("id")
    )
    return {str(pub.id): pub for pub in qs}


def _lock_decision_by_id(decision_id) -> PublicationDuplicateDecision:
    """Level 2 lock: single PublicationDuplicateDecision ordered by id."""
    obj = (
        PublicationDuplicateDecision.objects.select_for_update()
        .filter(pk=decision_id)
        .order_by("id")
        .first()
    )
    if obj is None:
        raise NotFound("Duplicate decision record not found.")
    return obj


def _lock_pair_decision(
    pub_a_uuid: uuid.UUID, pub_b_uuid: uuid.UUID
) -> PublicationDuplicateDecision | None:
    """Level 2 lock: existing decision row for ordered pair (pub_a_uuid, pub_b_uuid)."""
    return (
        PublicationDuplicateDecision.objects.select_for_update()
        .filter(publication_a_uuid=pub_a_uuid, publication_b_uuid=pub_b_uuid)
        .order_by("id")
        .first()
    )


def _should_append_report_event(
    existing: PublicationDuplicateDecision, *, actor_user, notes: str
) -> bool:
    clean_notes = (notes or "").strip()
    if clean_notes:
        return True
    actor_id_str = str(actor_user.id) if actor_user is not None else None
    for entry in existing.decision_history or []:
        if (
            entry.get("action") == "REPORT_RECEIVED"
            and entry.get("actor_id") == actor_id_str
        ):
            return False
    return True


def resolve_canonical_chain(start_id) -> tuple[str, str | None]:
    """Follow CONFIRMED_DUPLICATE hops to find the surviving canonical publication UUID.

    Returns (status, survivor_id) where status is one of:
      - "NO_MAPPING"
      - "SURVIVOR"
      - "ORPHANED"
      - "CYCLE"
      - "DEPTH_LIMIT"
    """
    current = str(start_id)
    visited = {current}
    hops = 0

    while True:
        next_uuid = (
            PublicationDuplicateDecision.objects.filter(
                decision=DuplicateDecision.CONFIRMED_DUPLICATE,
                canonical_publication_uuid__isnull=False,
            )
            .filter(Q(publication_a_uuid=current) | Q(publication_b_uuid=current))
            .exclude(canonical_publication_uuid=current)
            .order_by("id")
            .values_list("canonical_publication_uuid", flat=True)
            .first()
        )
        if next_uuid is None:
            if hops == 0:
                return ("NO_MAPPING", None)
            if Publication.objects.filter(pk=current).exists():
                return ("SURVIVOR", current)
            return ("ORPHANED", None)

        next_id = str(next_uuid)
        hops += 1
        if hops > MAX_CANONICAL_CHAIN_DEPTH:
            return ("DEPTH_LIMIT", None)
        if next_id in visited:
            return ("CYCLE", None)
        visited.add(next_id)
        current = next_id


def _build_discovery_metadata(
    *,
    discovery_origin: str,
    scan_run_id: str | None = None,
    scan_started_at: str | None = None,
    initiated_by_user=None,
) -> dict[str, Any]:
    if discovery_origin == "REPOSITORY_SCAN":
        return {
            "origin": "REPOSITORY_SCAN",
            "scan_run_id": scan_run_id,
            "scan_started_at": scan_started_at,
            "initiated_by_role": (
                getattr(initiated_by_user, "role", None)
                if initiated_by_user is not None
                else "SYSTEM"
            ),
        }
    return {"origin": "MANUAL_REPORT"}


def report_duplicate_pair(
    *,
    publication_a_id,
    publication_b_id,
    actor_user=None,
    notes: str = "",
    discovery_origin: str = "MANUAL_REPORT",
    scan_run_id: str | None = None,
    scan_started_at: str | None = None,
    initiated_by_user=None,
) -> tuple[PublicationDuplicateDecision, bool]:
    """Create or annotate a duplicate-review pair without overwriting admin decisions.

    Supports both manual reports (`discovery_origin="MANUAL_REPORT"`) and automated
    repository scans (`discovery_origin="REPOSITORY_SCAN"`). Automated discovery sets
    `reported_by=None`, preserves existing manual provenance, and never modifies
    DEFERRED or RESOLVED decisions.
    """
    is_scan = discovery_origin == "REPOSITORY_SCAN"
    low_uuid, high_uuid = canonicalize_pair_uuids(publication_a_id, publication_b_id)
    clean_notes = (notes or "").strip()
    effective_actor = None if is_scan else actor_user
    discovery_meta = _build_discovery_metadata(
        discovery_origin=discovery_origin,
        scan_run_id=scan_run_id,
        scan_started_at=scan_started_at,
        initiated_by_user=initiated_by_user,
    )
    history_extra: dict[str, Any] = {"source": discovery_origin}
    if is_scan:
        history_extra.update(
            {
                "actor_role": "SYSTEM",
                "scan_run_id": scan_run_id,
                "scan_started_at": scan_started_at,
                "initiated_by_id": (
                    str(initiated_by_user.id) if initiated_by_user is not None else None
                ),
                "initiated_by_role": discovery_meta["initiated_by_role"],
            }
        )

    with transaction.atomic():
        locked_pubs = _lock_publications_ordered({str(low_uuid), str(high_uuid)})
        pub_a = locked_pubs.get(str(low_uuid))
        pub_b = locked_pubs.get(str(high_uuid))
        if pub_a is None or pub_b is None:
            raise NotFound("One or both publications were not found.")

        existing = _lock_pair_decision(low_uuid, high_uuid)
        if existing is None:
            evidence_snapshot = build_safe_evidence_snapshot(
                pub_a, pub_b, discovery_metadata=discovery_meta
            )
            dept_ids = collect_department_ids(pub_a, pub_b)
            candidate_obj = PublicationDuplicateDecision(
                publication_a=pub_a,
                publication_b=pub_b,
                publication_a_uuid=low_uuid,
                publication_b_uuid=high_uuid,
                decision=DuplicateDecision.NEEDS_REVIEW,
                workflow_status=DuplicateWorkflowStatus.PENDING,
                department_ids=dept_ids,
                evidence_snapshot=evidence_snapshot,
                decision_history=[],
                notes=clean_notes,
                reported_by=effective_actor,
            )
            candidate_obj.decision_history = append_history_entry(
                candidate_obj,
                action="SCAN_DISCOVERED" if is_scan else "REPORT_RECEIVED",
                to_decision=DuplicateDecision.NEEDS_REVIEW,
                to_status=DuplicateWorkflowStatus.PENDING,
                actor_user=effective_actor,
                notes=clean_notes,
                extra=history_extra,
            )
            try:
                with transaction.atomic():
                    candidate_obj.save()
                return candidate_obj, True
            except IntegrityError as exc:
                if _get_constraint_name(exc) != "uq_pub_dup_decision_pair":
                    raise
                existing = _lock_pair_decision(low_uuid, high_uuid)
                if existing is None:
                    raise

        if existing.workflow_status == DuplicateWorkflowStatus.PENDING:
            old_snap = (
                existing.evidence_snapshot
                if isinstance(existing.evidence_snapshot, dict)
                else {}
            )
            # Preserve existing manual-report provenance when a scan refreshes evidence.
            preserved_discovery = old_snap.get("discovery")
            if is_scan and (
                (isinstance(preserved_discovery, dict) and preserved_discovery.get("origin") == "MANUAL_REPORT")
                or existing.reported_by_id is not None
            ):
                effective_discovery = (
                    preserved_discovery
                    if isinstance(preserved_discovery, dict)
                    else {"origin": "MANUAL_REPORT"}
                )
            else:
                effective_discovery = discovery_meta

            new_snap = build_safe_evidence_snapshot(
                pub_a, pub_b, discovery_metadata=effective_discovery
            )
            evidence_changed = (
                old_snap.get("pair_tier") != new_snap.get("pair_tier")
                or old_snap.get("evidence") != new_snap.get("evidence")
            )
            update_fields = ["evidence_snapshot", "department_ids", "updated_at"]
            existing.evidence_snapshot = new_snap
            existing.department_ids = _merge_department_ids(
                existing.department_ids, collect_department_ids(pub_a, pub_b)
            )
            if is_scan:
                if evidence_changed:
                    existing.decision_history = append_history_entry(
                        existing,
                        action="SCAN_REFRESHED",
                        to_decision=existing.decision,
                        to_status=existing.workflow_status,
                        actor_user=None,
                        notes=clean_notes,
                        extra=history_extra,
                    )
                    update_fields.append("decision_history")
            elif _should_append_report_event(existing, actor_user=effective_actor, notes=clean_notes):
                existing.decision_history = append_history_entry(
                    existing,
                    action="REPORT_RECEIVED",
                    to_decision=existing.decision,
                    to_status=existing.workflow_status,
                    actor_user=effective_actor,
                    notes=clean_notes,
                    extra=history_extra,
                )
                update_fields.append("decision_history")
            if clean_notes:
                existing.notes = clean_notes
                update_fields.append("notes")
            existing.save(update_fields=update_fields)
            return existing, False

        # DEFERRED or RESOLVED: never overwrite decision, status, evidence, or decided_by.
        # Automated scans must not append history entries to deferred/resolved pairs.
        if not is_scan and _should_append_report_event(existing, actor_user=effective_actor, notes=clean_notes):
            existing.decision_history = append_history_entry(
                existing,
                action="REPORT_RECEIVED",
                to_decision=existing.decision,
                to_status=existing.workflow_status,
                actor_user=effective_actor,
                notes=clean_notes,
                extra=history_extra,
            )
            existing.save(update_fields=["decision_history", "updated_at"])
        return existing, False


def _load_decision_pair_uuids(decision_id) -> tuple[uuid.UUID, uuid.UUID]:
    row = (
        PublicationDuplicateDecision.objects.filter(pk=decision_id)
        .values("publication_a_uuid", "publication_b_uuid")
        .first()
    )
    if row is None:
        raise NotFound("Duplicate decision record not found.")
    return row["publication_a_uuid"], row["publication_b_uuid"]


def _check_expected_decision(obj: PublicationDuplicateDecision, expected_decision: str | None) -> None:
    if expected_decision is not None and obj.decision != expected_decision:
        raise ValidationError(
            {
                "decision": (
                    f"Stale decision state: expected '{expected_decision}', "
                    f"but current decision is '{obj.decision}'."
                )
            }
        )


def confirm_distinct(
    *,
    decision_id,
    actor_user,
    notes: str = "",
    expected_decision: str | None = None,
) -> PublicationDuplicateDecision:
    """Resolve a PENDING or DEFERRED pair as CONFIRMED_DISTINCT."""
    low_uuid, high_uuid = _load_decision_pair_uuids(decision_id)
    clean_notes = (notes or "").strip()

    with transaction.atomic():
        _lock_publications_ordered({str(low_uuid), str(high_uuid)})
        obj = _lock_decision_by_id(decision_id)
        _check_expected_decision(obj, expected_decision)
        if obj.decision not in _UNRESOLVED_DECISIONS:
            raise ValidationError(
                {
                    "decision": (
                        f"Cannot mark decision as CONFIRMED_DISTINCT from state '{obj.decision}'."
                    )
                }
            )

        obj.decision_history = append_history_entry(
            obj,
            action="CONFIRMED_DISTINCT",
            to_decision=DuplicateDecision.CONFIRMED_DISTINCT,
            to_status=DuplicateWorkflowStatus.RESOLVED,
            actor_user=actor_user,
            notes=clean_notes,
        )
        obj.decision = DuplicateDecision.CONFIRMED_DISTINCT
        obj.workflow_status = DuplicateWorkflowStatus.RESOLVED
        obj.decided_by = actor_user
        obj.decided_at = datetime.now(timezone.utc)
        if clean_notes:
            obj.notes = clean_notes
        obj.save(
            update_fields=[
                "decision",
                "workflow_status",
                "canonical_publication",
                "canonical_publication_uuid",
                "decided_by",
                "decided_at",
                "notes",
                "decision_history",
                "updated_at",
            ]
        )
        return obj


def defer_decision(
    *,
    decision_id,
    actor_user,
    notes: str = "",
    expected_decision: str | None = None,
) -> PublicationDuplicateDecision:
    """Defer a PENDING duplicate decision so it leaves the active pending queue."""
    low_uuid, high_uuid = _load_decision_pair_uuids(decision_id)
    clean_notes = (notes or "").strip()

    with transaction.atomic():
        _lock_publications_ordered({str(low_uuid), str(high_uuid)})
        obj = _lock_decision_by_id(decision_id)
        _check_expected_decision(obj, expected_decision)
        if obj.decision not in _PENDING_DECISIONS:
            raise ValidationError(
                {"decision": f"Cannot defer decision from state '{obj.decision}'."}
            )

        obj.decision_history = append_history_entry(
            obj,
            action="DEFERRED",
            to_decision=DuplicateDecision.DEFERRED,
            to_status=DuplicateWorkflowStatus.DEFERRED,
            actor_user=actor_user,
            notes=clean_notes,
        )
        obj.decision = DuplicateDecision.DEFERRED
        obj.workflow_status = DuplicateWorkflowStatus.DEFERRED
        obj.decided_by = actor_user
        obj.decided_at = datetime.now(timezone.utc)
        if clean_notes:
            obj.notes = clean_notes
        obj.save(
            update_fields=[
                "decision",
                "workflow_status",
                "canonical_publication",
                "canonical_publication_uuid",
                "decided_by",
                "decided_at",
                "notes",
                "decision_history",
                "updated_at",
            ]
        )
        return obj


def reopen_decision(
    *,
    decision_id,
    actor_user,
    notes: str = "",
    expected_decision: str | None = None,
) -> PublicationDuplicateDecision:
    """Reopen a DEFERRED or CONFIRMED_DISTINCT decision while preserving full prior history."""
    low_uuid, high_uuid = _load_decision_pair_uuids(decision_id)
    clean_notes = (notes or "").strip()

    with transaction.atomic():
        _lock_publications_ordered({str(low_uuid), str(high_uuid)})
        obj = _lock_decision_by_id(decision_id)
        _check_expected_decision(obj, expected_decision)

        if obj.decision not in (DuplicateDecision.DEFERRED, DuplicateDecision.CONFIRMED_DISTINCT):
            raise ValidationError(
                {"decision": f"Cannot reopen decision from state '{obj.decision}'."}
            )
        if obj.decision == DuplicateDecision.CONFIRMED_DISTINCT and not clean_notes:
            raise ValidationError(
                {"notes": "A non-empty reason is required to reopen a CONFIRMED_DISTINCT decision."}
            )

        obj.decision_history = append_history_entry(
            obj,
            action="REOPENED",
            to_decision=DuplicateDecision.REOPENED,
            to_status=DuplicateWorkflowStatus.PENDING,
            actor_user=actor_user,
            notes=clean_notes,
        )
        obj.decision = DuplicateDecision.REOPENED
        obj.workflow_status = DuplicateWorkflowStatus.PENDING
        obj.reopened_by = actor_user
        obj.reopened_at = datetime.now(timezone.utc)
        if clean_notes:
            obj.notes = clean_notes
        obj.save(
            update_fields=[
                "decision",
                "workflow_status",
                "canonical_publication",
                "canonical_publication_uuid",
                "reopened_by",
                "reopened_at",
                "notes",
                "decision_history",
                "updated_at",
            ]
        )
        return obj


def confirm_duplicate_and_merge(
    *,
    decision_id,
    canonical_publication_id,
    actor_user,
    notes: str = "",
) -> dict[str, Any]:
    """Validate canonical target belongs to the pair and execute the unified transactional merge."""
    low_uuid, high_uuid = _load_decision_pair_uuids(decision_id)
    canonical_str = str(canonical_publication_id).strip()
    if canonical_str == str(low_uuid):
        source_id = high_uuid
        target_id = low_uuid
    elif canonical_str == str(high_uuid):
        source_id = low_uuid
        target_id = high_uuid
    else:
        raise ValidationError(
            {
                "canonical_publication_id": (
                    "canonical_publication_id must be one of the two publications in this decision."
                )
            }
        )

    from .deduplication import merge_publications

    return merge_publications(
        source_publication_id=source_id,
        target_publication_id=target_id,
        user=actor_user,
        notes=notes,
    )


def refresh_pending_decision_evidence(
    decision_obj: PublicationDuplicateDecision,
    *,
    pub_a: Publication,
    pub_b: Publication,
) -> PublicationDuplicateDecision:
    """Caller-locked helper: refresh evidence & department_ids on a PENDING row without altering history."""
    if decision_obj.workflow_status != DuplicateWorkflowStatus.PENDING:
        raise ValueError("Can only refresh evidence on PENDING duplicate decisions.")
    decision_obj.evidence_snapshot = build_safe_evidence_snapshot(pub_a, pub_b)
    decision_obj.department_ids = _merge_department_ids(
        decision_obj.department_ids, collect_department_ids(pub_a, pub_b)
    )
    decision_obj.save(update_fields=["evidence_snapshot", "department_ids", "updated_at"])
    return decision_obj


def record_merge_decision_in_tx(
    *,
    source_pub: Publication,
    target_pub: Publication,
    existing_decision: PublicationDuplicateDecision | None,
    actor_user,
    notes: str = "",
) -> PublicationDuplicateDecision:
    """Caller-locked helper: enforce CONFIRMED_DISTINCT protection and record CONFIRMED_DUPLICATE."""
    low_uuid, high_uuid = canonicalize_pair_uuids(source_pub.id, target_pub.id)
    pub_a = source_pub if source_pub.id == low_uuid else target_pub
    pub_b = target_pub if target_pub.id == high_uuid else source_pub
    clean_notes = (notes or "").strip()

    if existing_decision is not None:
        if existing_decision.decision == DuplicateDecision.CONFIRMED_DISTINCT:
            raise ValidationError(
                {
                    "duplicate_decisions": (
                        "Cannot merge a pair previously marked CONFIRMED_DISTINCT. "
                        "Reopen the decision with a reason first."
                    )
                }
            )
        if existing_decision.decision in (
            DuplicateDecision.CONFIRMED_DUPLICATE,
            DuplicateDecision.SUPERSEDED,
        ):
            raise ValidationError(
                {
                    "duplicate_decisions": (
                        f"Cannot merge a pair whose decision is already '{existing_decision.decision}'."
                    )
                }
            )

        existing_decision.evidence_snapshot = build_safe_evidence_snapshot(pub_a, pub_b)
        existing_decision.department_ids = _merge_department_ids(
            existing_decision.department_ids, collect_department_ids(pub_a, pub_b)
        )
        existing_decision.decision_history = append_history_entry(
            existing_decision,
            action="CONFIRMED_DUPLICATE",
            to_decision=DuplicateDecision.CONFIRMED_DUPLICATE,
            to_status=DuplicateWorkflowStatus.RESOLVED,
            actor_user=actor_user,
            notes=clean_notes,
            canonical_publication_uuid=target_pub.id,
        )
        existing_decision.decision = DuplicateDecision.CONFIRMED_DUPLICATE
        existing_decision.workflow_status = DuplicateWorkflowStatus.RESOLVED
        existing_decision.canonical_publication = target_pub
        existing_decision.canonical_publication_uuid = target_pub.id
        existing_decision.decided_by = actor_user
        existing_decision.decided_at = datetime.now(timezone.utc)
        if clean_notes:
            existing_decision.notes = clean_notes
        existing_decision.save(
            update_fields=[
                "decision",
                "workflow_status",
                "canonical_publication",
                "canonical_publication_uuid",
                "evidence_snapshot",
                "department_ids",
                "decided_by",
                "decided_at",
                "notes",
                "decision_history",
                "updated_at",
            ]
        )
        return existing_decision

    new_obj = PublicationDuplicateDecision(
        publication_a=pub_a,
        publication_b=pub_b,
        publication_a_uuid=low_uuid,
        publication_b_uuid=high_uuid,
        canonical_publication=target_pub,
        canonical_publication_uuid=target_pub.id,
        decision=DuplicateDecision.CONFIRMED_DUPLICATE,
        workflow_status=DuplicateWorkflowStatus.RESOLVED,
        department_ids=collect_department_ids(pub_a, pub_b),
        evidence_snapshot=build_safe_evidence_snapshot(pub_a, pub_b),
        decision_history=[],
        notes=clean_notes,
        reported_by=actor_user,
        decided_by=actor_user,
        decided_at=datetime.now(timezone.utc),
    )
    new_obj.decision_history = append_history_entry(
        new_obj,
        action="CONFIRMED_DUPLICATE",
        to_decision=DuplicateDecision.CONFIRMED_DUPLICATE,
        to_status=DuplicateWorkflowStatus.RESOLVED,
        actor_user=actor_user,
        notes=clean_notes,
        canonical_publication_uuid=target_pub.id,
    )
    new_obj.save()
    return new_obj


def supersede_source_decisions_in_tx(
    *,
    source_id_str: str,
    target_id_str: str,
    locked_decisions: list[PublicationDuplicateDecision],
    resolved_partner_map: dict[str, str | None],
    orphaned_partner_ids: set[str],
    actor_user,
) -> tuple[list[str], set[str]]:
    """Caller-locked helper: supersede unresolved decisions involving source_pub."""
    superseded_ids: list[str] = []
    reeval_targets: set[str] = set()

    for row in locked_decisions:
        a_str = str(row.publication_a_uuid)
        b_str = str(row.publication_b_uuid)
        if source_id_str not in (a_str, b_str):
            continue
        partner_id = b_str if a_str == source_id_str else a_str
        if partner_id == target_id_str:
            continue
        if row.decision not in _UNRESOLVED_DECISIONS:
            continue

        row.decision_history = append_history_entry(
            row,
            action="SUPERSEDED",
            to_decision=DuplicateDecision.SUPERSEDED,
            to_status=DuplicateWorkflowStatus.RESOLVED,
            actor_user=actor_user,
            notes=f"Superseded by merge into canonical publication {target_id_str}.",
            extra={"superseded_by_canonical_uuid": target_id_str},
        )
        row.decision = DuplicateDecision.SUPERSEDED
        row.workflow_status = DuplicateWorkflowStatus.RESOLVED
        row.decided_by = actor_user
        row.decided_at = datetime.now(timezone.utc)
        row.save(
            update_fields=[
                "decision",
                "workflow_status",
                "canonical_publication",
                "canonical_publication_uuid",
                "decided_by",
                "decided_at",
                "decision_history",
                "updated_at",
            ]
        )
        superseded_ids.append(str(row.id))

        if partner_id in orphaned_partner_ids:
            continue
        resolved_c = resolved_partner_map.get(partner_id)
        if resolved_c and resolved_c != target_id_str:
            reeval_targets.add(resolved_c)

    return superseded_ids, reeval_targets


def reevaluate_target_decisions_in_tx(
    *,
    target_pub: Publication,
    reeval_targets: set[str],
    locked_pubs: dict[str, Publication],
    decisions_by_pair: dict[tuple[str, str], PublicationDuplicateDecision],
    actor_user,
) -> list[str]:
    """Caller-locked helper: re-evaluate (target_pub, C) without overwriting resolved/deferred rows."""
    touched_ids: list[str] = []

    for c_id in sorted(reeval_targets):
        c_pub = locked_pubs.get(c_id)
        if c_pub is None:
            continue
        low_uuid, high_uuid = canonicalize_pair_uuids(target_pub.id, c_pub.id)
        pair_key = (str(low_uuid), str(high_uuid))
        pub_a = target_pub if str(target_pub.id) == pair_key[0] else c_pub
        pub_b = c_pub if str(c_pub.id) == pair_key[1] else target_pub

        existing = decisions_by_pair.get(pair_key)
        if existing is not None:
            if existing.decision in _RESOLVED_DECISIONS or existing.decision == DuplicateDecision.DEFERRED:
                continue
            if existing.workflow_status == DuplicateWorkflowStatus.PENDING:
                refresh_pending_decision_evidence(existing, pub_a=pub_a, pub_b=pub_b)
                touched_ids.append(str(existing.id))
            continue

        evidence_snapshot = build_safe_evidence_snapshot(pub_a, pub_b)
        if evidence_snapshot["pair_tier"] not in _MATCHING_TIERS:
            continue

        new_obj = PublicationDuplicateDecision(
            publication_a=pub_a,
            publication_b=pub_b,
            publication_a_uuid=low_uuid,
            publication_b_uuid=high_uuid,
            decision=DuplicateDecision.NEEDS_REVIEW,
            workflow_status=DuplicateWorkflowStatus.PENDING,
            department_ids=collect_department_ids(pub_a, pub_b),
            evidence_snapshot=evidence_snapshot,
            decision_history=[],
            notes=f"Auto-created during merge re-evaluation involving {target_pub.id}.",
            reported_by=actor_user,
        )
        new_obj.decision_history = append_history_entry(
            new_obj,
            action="AUTO_REEVALUATED",
            to_decision=DuplicateDecision.NEEDS_REVIEW,
            to_status=DuplicateWorkflowStatus.PENDING,
            actor_user=actor_user,
            notes=new_obj.notes,
        )
        new_obj.save()
        decisions_by_pair[pair_key] = new_obj
        touched_ids.append(str(new_obj.id))

    return touched_ids
