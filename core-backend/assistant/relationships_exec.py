"""Runtime execution helpers for all 6 registered QA-2 relationships (QA-3).

Public visibility & moderation-safety invariants:
  - External listed authors (faculty_id IS NULL) remain visible on public publications.
  - Pending, rejected, removed, or inactive-faculty links NEVER expose faculty_id,
    is_external=False, author_type='DDU_FACULTY', or 'non_approved_linked'.
  - Inside raw_matched_faculty, coauthored_with, and coauthored_with_listed, any
    non-approved or inactive-faculty FK row is treated STRICTLY as if faculty_id were NULL:
    matched conservatively via author_names_match_for_slot() on its public author_name.
    Its name match is never dropped (preventing leaking moderation status by omission)
    and never promoted to APPROVED.
  - Duplicate (publication_id, faculty_id) slots deduplicate order-independently so an
    approved non-removed active link always wins over a raw name match.
  - Unlinked slots uniquely matching one active public DDU faculty member are classified
    as DDU_FACULTY (raw only, approved_count=0); >=2 matches stay ambiguous
    (faculty_id=None, approved_count=0, is_ambiguous_faculty_match=True); 0 matches are
    EXTERNAL_AUTHOR (approved_count=0, conservative normalized full-name grouping).
  - Hop-2 expansion in BOTH coauthored_with and coauthored_with_listed traverses ONLY
    approved hop-1 edges and records ONLY approved hop-2 edges/counts.
  - author_role (FIRST/LAST/ANY) on collaboration paths filters the PARTNER's position
    against each publication's actual Max(author_position).
  - faculty_department forward deduplicates by (source_faculty_id, dept_id).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from django.db.models import Max

from departments.models import Department
from faculty.models import FacultyProfile
from publications.author_matching import author_names_match_for_slot, normalize_person_name
from publications.models import ApprovalStatus, Publication, PublicationAuthor
from publications.retrieval import get_active_public_faculty_queryset
from publications.services import get_public_publications_queryset

from assistant.registries import RelationshipSpec
from assistant.types import AuthorType

from .runtime_types import RuntimeContractError

PUB_BATCH_SIZE: int = 100


def _iter_pub_id_chunks(
    pub_qs,
    *,
    chunk_size: int = PUB_BATCH_SIZE,
    max_scanned_pubs: int | None = None,
    scan_state: dict[str, Any] | None = None,
):
    """Yield keyset-paginated chunks of Publication UUIDs ordered by id.

    Keeping batching strictly on Publication.id ensures ALL author slots of any
    single publication are always loaded inside the same chunk, preserving
    per-publication Max(author_position), seed_slots, and self-slot exclusion.
    """
    last_id = None
    scanned = scan_state["scanned"] if scan_state is not None else 0
    base = pub_qs.order_by("id")
    while True:
        step = chunk_size
        if max_scanned_pubs is not None:
            remaining = max_scanned_pubs - scanned
            if remaining <= 0:
                probe = base.filter(id__gt=last_id).exists() if last_id is not None else base.exists()
                if probe and scan_state is not None:
                    scan_state["incomplete"] = True
                break
            step = min(chunk_size, remaining)
        qs = base.filter(id__gt=last_id) if last_id is not None else base
        chunk = list(qs.values_list("id", flat=True)[:step])
        if not chunk:
            break
        last_id = chunk[-1]
        scanned += len(chunk)
        if scan_state is not None:
            scan_state["scanned"] = scanned
        yield chunk


def _is_ambiguous_initial_name(norm_name: str) -> bool:
    """Return True for single-token names or first-initial-only names like 'a patel'."""
    tokens = norm_name.split()
    if len(tokens) < 2:
        return True
    return len(tokens[0]) <= 1


def _external_partner_key(author: PublicationAuthor) -> tuple[str, bool]:
    """Return conservative grouping key and ambiguity flag for an external author row."""
    norm = normalize_person_name(author.author_name)
    if _is_ambiguous_initial_name(norm):
        return f"ext_ambig:{author.publication_id}:{author.author_position}:{norm}", True
    return f"ext:{norm}", False


def _matches_author_role(author_pos: int, max_pos: int, role: str | None) -> bool:
    if not role or role == "ANY":
        return True
    if role == "FIRST":
        return author_pos == 1
    if role == "LAST":
        return author_pos == max_pos
    raise RuntimeContractError(f"Unsupported author_role '{role}'.")


def _pub_max_positions(pub_ids: set[str]) -> dict[str, int]:
    if not pub_ids:
        return {}
    rows = (
        PublicationAuthor.objects.filter(publication_id__in=pub_ids)
        .values("publication_id")
        .annotate(max_pos=Max("author_position"))
    )
    return {str(r["publication_id"]): int(r["max_pos"] or 0) for r in rows}


def is_publicly_approved_author_link(
    author: PublicationAuthor,
    active_faculty_ids: set[str],
) -> bool:
    """Return True iff the row is an APPROVED, non-removed link to an active public faculty member."""
    return (
        author.faculty_id is not None
        and str(author.faculty_id) in active_faculty_ids
        and author.approval_status == ApprovalStatus.APPROVED
        and not author.is_removed
    )


def _classify_public_author_slot(
    author: PublicationAuthor,
    active_faculty_map: dict[str, FacultyProfile],
    active_faculty_ids: set[str],
) -> tuple[str, str | None, bool, bool]:
    """Unified public identity classification for a PublicationAuthor slot.

    Returns `(kind, faculty_id_or_None, is_approved, is_ambiguous_faculty_match)` where:
      - `kind` is `"approved_ddu"`, `"raw_ddu"`, `"ambiguous_ddu"`, or `"external"`.
      - Non-approved or inactive-faculty FK rows are treated STRICTLY as `faculty_id=None`
        so hidden moderation links are never leaked or promoted to approved.
    """
    if is_publicly_approved_author_link(author, active_faculty_ids):
        return ("approved_ddu", str(author.faculty_id), True, False)

    # Ignore any hidden/non-approved/inactive FK completely; match public author_name conservatively.
    matches = [
        fid
        for fid, prof in active_faculty_map.items()
        if author_names_match_for_slot(author.author_name, prof.full_name)
    ]
    if len(matches) == 1:
        return ("raw_ddu", matches[0], False, False)
    if len(matches) > 1:
        return ("ambiguous_ddu", None, False, True)
    return ("external", None, False, False)


def _safe_pub_dict(pub: Publication) -> dict[str, Any]:
    return {
        "Publication.id": str(pub.id),
        "Publication.title": pub.title,
        "Publication.publication_year": pub.publication_year,
        "Publication.publication_date": pub.publication_date.isoformat() if pub.publication_date else None,
        "Publication.venue_name": pub.venue_name,
        "Publication.venue_type": pub.venue_type,
        "Publication.publisher": pub.publisher,
        "Publication.doi": pub.doi,
        "Publication.paper_url": pub.paper_url,
        "Publication.source_url": pub.source_url,
        "Publication.metadata_source": pub.metadata_source,
    }


def _safe_faculty_dict(prof: FacultyProfile) -> dict[str, Any]:
    return {
        "FacultyProfile.id": str(prof.id),
        "FacultyProfile.full_name": prof.full_name,
        "FacultyProfile.department_id": str(prof.department_id),
        "FacultyProfile.designation": prof.designation,
        "FacultyProfile.qualifications": prof.qualifications,
        "FacultyProfile.research_interests": prof.research_interests,
        "FacultyProfile.is_active": prof.is_active,
    }


def _safe_dept_dict(dept: Department) -> dict[str, Any]:
    return {
        "Department.id": str(dept.id),
        "Department.code": dept.code,
        "Department.name": dept.name,
        "Department.is_active": dept.is_active,
    }


def _safe_author_dict(
    author: PublicationAuthor,
    active_faculty_ids: set[str],
) -> dict[str, Any]:
    """Serialize a PublicationAuthor row redacting any non-approved/inactive faculty FK."""
    approved = is_publicly_approved_author_link(author, active_faculty_ids)
    out: dict[str, Any] = {
        "PublicationAuthor.id": str(author.id),
        "PublicationAuthor.publication_id": str(author.publication_id),
        "PublicationAuthor.faculty_id": str(author.faculty_id) if approved else None,
        "PublicationAuthor.author_name": author.author_name,
        "PublicationAuthor.author_position": author.author_position,
    }
    if approved:
        out["author_type"] = AuthorType.DDU_FACULTY.value
    return out


@dataclass(frozen=True)
class TraversalOutput:
    target_entity: str
    rows: list[dict[str, Any]]
    total_count: int
    truncated: bool
    pub_ids: tuple[str, ...]
    faculty_ids: tuple[str, ...]
    dept_ids: tuple[str, ...]
    author_ids: tuple[str, ...]
    notes: tuple[str, ...] = ()
    scan_incomplete: bool = False


def execute_traverse_relationship(
    rel: RelationshipSpec,
    *,
    source_ids: list[str] | None = None,
    source_queryset: Any | None = None,
    direction: str,
    depth: int = 1,
    author_role: str | None = None,
    max_intermediate: int = 500,
    max_scanned_pubs: int | None = None,
) -> TraversalOutput:
    """Execute one of the 6 registered relationships strictly inside public visibility.

    All publication/author scans use keyset-batched Publication.id chunks so no
    unbounded `public_pub_ids = set(...)` or `all_authors = list(...)` is ever
    materialized while keeping all author slots of each publication together.
    """
    src_list = list(source_ids) if source_ids else []
    if source_queryset is None and not src_list:
        target = rel.source_entity if direction == "reverse" else rel.target_entity
        return TraversalOutput(target, [], 0, False, (), (), (), ())

    public_pub_qs = get_public_publications_queryset()
    active_faculty_qs = get_active_public_faculty_queryset()
    active_faculty_map: dict[str, FacultyProfile] = {str(f.id): f for f in active_faculty_qs}
    active_faculty_ids = set(active_faculty_map.keys())
    scan_state: dict[str, Any] = {"scanned": 0, "incomplete": False}

    def _source_pub_qs():
        if source_queryset is not None:
            return public_pub_qs.filter(id__in=source_queryset.values("id"))
        return public_pub_qs.filter(id__in=src_list)

    def _source_faculty_ids() -> list[str]:
        if source_queryset is not None:
            return [
                str(x)
                for x in active_faculty_qs.filter(id__in=source_queryset.values("id")).values_list("id", flat=True)
            ]
        return [sid for sid in src_list if sid in active_faculty_ids]

    # --- 1. listed_authors (Publication <-> PublicationAuthor) ---
    if rel.name == "listed_authors":
        if direction == "forward":
            dedup: set[tuple[str, int]] = set()
            out_rows: list[dict[str, Any]] = []
            for pub_chunk in _iter_pub_id_chunks(
                _source_pub_qs(), max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
            ):
                chunk_authors = list(
                    PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                    .order_by("publication_id", "author_position", "id")
                )
                chunk_max_pos: dict[str, int] = {}
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    if a.author_position > chunk_max_pos.get(pid, 0):
                        chunk_max_pos[pid] = a.author_position
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    if not _matches_author_role(a.author_position, chunk_max_pos.get(pid, 0), author_role):
                        continue
                    dk = (pid, a.author_position)
                    if dk in dedup:
                        continue
                    dedup.add(dk)
                    out_rows.append({
                        **_safe_author_dict(a, active_faculty_ids),
                        "id": str(a.id),
                        "source_publication_id": pid,
                        "association_scope": rel.association_scope.value,
                    })
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            incomplete = bool(scan_state["incomplete"])
            notes = ("scan_incomplete",) if incomplete else ()
            return TraversalOutput(
                target_entity="PublicationAuthor",
                rows=sliced,
                total_count=total,
                truncated=incomplete or (total > len(sliced)),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["PublicationAuthor.faculty_id"] for r in sliced if r["PublicationAuthor.faculty_id"]})),
                dept_ids=(),
                author_ids=tuple(sorted({r["id"] for r in sliced})),
                notes=notes,
                scan_incomplete=incomplete,
            )
        # reverse: PublicationAuthor -> Publication
        author_filter_qs = PublicationAuthor.objects.select_related("publication").filter(
            publication_id__in=public_pub_qs.values("id")
        )
        if source_queryset is not None:
            author_filter_qs = author_filter_qs.filter(id__in=source_queryset.values("id"))
        else:
            author_filter_qs = author_filter_qs.filter(id__in=src_list)
        seen_pubs: set[str] = set()
        out_rows = []
        for a in author_filter_qs.order_by("publication_id", "author_position", "id").iterator(chunk_size=200):
            pid = str(a.publication_id)
            if pid in seen_pubs:
                continue
            seen_pubs.add(pid)
            out_rows.append({"id": pid, **_safe_pub_dict(a.publication), "source_author_id": str(a.id)})
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        return TraversalOutput(
            target_entity="Publication",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=tuple(sorted({r["id"] for r in sliced})),
            faculty_ids=(),
            dept_ids=(),
            author_ids=tuple(sorted({r["source_author_id"] for r in sliced})),
        )

    # --- 2. approved_faculty (Publication <-> FacultyProfile) ---
    if rel.name == "approved_faculty":
        base_links = PublicationAuthor.objects.select_related("publication", "faculty", "faculty__department").filter(
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
            faculty_id__in=list(active_faculty_ids),
            publication_id__in=public_pub_qs.values("id"),
        )
        if direction == "forward":
            dedup_pf: set[tuple[str, str]] = set()
            out_rows = []
            for pub_chunk in _iter_pub_id_chunks(
                _source_pub_qs(), max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
            ):
                max_pos_map = _pub_max_positions({str(pid) for pid in pub_chunk})
                links = base_links.filter(publication_id__in=pub_chunk).order_by("publication_id", "author_position", "id")
                for a in links:
                    pid, fid = str(a.publication_id), str(a.faculty_id)
                    if not _matches_author_role(a.author_position, max_pos_map.get(pid, 0), author_role):
                        continue
                    if (pid, fid) in dedup_pf:
                        continue
                    dedup_pf.add((pid, fid))
                    out_rows.append({
                        "id": fid,
                        **_safe_faculty_dict(active_faculty_map[fid]),
                        "source_publication_id": pid,
                        "author_position": a.author_position,
                        "association_scope": "APPROVED_FACULTY",
                        "author_type": AuthorType.DDU_FACULTY.value,
                    })
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            incomplete = bool(scan_state["incomplete"])
            notes = ("scan_incomplete",) if incomplete else ()
            return TraversalOutput(
                target_entity="FacultyProfile",
                rows=sliced,
                total_count=total,
                truncated=incomplete or (total > len(sliced)),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["id"] for r in sliced})),
                dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
                author_ids=(),
                notes=notes,
                scan_incomplete=incomplete,
            )
        # reverse: FacultyProfile -> Publication (keyset-batched by Publication.id)
        fids = _source_faculty_ids()
        if not fids:
            return TraversalOutput("Publication", [], 0, False, (), (), (), ())
        pub_scope_qs = public_pub_qs.filter(
            id__in=base_links.filter(faculty_id__in=fids).values("publication_id")
        ).distinct()
        dedup_fp: set[tuple[str, str]] = set()
        out_rows = []
        for pub_chunk in _iter_pub_id_chunks(
            pub_scope_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
        ):
            max_pos_map = _pub_max_positions({str(pid) for pid in pub_chunk})
            links = base_links.filter(faculty_id__in=fids, publication_id__in=pub_chunk).order_by(
                "publication_id", "author_position", "id"
            )
            for a in links:
                pid, fid = str(a.publication_id), str(a.faculty_id)
                if not _matches_author_role(a.author_position, max_pos_map.get(pid, 0), author_role):
                    continue
                if (pid, fid) in dedup_fp:
                    continue
                dedup_fp.add((pid, fid))
                out_rows.append({
                    "id": pid,
                    **_safe_pub_dict(a.publication),
                    "source_faculty_id": fid,
                    "author_position": a.author_position,
                    "association_scope": "APPROVED_FACULTY",
                })
        out_rows.sort(
            key=lambda r: (-r["Publication.publication_year"], r["Publication.title"], r["id"], r["source_faculty_id"])
        )
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        incomplete = bool(scan_state["incomplete"])
        notes = ("scan_incomplete",) if incomplete else ()
        return TraversalOutput(
            target_entity="Publication",
            rows=sliced,
            total_count=total,
            truncated=incomplete or (total > len(sliced)),
            pub_ids=tuple(sorted({r["id"] for r in sliced})),
            faculty_ids=tuple(sorted({r["source_faculty_id"] for r in sliced})),
            dept_ids=(),
            author_ids=(),
            notes=notes,
            scan_incomplete=incomplete,
        )

    # --- 3. raw_matched_faculty (unified public identity; order-independent dedup) ---
    if rel.name == "raw_matched_faculty":
        if direction == "forward":
            # Order-independent merge: an approved active slot ALWAYS wins over a raw name match
            merged_pf: dict[tuple[str, str], dict[str, Any]] = {}
            for pub_chunk in _iter_pub_id_chunks(
                _source_pub_qs(), max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
            ):
                chunk_authors = list(
                    PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                    .order_by("publication_id", "author_position", "id")
                )
                chunk_max_pos: dict[str, int] = {}
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    if a.author_position > chunk_max_pos.get(pid, 0):
                        chunk_max_pos[pid] = a.author_position
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    if not _matches_author_role(a.author_position, chunk_max_pos.get(pid, 0), author_role):
                        continue
                    kind, fid, is_app, _ = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)
                    if kind in {"approved_ddu", "raw_ddu"} and fid is not None:
                        key = (pid, fid)
                        existing = merged_pf.get(key)
                        if existing is None or (is_app and not existing["is_approved"]):
                            merged_pf[key] = {
                                "id": fid,
                                **_safe_faculty_dict(active_faculty_map[fid]),
                                "source_publication_id": pid,
                                "author_position": a.author_position,
                                "association_scope": "BOTH_SEPARATED",
                                "match_kind": "approved_linked" if is_app else "raw_name_match",
                                "is_approved": is_app,
                            }
            out_rows = sorted(
                merged_pf.values(),
                key=lambda r: (r["source_publication_id"], r["author_position"], r["id"]),
            )
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            incomplete = bool(scan_state["incomplete"])
            notes = ["raw_matches_never_promoted_to_approved", "non_approved_fks_treated_as_unlinked"]
            if incomplete:
                notes.append("scan_incomplete")
            return TraversalOutput(
                target_entity="FacultyProfile",
                rows=sliced,
                total_count=total,
                truncated=incomplete or (total > len(sliced)),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["id"] for r in sliced})),
                dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
                author_ids=(),
                notes=tuple(notes),
                scan_incomplete=incomplete,
            )
        # reverse: FacultyProfile -> Publication (keyset-batched by Publication.id)
        fids = set(_source_faculty_ids())
        if not fids:
            return TraversalOutput(
                "Publication", [], 0, False, (), (), (), (),
                notes=("raw_matches_never_promoted_to_approved", "non_approved_fks_treated_as_unlinked"),
            )
        merged_fp: dict[tuple[str, str], dict[str, Any]] = {}
        for pub_chunk in _iter_pub_id_chunks(
            public_pub_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
        ):
            chunk_authors = list(
                PublicationAuthor.objects.select_related("publication")
                .filter(publication_id__in=pub_chunk)
                .order_by("publication_id", "author_position", "id")
            )
            chunk_max_pos = {}
            for a in chunk_authors:
                pid = str(a.publication_id)
                if a.author_position > chunk_max_pos.get(pid, 0):
                    chunk_max_pos[pid] = a.author_position
            for a in chunk_authors:
                pid = str(a.publication_id)
                if not _matches_author_role(a.author_position, chunk_max_pos.get(pid, 0), author_role):
                    continue
                kind, fid, is_app, _ = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)
                if kind in {"approved_ddu", "raw_ddu"} and fid in fids:
                    key = (pid, fid)
                    existing = merged_fp.get(key)
                    if existing is None or (is_app and not existing["is_approved"]):
                        merged_fp[key] = {
                            "id": pid,
                            **_safe_pub_dict(a.publication),
                            "source_faculty_id": fid,
                            "author_position": a.author_position,
                            "association_scope": "BOTH_SEPARATED",
                            "match_kind": "approved_linked" if is_app else "raw_name_match",
                            "is_approved": is_app,
                        }
        out_rows = sorted(
            merged_fp.values(),
            key=lambda r: (-r["Publication.publication_year"], r["Publication.title"], r["id"], r["source_faculty_id"]),
        )
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        incomplete = bool(scan_state["incomplete"])
        notes = ["raw_matches_never_promoted_to_approved", "non_approved_fks_treated_as_unlinked"]
        if incomplete:
            notes.append("scan_incomplete")
        return TraversalOutput(
            target_entity="Publication",
            rows=sliced,
            total_count=total,
            truncated=incomplete or (total > len(sliced)),
            pub_ids=tuple(sorted({r["id"] for r in sliced})),
            faculty_ids=tuple(sorted({r["source_faculty_id"] for r in sliced})),
            dept_ids=(),
            author_ids=(),
            notes=tuple(notes),
            scan_incomplete=incomplete,
        )

    # --- 4. faculty_department (dedup_key = faculty_id,department_id) ---
    if rel.name == "faculty_department":
        if direction == "forward":
            fids = _source_faculty_ids()
            seen_fd: set[tuple[str, str]] = set()
            out_rows = []
            for fid in fids:
                prof = active_faculty_map[fid]
                did = str(prof.department_id)
                dk = (fid, did)
                if dk in seen_fd:
                    continue
                seen_fd.add(dk)
                out_rows.append({"id": did, **_safe_dept_dict(prof.department), "source_faculty_id": fid})
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            return TraversalOutput(
                target_entity="Department",
                rows=sliced,
                total_count=total,
                truncated=total > len(sliced),
                pub_ids=(),
                faculty_ids=tuple(sorted({r["source_faculty_id"] for r in sliced})),
                dept_ids=tuple(sorted({r["id"] for r in sliced})),
                author_ids=(),
            )
        # reverse: Department -> FacultyProfile
        dept_qs = Department.objects.filter(is_active=True)
        if source_queryset is not None:
            dept_qs = dept_qs.filter(id__in=source_queryset.values("id"))
        else:
            dept_qs = dept_qs.filter(id__in=src_list)
        active_dept_ids = set(str(x) for x in dept_qs.values_list("id", flat=True))
        out_rows = [
            {"id": fid, **_safe_faculty_dict(prof)}
            for fid, prof in sorted(active_faculty_map.items(), key=lambda kv: (kv[1].full_name, kv[0]))
            if str(prof.department_id) in active_dept_ids
        ]
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        return TraversalOutput(
            target_entity="FacultyProfile",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=(),
            faculty_ids=tuple(sorted({r["id"] for r in sliced})),
            dept_ids=tuple(sorted(active_dept_ids)),
            author_ids=(),
        )

    # --- 5. coauthored_with (DDU faculty only; symmetric raw; approved-only hop-2; keyset-batched) ---
    if rel.name == "coauthored_with":
        source_fids = _source_faculty_ids()
        source_fid_set = set(source_fids)
        if not source_fids:
            return TraversalOutput(
                "FacultyProfile", [], 0, False, (), (), (), (),
                notes=("ddu_faculty_only", "raw_and_approved_reported_separately", "hop2_approved_edges_only"),
            )

        hop1_filtered: dict[str, dict[str, dict[str, set[str]]]] = {sf: {} for sf in source_fids}
        hop1_all: dict[str, dict[str, dict[str, set[str]]]] = {sf: {} for sf in source_fids}

        # Pass 1: Keyset-batched scan by Publication.id (keeps all author slots of each pub together)
        for pub_chunk in _iter_pub_id_chunks(
            public_pub_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
        ):
            chunk_authors = list(
                PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                .order_by("publication_id", "author_position", "id")
            )
            by_pub: dict[str, list[PublicationAuthor]] = defaultdict(list)
            chunk_max_pos: dict[str, int] = {}
            slot_class: dict[str, tuple[str, str | None, bool, bool]] = {}
            for a in chunk_authors:
                pid = str(a.publication_id)
                by_pub[pid].append(a)
                if a.author_position > chunk_max_pos.get(pid, 0):
                    chunk_max_pos[pid] = a.author_position
                slot_class[str(a.id)] = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)

            for pid, p_authors in by_pub.items():
                present_seeds: dict[str, list[PublicationAuthor]] = defaultdict(list)
                for a in p_authors:
                    kind, fid, _, _ = slot_class[str(a.id)]
                    if kind in {"approved_ddu", "raw_ddu"} and fid in source_fid_set:
                        present_seeds[fid].append(a)
                if not present_seeds:
                    continue
                max_pos = chunk_max_pos.get(pid, 0)
                for sfid, seed_slots in present_seeds.items():
                    seed_positions = {a.author_position for a in seed_slots}
                    seed_approved = any(slot_class[str(a.id)][2] for a in seed_slots)
                    for a in p_authors:
                        if a.author_position in seed_positions:
                            continue
                        kind, pfid, partner_approved, _ = slot_class[str(a.id)]
                        if kind not in {"approved_ddu", "raw_ddu"} or pfid is None or pfid == sfid:
                            continue
                        is_app = seed_approved and partner_approved
                        if depth >= 2:
                            ae = hop1_all[sfid].setdefault(pfid, {"raw_pubs": set(), "approved_pubs": set()})
                            ae["raw_pubs"].add(pid)
                            if is_app:
                                ae["approved_pubs"].add(pid)
                        if _matches_author_role(a.author_position, max_pos, author_role):
                            fe = hop1_filtered[sfid].setdefault(pfid, {"raw_pubs": set(), "approved_pubs": set()})
                            fe["raw_pubs"].add(pid)
                            if is_app:
                                fe["approved_pubs"].add(pid)

        # Pass 2 (only when depth >= 2): strictly approved hop-1 edges -> strictly approved hop-2 edges
        approved_hop1_by_seed: dict[str, set[str]] = {}
        all_mid_fids: set[str] = set()
        if depth >= 2:
            for sfid in source_fids:
                mids = {mf for mf, st in hop1_all[sfid].items() if st["approved_pubs"]}
                approved_hop1_by_seed[sfid] = mids
                all_mid_fids.update(mids)

        hop2_by_mid: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        if depth >= 2 and all_mid_fids:
            hop2_pub_qs = public_pub_qs.filter(
                authors__faculty_id__in=list(all_mid_fids),
                authors__approval_status=ApprovalStatus.APPROVED,
                authors__is_removed=False,
            ).distinct()
            for pub_chunk in _iter_pub_id_chunks(
                hop2_pub_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
            ):
                chunk_authors = list(
                    PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                    .order_by("publication_id", "author_position", "id")
                )
                by_pub = defaultdict(list)
                chunk_max_pos = {}
                slot_class = {}
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    by_pub[pid].append(a)
                    if a.author_position > chunk_max_pos.get(pid, 0):
                        chunk_max_pos[pid] = a.author_position
                    slot_class[str(a.id)] = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)

                for pid, p_authors in by_pub.items():
                    max_pos = chunk_max_pos.get(pid, 0)
                    approved_mid_slots: dict[str, set[int]] = defaultdict(set)
                    for a in p_authors:
                        kind, fid, is_app, _ = slot_class[str(a.id)]
                        if is_app and kind == "approved_ddu" and fid in all_mid_fids:
                            approved_mid_slots[fid].add(a.author_position)
                    if not approved_mid_slots:
                        continue
                    for mid_fid, mid_positions in approved_mid_slots.items():
                        for a in p_authors:
                            if a.author_position in mid_positions:
                                continue
                            if not _matches_author_role(a.author_position, max_pos, author_role):
                                continue
                            kind, pfid, partner_approved, _ = slot_class[str(a.id)]
                            if partner_approved and kind == "approved_ddu" and pfid is not None and pfid != mid_fid:
                                hop2_by_mid[mid_fid][pfid].add(pid)

        out_rows = []
        used_pubs: set[str] = set()
        used_fids: set[str] = set(source_fids)
        for sfid in source_fids:
            hop1 = hop1_filtered[sfid]
            unfiltered_hop1_fids = set(hop1_all[sfid].keys()) if depth >= 2 else set(hop1.keys())
            seen_partners: dict[str, int] = {}
            for pfid, stats in sorted(hop1.items()):
                seen_partners[pfid] = 1
                used_pubs.update(stats["raw_pubs"])
                used_fids.add(pfid)
                out_rows.append({
                    "id": pfid,
                    **_safe_faculty_dict(active_faculty_map[pfid]),
                    "source_faculty_id": sfid,
                    "hop_distance": 1,
                    "author_type": AuthorType.DDU_FACULTY.value,
                    "shared_publication_ids": sorted(stats["raw_pubs"]),
                    "approved_publication_ids": sorted(stats["approved_pubs"]),
                    "raw_count": len(stats["raw_pubs"]),
                    "approved_count": len(stats["approved_pubs"]),
                    "association_scope": "BOTH_SEPARATED",
                })
            if depth >= 2:
                # Hop-2 expands ONLY across approved hop-1 edges, reports ONLY approved hop-2 edges/counts,
                # and excludes ALL unfiltered hop-1 partners so a direct co-author filtered out by
                # author_role at hop-1 cannot reappear as a hop-2 partner.
                for mid_fid in sorted(approved_hop1_by_seed.get(sfid, set())):
                    for pfid, app_pubs in sorted(hop2_by_mid.get(mid_fid, {}).items()):
                        if pfid == sfid or pfid in seen_partners or pfid in unfiltered_hop1_fids or not app_pubs:
                            continue
                        seen_partners[pfid] = 2
                        used_pubs.update(app_pubs)
                        used_fids.add(pfid)
                        out_rows.append({
                            "id": pfid,
                            **_safe_faculty_dict(active_faculty_map[pfid]),
                            "source_faculty_id": sfid,
                            "via_faculty_id": mid_fid,
                            "hop_distance": 2,
                            "author_type": AuthorType.DDU_FACULTY.value,
                            "shared_publication_ids": sorted(app_pubs),
                            "approved_publication_ids": sorted(app_pubs),
                            "raw_count": 0,
                            "approved_count": len(app_pubs),
                            "association_scope": "APPROVED_FACULTY",
                        })

        out_rows.sort(
            key=lambda r: (
                r["hop_distance"],
                -r["approved_count"] if r["hop_distance"] == 2 else -r["raw_count"],
                -r["approved_count"],
                r["FacultyProfile.full_name"],
                r["id"],
            )
        )
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        incomplete = bool(scan_state["incomplete"])
        notes = ["ddu_faculty_only", "raw_and_approved_reported_separately", "hop2_approved_edges_only"]
        if incomplete:
            notes.append("scan_incomplete")
        return TraversalOutput(
            target_entity="FacultyProfile",
            rows=sliced,
            total_count=total,
            truncated=incomplete or (total > len(sliced)),
            pub_ids=tuple(sorted(used_pubs)),
            faculty_ids=tuple(sorted(used_fids)),
            dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
            author_ids=(),
            notes=tuple(notes),
            scan_incomplete=incomplete,
        )

    # --- 6. coauthored_with_listed (unified identity; approved-only hop-2; partner author_role; keyset-batched) ---
    if rel.name == "coauthored_with_listed":
        source_fids = _source_faculty_ids()
        source_fid_set = set(source_fids)
        if not source_fids:
            return TraversalOutput(
                "PublicationAuthor", [], 0, False, (), (), (), (),
                notes=("raw_listed_all_with_approved_counts", "external_authors_approved_count_zero", "hop2_approved_edges_only"),
            )

        def _record_listed_partner(
            partners_map: dict[str, dict[str, Any]],
            *,
            a: PublicationAuthor,
            pid: str,
            seed_approved: bool,
            slot_info: tuple[str, str | None, bool, bool],
            approved_edges_only: bool,
        ) -> tuple[str | None, bool]:
            """Update partner accumulator and return (approved_ddu_fid_or_None, ambiguous_seen)."""
            kind, pfid, partner_approved, is_ambig_fac = slot_info
            if kind in {"approved_ddu", "raw_ddu"} and pfid is not None:
                pkey = f"ddu:{pfid}"
                atype = AuthorType.DDU_FACULTY.value
                display_name = active_faculty_map[pfid].full_name
                is_ambig_ext = False
                is_app = seed_approved and partner_approved
                out_fid = pfid if is_app else None  # Never leak non-approved FK mapping
            elif kind == "ambiguous_ddu":
                pkey = f"ambig_fac:{pid}:{a.author_position}:{normalize_person_name(a.author_name)}"
                atype = AuthorType.EXTERNAL_AUTHOR.value
                display_name = a.author_name
                is_ambig_ext = False
                is_app = False
                out_fid = None
            else:
                pkey, is_ambig_ext = _external_partner_key(a)
                atype = AuthorType.EXTERNAL_AUTHOR.value
                display_name = a.author_name
                is_app = False
                out_fid = None

            if approved_edges_only and not is_app:
                return (None, False)

            entry = partners_map.get(pkey)
            if entry is None:
                entry = {
                    "partner_key": pkey,
                    "author_id": str(a.id),
                    "faculty_id": out_fid,
                    "author_name": display_name,
                    "author_type": atype,
                    "is_ambiguous_external": is_ambig_ext,
                    "is_ambiguous_faculty_match": is_ambig_fac,
                    "raw_pubs": set(),
                    "approved_pubs": set(),
                    "author_ids": set(),
                }
                partners_map[pkey] = entry
            elif out_fid and not entry["faculty_id"]:
                entry["faculty_id"] = out_fid
            entry["raw_pubs"].add(pid)
            entry["author_ids"].add(str(a.id))
            if is_app:
                entry["approved_pubs"].add(pid)
                return (pfid, is_ambig_ext or is_ambig_fac)
            return (None, is_ambig_ext or is_ambig_fac)

        hop1_partners_by_seed: dict[str, dict[str, dict[str, Any]]] = {sf: {} for sf in source_fids}
        unfiltered_hop1_pkeys_by_seed: dict[str, set[str]] = {sf: set() for sf in source_fids}
        approved_hop1_ddu_by_seed: dict[str, set[str]] = {sf: set() for sf in source_fids}

        # Pass 1: Keyset-batched scan by Publication.id
        for pub_chunk in _iter_pub_id_chunks(
            public_pub_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
        ):
            chunk_authors = list(
                PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                .order_by("publication_id", "author_position", "id")
            )
            by_pub = defaultdict(list)
            chunk_max_pos = {}
            slot_class = {}
            for a in chunk_authors:
                pid = str(a.publication_id)
                by_pub[pid].append(a)
                if a.author_position > chunk_max_pos.get(pid, 0):
                    chunk_max_pos[pid] = a.author_position
                slot_class[str(a.id)] = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)

            for pid, p_authors in by_pub.items():
                present_seeds = defaultdict(list)
                for a in p_authors:
                    kind, fid, _, _ = slot_class[str(a.id)]
                    if kind in {"approved_ddu", "raw_ddu"} and fid in source_fid_set:
                        present_seeds[fid].append(a)
                if not present_seeds:
                    continue
                max_pos = chunk_max_pos.get(pid, 0)
                for sfid, seed_slots in present_seeds.items():
                    seed_positions = {a.author_position for a in seed_slots}
                    seed_approved = any(slot_class[str(a.id)][2] for a in seed_slots)
                    for a in p_authors:
                        if a.author_position in seed_positions:
                            continue
                        info = slot_class[str(a.id)]
                        kind, pfid, partner_approved, _ = info
                        if pfid == sfid:
                            continue
                        # Track unfiltered hop-1 partner keys & approved DDU hop-1 edges for depth >= 2
                        if depth >= 2:
                            if kind in {"approved_ddu", "raw_ddu"} and pfid is not None:
                                unfiltered_hop1_pkeys_by_seed[sfid].add(f"ddu:{pfid}")
                                if seed_approved and partner_approved:
                                    approved_hop1_ddu_by_seed[sfid].add(pfid)
                            elif kind == "ambiguous_ddu":
                                unfiltered_hop1_pkeys_by_seed[sfid].add(
                                    f"ambig_fac:{pid}:{a.author_position}:{normalize_person_name(a.author_name)}"
                                )
                            else:
                                pk_unf, _ = _external_partner_key(a)
                                unfiltered_hop1_pkeys_by_seed[sfid].add(pk_unf)
                        if _matches_author_role(a.author_position, max_pos, author_role):
                            _record_listed_partner(
                                hop1_partners_by_seed[sfid],
                                a=a,
                                pid=pid,
                                seed_approved=seed_approved,
                                slot_info=info,
                                approved_edges_only=False,
                            )

        # Pass 2 (only when depth >= 2): strictly approved hop-1 edges -> strictly approved hop-2 edges
        all_mid_fids = sorted({mf for s in approved_hop1_ddu_by_seed.values() for mf in s}) if depth >= 2 else []
        hop2_by_mid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        if depth >= 2 and all_mid_fids:
            mid_fid_set = set(all_mid_fids)
            hop2_pub_qs = public_pub_qs.filter(
                authors__faculty_id__in=all_mid_fids,
                authors__approval_status=ApprovalStatus.APPROVED,
                authors__is_removed=False,
            ).distinct()
            for pub_chunk in _iter_pub_id_chunks(
                hop2_pub_qs, max_scanned_pubs=max_scanned_pubs, scan_state=scan_state
            ):
                chunk_authors = list(
                    PublicationAuthor.objects.filter(publication_id__in=pub_chunk)
                    .order_by("publication_id", "author_position", "id")
                )
                by_pub = defaultdict(list)
                chunk_max_pos = {}
                slot_class = {}
                for a in chunk_authors:
                    pid = str(a.publication_id)
                    by_pub[pid].append(a)
                    if a.author_position > chunk_max_pos.get(pid, 0):
                        chunk_max_pos[pid] = a.author_position
                    slot_class[str(a.id)] = _classify_public_author_slot(a, active_faculty_map, active_faculty_ids)

                for pid, p_authors in by_pub.items():
                    max_pos = chunk_max_pos.get(pid, 0)
                    approved_mid_slots = defaultdict(set)
                    for a in p_authors:
                        kind, fid, is_app, _ = slot_class[str(a.id)]
                        if is_app and kind == "approved_ddu" and fid in mid_fid_set:
                            approved_mid_slots[fid].add(a.author_position)
                    if not approved_mid_slots:
                        continue
                    for mid_fid, mid_positions in approved_mid_slots.items():
                        for a in p_authors:
                            if a.author_position in mid_positions:
                                continue
                            if not _matches_author_role(a.author_position, max_pos, author_role):
                                continue
                            info = slot_class[str(a.id)]
                            if info[1] == mid_fid:
                                continue
                            _record_listed_partner(
                                hop2_by_mid[mid_fid],
                                a=a,
                                pid=pid,
                                seed_approved=True,
                                slot_info=info,
                                approved_edges_only=True,
                            )

        out_rows = []
        used_pubs = set()
        used_fids = set(source_fids)
        used_author_ids: set[str] = set()
        ambiguous_seen = False

        for sfid in source_fids:
            hop1_partners = hop1_partners_by_seed[sfid]
            unfiltered_hop1_pkeys = (
                unfiltered_hop1_pkeys_by_seed[sfid] if depth >= 2 else set(hop1_partners.keys())
            )
            seen_pkeys: set[str] = set()
            for pkey, entry in sorted(hop1_partners.items()):
                seen_pkeys.add(pkey)
                used_pubs.update(entry["raw_pubs"])
                used_author_ids.update(entry["author_ids"])
                if entry["faculty_id"]:
                    used_fids.add(entry["faculty_id"])
                if entry["is_ambiguous_external"] or entry["is_ambiguous_faculty_match"]:
                    ambiguous_seen = True
                out_rows.append({
                    "id": entry["author_id"],
                    "partner_key": pkey,
                    "source_faculty_id": sfid,
                    "hop_distance": 1,
                    "PublicationAuthor.id": entry["author_id"],
                    "PublicationAuthor.faculty_id": entry["faculty_id"],
                    "PublicationAuthor.author_name": entry["author_name"],
                    "author_type": entry["author_type"],
                    "is_ambiguous_external": entry["is_ambiguous_external"],
                    "is_ambiguous_faculty_match": entry["is_ambiguous_faculty_match"],
                    "shared_publication_ids": sorted(entry["raw_pubs"]),
                    "approved_publication_ids": sorted(entry["approved_pubs"]),
                    "raw_count": len(entry["raw_pubs"]),
                    "approved_count": len(entry["approved_pubs"]),
                    "association_scope": "RAW_LISTED_ALL",
                })
            if depth >= 2:
                # Hop-2 expands ONLY across approved hop-1 edges, includes ONLY approved hop-2 edges,
                # and excludes ALL unfiltered hop-1 partners so role-filtered direct co-authors cannot
                # reappear as hop-2 partners.
                for mid_fid in sorted(approved_hop1_ddu_by_seed.get(sfid, set())):
                    for pkey, entry in sorted(hop2_by_mid.get(mid_fid, {}).items()):
                        if pkey == f"ddu:{sfid}" or pkey in seen_pkeys or pkey in unfiltered_hop1_pkeys:
                            continue
                        seen_pkeys.add(pkey)
                        used_pubs.update(entry["approved_pubs"])
                        used_author_ids.update(entry["author_ids"])
                        if entry["faculty_id"]:
                            used_fids.add(entry["faculty_id"])
                        out_rows.append({
                            "id": entry["author_id"],
                            "partner_key": pkey,
                            "source_faculty_id": sfid,
                            "via_faculty_id": mid_fid,
                            "hop_distance": 2,
                            "PublicationAuthor.id": entry["author_id"],
                            "PublicationAuthor.faculty_id": entry["faculty_id"],
                            "PublicationAuthor.author_name": entry["author_name"],
                            "author_type": entry["author_type"],
                            "is_ambiguous_external": False,
                            "is_ambiguous_faculty_match": False,
                            "shared_publication_ids": sorted(entry["approved_pubs"]),
                            "approved_publication_ids": sorted(entry["approved_pubs"]),
                            "raw_count": 0,
                            "approved_count": len(entry["approved_pubs"]),
                            "association_scope": "APPROVED_FACULTY",
                        })

        out_rows.sort(
            key=lambda r: (
                r["hop_distance"],
                -r["approved_count"] if r["hop_distance"] == 2 else -r["raw_count"],
                -r["approved_count"],
                r["PublicationAuthor.author_name"],
                r["partner_key"],
            )
        )
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        incomplete = bool(scan_state["incomplete"])
        notes = [
            "raw_listed_all_with_approved_counts",
            "external_authors_approved_count_zero",
            "hop2_approved_edges_only",
        ]
        if ambiguous_seen:
            notes.append("ambiguous_names_kept_separate")
        if incomplete:
            notes.append("scan_incomplete")
        return TraversalOutput(
            target_entity="PublicationAuthor",
            rows=sliced,
            total_count=total,
            truncated=incomplete or (total > len(sliced)),
            pub_ids=tuple(sorted(used_pubs)),
            faculty_ids=tuple(sorted(used_fids)),
            dept_ids=(),
            author_ids=tuple(sorted(used_author_ids)),
            notes=tuple(notes),
            scan_incomplete=incomplete,
        )

    raise RuntimeContractError(f"Unimplemented relationship '{rel.name}'.")
