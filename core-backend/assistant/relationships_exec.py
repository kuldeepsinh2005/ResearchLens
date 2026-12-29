"""Runtime execution helpers for all 6 registered QA-2 relationships (QA-3).

Strictly enforces:
  - Public visibility on publications, faculty, users, and departments.
  - External listed authors (faculty_id IS NULL) remain visible on public publications.
  - Pending, rejected, and removed associations are excluded from approved factual relationships.
  - Direct co-authorship via a shared public publication is depth=1 (not 2); depth=2 adds
    2-hop co-authors-of-co-authors labeled with hop_distance (1 or 2).
  - Self-loops and the source faculty's own author slot (even when unlinked) are excluded.
  - Raw matches are NEVER promoted to APPROVED associations.
  - External authors always have approved_count=0 and are grouped conservatively by
    normalized full name without silently merging ambiguous initial-only names.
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


def _safe_author_dict(author: PublicationAuthor) -> dict[str, Any]:
    return {
        "PublicationAuthor.id": str(author.id),
        "PublicationAuthor.publication_id": str(author.publication_id),
        "PublicationAuthor.faculty_id": str(author.faculty_id) if author.faculty_id else None,
        "PublicationAuthor.author_name": author.author_name,
        "PublicationAuthor.author_position": author.author_position,
        "author_type": AuthorType.DDU_FACULTY.value if author.faculty_id else AuthorType.EXTERNAL_AUTHOR.value,
    }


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


def execute_traverse_relationship(
    rel: RelationshipSpec,
    *,
    source_ids: list[str],
    direction: str,
    depth: int = 1,
    author_role: str | None = None,
    max_intermediate: int = 500,
) -> TraversalOutput:
    """Execute one of the 6 registered relationships strictly inside public visibility."""
    if not source_ids:
        target = rel.source_entity if direction == "reverse" else rel.target_entity
        return TraversalOutput(target, [], 0, False, (), (), (), ())

    public_pub_qs = get_public_publications_queryset()
    public_pub_ids = set(str(x) for x in public_pub_qs.values_list("id", flat=True))
    active_faculty_qs = get_active_public_faculty_queryset()
    active_faculty_map: dict[str, FacultyProfile] = {str(f.id): f for f in active_faculty_qs}

    # --- 1. listed_authors (Publication <-> PublicationAuthor) ---
    if rel.name == "listed_authors":
        if direction == "forward":
            pub_ids = [sid for sid in source_ids if sid in public_pub_ids]
            max_pos_map = _pub_max_positions(set(pub_ids))
            qs = (
                PublicationAuthor.objects.select_related("publication")
                .filter(publication_id__in=pub_ids)
                .order_by("publication_id", "author_position", "id")
            )
            dedup: set[tuple[str, int]] = set()
            out_rows: list[dict[str, Any]] = []
            for a in qs:
                pid = str(a.publication_id)
                if not _matches_author_role(a.author_position, max_pos_map.get(pid, 0), author_role):
                    continue
                dk = (pid, a.author_position)
                if dk in dedup:
                    continue
                dedup.add(dk)
                row = {
                    **_safe_author_dict(a),
                    "id": str(a.id),
                    "source_publication_id": pid,
                    "association_scope": rel.association_scope.value,
                    "is_external": a.faculty_id is None,
                }
                out_rows.append(row)
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            return TraversalOutput(
                target_entity="PublicationAuthor",
                rows=sliced,
                total_count=total,
                truncated=total > len(sliced),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["PublicationAuthor.faculty_id"] for r in sliced if r["PublicationAuthor.faculty_id"]})),
                dept_ids=(),
                author_ids=tuple(sorted({r["id"] for r in sliced})),
            )
        # reverse: PublicationAuthor -> Publication
        authors = list(
            PublicationAuthor.objects.select_related("publication")
            .filter(id__in=source_ids, publication_id__in=public_pub_ids)
            .order_by("publication_id", "author_position")
        )
        seen_pubs: set[str] = set()
        out_rows = []
        for a in authors:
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
            faculty_id__in=list(active_faculty_map.keys()),
            publication_id__in=list(public_pub_ids),
        )
        if direction == "forward":
            pub_ids = [sid for sid in source_ids if sid in public_pub_ids]
            max_pos_map = _pub_max_positions(set(pub_ids))
            links = base_links.filter(publication_id__in=pub_ids).order_by("publication_id", "author_position", "id")
            dedup_pf: set[tuple[str, str]] = set()
            out_rows = []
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
            return TraversalOutput(
                target_entity="FacultyProfile",
                rows=sliced,
                total_count=total,
                truncated=total > len(sliced),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["id"] for r in sliced})),
                dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
                author_ids=(),
            )
        # reverse: FacultyProfile -> Publication
        fids = [sid for sid in source_ids if sid in active_faculty_map]
        links = list(base_links.filter(faculty_id__in=fids).order_by("-publication__publication_year", "publication__title", "publication_id"))
        max_pos_map = _pub_max_positions({str(a.publication_id) for a in links})
        dedup_fp: set[tuple[str, str]] = set()
        out_rows = []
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
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        return TraversalOutput(
            target_entity="Publication",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=tuple(sorted({r["id"] for r in sliced})),
            faculty_ids=tuple(sorted({r["source_faculty_id"] for r in sliced})),
            dept_ids=(),
            author_ids=(),
        )

    # --- 3. raw_matched_faculty (Publication <-> FacultyProfile; NEVER promoted to APPROVED) ---
    if rel.name == "raw_matched_faculty":
        if direction == "forward":
            pub_ids = [sid for sid in source_ids if sid in public_pub_ids]
            max_pos_map = _pub_max_positions(set(pub_ids))
            authors = list(
                PublicationAuthor.objects.select_related("publication")
                .filter(publication_id__in=pub_ids)
                .order_by("publication_id", "author_position")
            )
            dedup_pf = set()
            out_rows = []
            for a in authors:
                pid = str(a.publication_id)
                if not _matches_author_role(a.author_position, max_pos_map.get(pid, 0), author_role):
                    continue
                for fid, prof in active_faculty_map.items():
                    if a.faculty_id and str(a.faculty_id) == fid:
                        is_app = a.approval_status == ApprovalStatus.APPROVED and not a.is_removed
                        match_kind = "approved_linked" if is_app else "non_approved_linked"
                    elif author_names_match_for_slot(a.author_name, prof.full_name):
                        match_kind = "raw_name_match"
                        is_app = False
                    else:
                        continue
                    if (pid, fid) in dedup_pf:
                        continue
                    dedup_pf.add((pid, fid))
                    out_rows.append({
                        "id": fid,
                        **_safe_faculty_dict(prof),
                        "source_publication_id": pid,
                        "author_position": a.author_position,
                        "association_scope": "BOTH_SEPARATED",
                        "match_kind": match_kind,
                        "is_approved": is_app,
                    })
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            return TraversalOutput(
                target_entity="FacultyProfile",
                rows=sliced,
                total_count=total,
                truncated=total > len(sliced),
                pub_ids=tuple(sorted({r["source_publication_id"] for r in sliced})),
                faculty_ids=tuple(sorted({r["id"] for r in sliced})),
                dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
                author_ids=(),
                notes=("raw_matches_never_promoted_to_approved",),
            )
        # reverse: FacultyProfile -> Publication
        fids = [sid for sid in source_ids if sid in active_faculty_map]
        authors = list(
            PublicationAuthor.objects.select_related("publication")
            .filter(publication_id__in=list(public_pub_ids))
            .order_by("-publication__publication_year", "publication__title", "author_position")
        )
        max_pos_map = _pub_max_positions({str(a.publication_id) for a in authors})
        dedup_fp = set()
        out_rows = []
        for fid in fids:
            prof = active_faculty_map[fid]
            for a in authors:
                pid = str(a.publication_id)
                if not _matches_author_role(a.author_position, max_pos_map.get(pid, 0), author_role):
                    continue
                if a.faculty_id and str(a.faculty_id) == fid:
                    is_app = a.approval_status == ApprovalStatus.APPROVED and not a.is_removed
                    match_kind = "approved_linked" if is_app else "non_approved_linked"
                elif author_names_match_for_slot(a.author_name, prof.full_name):
                    match_kind = "raw_name_match"
                    is_app = False
                else:
                    continue
                if (pid, fid) in dedup_fp:
                    continue
                dedup_fp.add((pid, fid))
                out_rows.append({
                    "id": pid,
                    **_safe_pub_dict(a.publication),
                    "source_faculty_id": fid,
                    "author_position": a.author_position,
                    "association_scope": "BOTH_SEPARATED",
                    "match_kind": match_kind,
                    "is_approved": is_app,
                })
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        return TraversalOutput(
            target_entity="Publication",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=tuple(sorted({r["id"] for r in sliced})),
            faculty_ids=tuple(sorted({r["source_faculty_id"] for r in sliced})),
            dept_ids=(),
            author_ids=(),
            notes=("raw_matches_never_promoted_to_approved",),
        )

    # --- 4. faculty_department (FacultyProfile <-> Department) ---
    if rel.name == "faculty_department":
        if direction == "forward":
            fids = [sid for sid in source_ids if sid in active_faculty_map]
            dept_seen: set[str] = set()
            out_rows = []
            for fid in fids:
                prof = active_faculty_map[fid]
                did = str(prof.department_id)
                if did in dept_seen:
                    continue
                dept_seen.add(did)
                out_rows.append({"id": did, **_safe_dept_dict(prof.department), "source_faculty_id": fid})
            total = len(out_rows)
            sliced = out_rows[:max_intermediate]
            return TraversalOutput(
                target_entity="Department",
                rows=sliced,
                total_count=total,
                truncated=total > len(sliced),
                pub_ids=(),
                faculty_ids=tuple(sorted(fids)),
                dept_ids=tuple(sorted({r["id"] for r in sliced})),
                author_ids=(),
            )
        # reverse: Department -> FacultyProfile
        active_dept_ids = set(str(x) for x in Department.objects.filter(is_active=True, id__in=source_ids).values_list("id", flat=True))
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

    # --- 5. coauthored_with (Internal DDU faculty ONLY; direct=depth 1, 2-hop=depth 2) ---
    if rel.name == "coauthored_with":
        source_fids = [sid for sid in source_ids if sid in active_faculty_map]
        all_authors = list(
            PublicationAuthor.objects.select_related("publication")
            .filter(publication_id__in=list(public_pub_ids))
            .order_by("publication_id", "author_position")
        )
        by_pub: dict[str, list[PublicationAuthor]] = defaultdict(list)
        for a in all_authors:
            by_pub[str(a.publication_id)].append(a)

        # Build direct faculty-to-faculty edges (approved & raw tracked separately)
        def _direct_ddu_neighbors(seed_fid: str) -> dict[str, dict[str, Any]]:
            seed_prof = active_faculty_map[seed_fid]
            partners: dict[str, dict[str, Any]] = {}
            for pid, p_authors in by_pub.items():
                seed_slots = [
                    a for a in p_authors
                    if (a.faculty_id and str(a.faculty_id) == seed_fid)
                    or (a.faculty_id is None and author_names_match_for_slot(a.author_name, seed_prof.full_name))
                ]
                if not seed_slots:
                    continue
                seed_positions = {a.author_position for a in seed_slots}
                seed_approved = any(a.faculty_id and str(a.faculty_id) == seed_fid and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in seed_slots)
                for a in p_authors:
                    if a.author_position in seed_positions:
                        continue
                    if a.faculty_id is None:
                        continue  # External authors strictly excluded from coauthored_with!
                    pfid = str(a.faculty_id)
                    if pfid == seed_fid or pfid not in active_faculty_map:
                        continue
                    partner_approved = a.approval_status == ApprovalStatus.APPROVED and not a.is_removed
                    entry = partners.get(pfid)
                    if entry is None:
                        entry = {
                            "raw_pubs": set(),
                            "approved_pubs": set(),
                        }
                        partners[pfid] = entry
                    entry["raw_pubs"].add(pid)
                    if seed_approved and partner_approved:
                        entry["approved_pubs"].add(pid)
            return partners

        out_rows = []
        used_pubs: set[str] = set()
        used_fids: set[str] = set(source_fids)
        for sfid in source_fids:
            hop1 = _direct_ddu_neighbors(sfid)
            seen_partners: dict[str, int] = {}
            for pfid, stats in sorted(hop1.items()):
                # Include DDU partners that have at least one approved or raw shared public publication
                if not stats["approved_pubs"] and not stats["raw_pubs"]:
                    continue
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
                for mid_fid, mid_stats in sorted(hop1.items()):
                    if not mid_stats["approved_pubs"]:
                        continue
                    hop2 = _direct_ddu_neighbors(mid_fid)
                    for pfid, stats in sorted(hop2.items()):
                        if pfid == sfid or pfid in seen_partners or not stats["approved_pubs"]:
                            continue
                        seen_partners[pfid] = 2
                        used_pubs.update(stats["approved_pubs"])
                        used_fids.add(pfid)
                        out_rows.append({
                            "id": pfid,
                            **_safe_faculty_dict(active_faculty_map[pfid]),
                            "source_faculty_id": sfid,
                            "via_faculty_id": mid_fid,
                            "hop_distance": 2,
                            "author_type": AuthorType.DDU_FACULTY.value,
                            "shared_publication_ids": sorted(stats["raw_pubs"]),
                            "approved_publication_ids": sorted(stats["approved_pubs"]),
                            "raw_count": len(stats["raw_pubs"]),
                            "approved_count": len(stats["approved_pubs"]),
                            "association_scope": "BOTH_SEPARATED",
                        })

        out_rows.sort(key=lambda r: (r["hop_distance"], -r["raw_count"], -r["approved_count"], r["FacultyProfile.full_name"], r["id"]))
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        return TraversalOutput(
            target_entity="FacultyProfile",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=tuple(sorted(used_pubs)),
            faculty_ids=tuple(sorted(used_fids)),
            dept_ids=tuple(sorted({r["FacultyProfile.department_id"] for r in sliced})),
            author_ids=(),
            notes=("ddu_faculty_only", "raw_and_approved_reported_separately"),
        )

    # --- 6. coauthored_with_listed (DDU faculty + external listed authors; RAW_WITH_APPROVED) ---
    if rel.name == "coauthored_with_listed":
        source_fids = [sid for sid in source_ids if sid in active_faculty_map]
        all_authors = list(
            PublicationAuthor.objects.select_related("publication")
            .filter(publication_id__in=list(public_pub_ids))
            .order_by("publication_id", "author_position")
        )
        by_pub = defaultdict(list)
        for a in all_authors:
            by_pub[str(a.publication_id)].append(a)

        out_rows = []
        used_pubs = set()
        used_fids = set(source_fids)
        used_author_ids: set[str] = set()
        ambiguous_external_seen = False

        def _collect_listed_partners(seed_fid: str) -> tuple[dict[str, dict[str, Any]], set[str]]:
            seed_prof = active_faculty_map[seed_fid]
            partners: dict[str, dict[str, Any]] = {}
            ddu_neighbors: set[str] = set()
            for pid, p_authors in by_pub.items():
                # Exclude source faculty's own slot even when unlinked (faculty_id IS NULL)!
                seed_slots = [
                    a for a in p_authors
                    if (a.faculty_id and str(a.faculty_id) == seed_fid)
                    or (a.faculty_id is None and author_names_match_for_slot(a.author_name, seed_prof.full_name))
                ]
                if not seed_slots:
                    continue
                seed_positions = {a.author_position for a in seed_slots}
                seed_approved = any(a.faculty_id and str(a.faculty_id) == seed_fid and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in seed_slots)
                for a in p_authors:
                    if a.author_position in seed_positions:
                        continue
                    if a.faculty_id and str(a.faculty_id) == seed_fid:
                        continue
                    if a.faculty_id is None and author_names_match_for_slot(a.author_name, seed_prof.full_name):
                        continue

                    if a.faculty_id is not None and str(a.faculty_id) in active_faculty_map:
                        pfid = str(a.faculty_id)
                        pkey = f"ddu:{pfid}"
                        atype = AuthorType.DDU_FACULTY.value
                        display_name = active_faculty_map[pfid].full_name
                        is_ambig = False
                        is_app = seed_approved and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed
                        ddu_neighbors.add(pfid)
                    else:
                        pkey, is_ambig = _external_partner_key(a)
                        atype = AuthorType.EXTERNAL_AUTHOR.value
                        display_name = a.author_name
                        is_app = False  # External authors ALWAYS have approved_count=0!

                    entry = partners.get(pkey)
                    if entry is None:
                        entry = {
                            "partner_key": pkey,
                            "author_id": str(a.id),
                            "faculty_id": str(a.faculty_id) if (a.faculty_id and str(a.faculty_id) in active_faculty_map) else None,
                            "author_name": display_name,
                            "author_type": atype,
                            "is_ambiguous_external": is_ambig,
                            "raw_pubs": set(),
                            "approved_pubs": set(),
                            "author_ids": set(),
                        }
                        partners[pkey] = entry
                    entry["raw_pubs"].add(pid)
                    entry["author_ids"].add(str(a.id))
                    if is_app:
                        entry["approved_pubs"].add(pid)
            return partners, ddu_neighbors

        for sfid in source_fids:
            hop1_partners, hop1_ddu = _collect_listed_partners(sfid)
            seen_pkeys: set[str] = set()
            for pkey, entry in sorted(hop1_partners.items()):
                seen_pkeys.add(pkey)
                used_pubs.update(entry["raw_pubs"])
                used_author_ids.update(entry["author_ids"])
                if entry["faculty_id"]:
                    used_fids.add(entry["faculty_id"])
                if entry["is_ambiguous_external"]:
                    ambiguous_external_seen = True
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
                    "shared_publication_ids": sorted(entry["raw_pubs"]),
                    "approved_publication_ids": sorted(entry["approved_pubs"]),
                    "raw_count": len(entry["raw_pubs"]),
                    "approved_count": len(entry["approved_pubs"]),
                    "association_scope": "RAW_LISTED_ALL",
                })
            if depth >= 2:
                for mid_fid in sorted(hop1_ddu):
                    hop2_partners, _ = _collect_listed_partners(mid_fid)
                    for pkey, entry in sorted(hop2_partners.items()):
                        if pkey == f"ddu:{sfid}" or pkey in seen_pkeys:
                            continue
                        seen_pkeys.add(pkey)
                        used_pubs.update(entry["raw_pubs"])
                        used_author_ids.update(entry["author_ids"])
                        if entry["faculty_id"]:
                            used_fids.add(entry["faculty_id"])
                        if entry["is_ambiguous_external"]:
                            ambiguous_external_seen = True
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
                            "is_ambiguous_external": entry["is_ambiguous_external"],
                            "shared_publication_ids": sorted(entry["raw_pubs"]),
                            "approved_publication_ids": sorted(entry["approved_pubs"]),
                            "raw_count": len(entry["raw_pubs"]),
                            "approved_count": len(entry["approved_pubs"]),
                            "association_scope": "RAW_LISTED_ALL",
                        })

        out_rows.sort(key=lambda r: (r["hop_distance"], -r["raw_count"], -r["approved_count"], r["PublicationAuthor.author_name"], r["partner_key"]))
        total = len(out_rows)
        sliced = out_rows[:max_intermediate]
        notes = ["raw_listed_all_with_approved_counts", "external_authors_approved_count_zero"]
        if ambiguous_external_seen:
            notes.append("ambiguous_initial_only_external_names_kept_separate")
        return TraversalOutput(
            target_entity="PublicationAuthor",
            rows=sliced,
            total_count=total,
            truncated=total > len(sliced),
            pub_ids=tuple(sorted(used_pubs)),
            faculty_ids=tuple(sorted(used_fids)),
            dept_ids=(),
            author_ids=tuple(sorted(used_author_ids)),
            notes=tuple(notes),
        )

    raise RuntimeContractError(f"Unimplemented relationship '{rel.name}'.")
