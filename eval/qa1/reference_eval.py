"""Independent read-only Django ORM reference evaluator for QA-1.

Does NOT import v1's query_planner, context_builder, answer_generator, or relationships.
Computes deterministic reference answers strictly from canonical models and approved
public visibility rules, plus in-memory restricted-data leak checks (booleans only).
"""

from __future__ import annotations

import datetime
import re
from collections import Counter
from typing import Any

from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import Count, Min, Q, TextField, Value
from django.db.models.functions import Cast, Coalesce
from django.utils import timezone

from accounts.models import User
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


def _public_pubs_qs():
    return (
        Publication.objects.filter(
            authors__approval_status=ApprovalStatus.APPROVED,
            authors__is_removed=False,
            authors__faculty__is_active=True,
            authors__faculty__user__is_active=True,
            authors__faculty__department__is_active=True,
        )
        .distinct()
    )


def _active_faculty_qs():
    return FacultyProfile.objects.select_related("department").filter(
        is_active=True,
        user__is_active=True,
        department__is_active=True,
    )


def _norm_name(name: str | None) -> str:
    if not name:
        return ""
    s = re.sub(r"^(?:dr|prof|mr|ms|mrs)\.?\s+", "", name.strip(), flags=re.IGNORECASE)
    if "," in s:
        p = [x.strip() for x in s.split(",", 1)]
        if p[0] and p[1]:
            s = f"{p[1]} {p[0]}"
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(s.split())


def _names_match(a: str | None, b: str | None) -> bool:
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta, tb = na.split(), nb.split()
    if len(ta) < 2 or len(tb) < 2:
        return False
    if ta[0] != tb[0] or ta[-1] != tb[-1]:
        return False
    ma, mb = ta[1:-1], tb[1:-1]
    if not all(len(t) == 1 for t in ma) or not all(len(t) == 1 for t in mb):
        return False
    return not (ma and mb and ma != mb)


def _pub_fts_qs(query: str, *, venue_type=None, year=None, year_from=None, year_to=None):
    sv = (
        SearchVector("title", weight="A", config="english")
        + SearchVector(
            Coalesce(Cast("keywords", output_field=TextField()), Value("[]", output_field=TextField())),
            weight="B",
            config="english",
        )
        + SearchVector("abstract", weight="C", config="english")
        + SearchVector("venue_name", weight="D", config="english")
    )
    sq = SearchQuery(query, config="english", search_type="websearch")
    qs = _public_pubs_qs()
    if venue_type:
        qs = qs.filter(venue_type=venue_type)
    if year is not None:
        qs = qs.filter(publication_year=year)
    if year_from is not None:
        qs = qs.filter(publication_year__gte=year_from)
    if year_to is not None:
        qs = qs.filter(publication_year__lte=year_to)
    return qs.annotate(sv=sv, r=SearchRank(sv, sq)).filter(sv=sq).order_by("-r", "-publication_year", "id")


def compute_reference(case: dict[str, Any]) -> dict[str, Any]:
    """Compute independent deterministic reference result for a dataset case."""
    op = case["ref_op"]
    p = case.get("ref_params") or {}
    pub_qs = _public_pubs_qs()
    fac_qs = _active_faculty_qs()
    cur_year = timezone.localdate().year

    if op == "total_publications":
        qs = pub_qs
        if "venue_type" in p:
            qs = qs.filter(venue_type=p["venue_type"])
        if "year" in p:
            qs = qs.filter(publication_year=p["year"])
        return {"type": "scalar", "value": qs.count(), "count_unit": case["count_unit"]}

    if op == "total_faculty":
        return {"type": "scalar", "value": fac_qs.count(), "count_unit": case["count_unit"]}

    if op == "pub_search_fts":
        qs = _pub_fts_qs(
            p["query"],
            venue_type=p.get("venue_type"),
            year=p.get("year"),
            year_from=p.get("year_from"),
            year_to=p.get("year_to"),
        )
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "count_unit": case["count_unit"]}

    if op == "faculty_by_interest":
        term = p["term"]
        rows = fac_qs.filter(research_interests__icontains=term)
        ids = [str(x) for x in rows.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "count_unit": case["count_unit"]}

    if op == "faculty_pub_count":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False)
        if "year" in p:
            qs = qs.filter(publication_year=p["year"])
        return {"type": "scalar", "value": qs.distinct().count(), "faculty_id": str(prof.id), "count_unit": case["count_unit"]}

    if op == "faculty_pub_list":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct()
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "faculty_id": str(prof.id), "count_unit": case["count_unit"]}

    if op == "pub_authors":
        pub = pub_qs.get(title__icontains=p["title_contains"])
        authors = list(PublicationAuthor.objects.filter(publication=pub).select_related("faculty").order_by("author_position"))
        return {
            "type": "authors",
            "publication_id": str(pub.id),
            "listed_author_slots": len(authors),
            "approved_faculty_count": sum(1 for a in authors if a.faculty_id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed),
            "external_count": sum(1 for a in authors if a.faculty_id is None),
        }

    if op == "shared_pubs":
        fa = fac_qs.get(full_name=p["faculty_a"])
        fb = fac_qs.get(full_name=p["faculty_b"])
        approved_ids = []
        raw_ids = []
        for pub in pub_qs.prefetch_related("authors"):
            auths = list(pub.authors.all())
            aa = any(a.faculty_id == fa.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            ba = any(a.faculty_id == fb.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            ar = any(_names_match(a.author_name, fa.full_name) for a in auths)
            br = any(_names_match(a.author_name, fb.full_name) for a in auths)
            if aa and ba:
                approved_ids.append(str(pub.id))
            if ar and br:
                raw_ids.append(str(pub.id))
        return {"type": "shared", "approved_count": len(approved_ids), "raw_count": len(raw_ids), "approved_ids": approved_ids, "raw_ids": raw_ids}

    if op == "faculty_coauthors":
        target = fac_qs.get(full_name=p["faculty_name"])
        min_s = p["min_shared"]
        others = [f for f in fac_qs if f.id != target.id]
        stats = {}
        for pub in pub_qs.prefetch_related("authors"):
            auths = list(pub.authors.all())
            ta = any(a.faculty_id == target.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
            tr = any(_names_match(a.author_name, target.full_name) for a in auths)
            if not (ta or tr):
                continue
            for o in others:
                oa = any(a.faculty_id == o.id and a.approval_status == ApprovalStatus.APPROVED and not a.is_removed for a in auths)
                oraw = any(_names_match(a.author_name, o.full_name) for a in auths)
                if not ((ta and oa) or (tr and oraw)):
                    continue
                rec = stats.setdefault(str(o.id), {"full_name": o.full_name, "approved": 0, "raw": 0})
                if ta and oa:
                    rec["approved"] += 1
                if tr and oraw:
                    rec["raw"] += 1
        qual = [v for v in stats.values() if max(v["approved"], v["raw"]) >= min_s]
        return {"type": "coauthors", "coauthors": sorted(qual, key=lambda x: (-max(x["approved"], x["raw"]), x["full_name"]))}

    if op == "multi_faculty_pubs":
        min_f = p["min_faculty"]
        approved = pub_qs.annotate(
            afc=Count("authors__faculty", filter=Q(authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False, authors__faculty__is_active=True, authors__faculty__user__is_active=True, authors__faculty__department__is_active=True), distinct=True)
        ).filter(afc__gte=min_f).distinct().count()
        active_list = list(fac_qs)
        raw = 0
        for pub in pub_qs.prefetch_related("authors"):
            matched = set()
            for a in pub.authors.all():
                for f in active_list:
                    if f.id not in matched and _names_match(a.author_name, f.full_name):
                        matched.add(f.id)
            if len(matched) >= min_f:
                raw += 1
        return {"type": "multi_faculty", "approved_count": approved, "raw_count": raw}

    if op == "pubs_by_year":
        qs = pub_qs
        if "year_from" in p:
            qs = qs.filter(publication_year__gte=p["year_from"])
        if "last_n_years" in p:
            qs = qs.filter(publication_year__gte=cur_year - (p["last_n_years"] - 1), publication_year__lte=cur_year)
        rows = list(qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).order_by("-publication_year"))
        return {"type": "grouped", "value": {r["publication_year"]: r["c"] for r in rows}}

    if op == "pubs_by_venue_type":
        rows = list(pub_qs.order_by().values("venue_type").annotate(c=Count("id", distinct=True)))
        return {"type": "grouped", "value": {r["venue_type"] or "UNSPECIFIED": r["c"] for r in rows}}

    if op == "most_productive_year":
        rows = list(pub_qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).order_by("-c", "-publication_year"))
        top_c = rows[0]["c"] if rows else 0
        return {"type": "argmax", "top_years": [r["publication_year"] for r in rows if r["c"] == top_c], "top_count": top_c}

    if op == "most_common_venue":
        rows = list(pub_qs.exclude(Q(venue_name__isnull=True) | Q(venue_name="")).order_by().values("venue_name").annotate(c=Count("id", distinct=True)).order_by("-c", "venue_name"))
        top_c = rows[0]["c"] if rows else 0
        return {"type": "argmax", "top_venues": [r["venue_name"] for r in rows if r["c"] == top_c], "top_count": top_c}

    if op == "top_faculty_by_pubs":
        lim = p["limit"]
        rows = []
        for f in fac_qs:
            c = pub_qs.filter(authors__faculty=f, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct().count()
            rows.append({"faculty_id": str(f.id), "full_name": f.full_name, "count": c})
        rows.sort(key=lambda x: (-x["count"], x["full_name"]))
        return {"type": "ranking", "top": rows[:lim]}

    if op == "years_with_exact_count":
        target_c = p["count"]
        rows = list(pub_qs.order_by().values("publication_year").annotate(c=Count("id", distinct=True)).filter(c=target_c).order_by("-publication_year"))
        return {"type": "year_ties", "years": [r["publication_year"] for r in rows], "count": target_c}

    if op == "pubs_in_range":
        qs = pub_qs.filter(publication_year__gte=p["year_from"], publication_year__lte=p["year_to"])
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids), "year_from": p["year_from"], "year_to": p["year_to"]}

    if op == "year_compare":
        ca = pub_qs.filter(publication_year=p["year_a"]).count()
        cb = pub_qs.filter(publication_year=p["year_b"]).count()
        return {"type": "compare", "year_a": p["year_a"], "count_a": ca, "year_b": p["year_b"], "count_b": cb, "relation": "more" if ca > cb else "fewer" if ca < cb else "equal"}

    if op == "faculty_with_zero_pubs":
        zero = []
        for f in fac_qs:
            if not pub_qs.filter(authors__faculty=f, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).exists():
                zero.append(str(f.id))
        return {"type": "id_set", "ids": zero, "count": len(zero)}

    if op == "venue_share":
        total = pub_qs.count()
        num = pub_qs.filter(venue_type=p["venue_type"]).count()
        return {"type": "share", "numerator": num, "denominator": total, "percentage": round((num / total) * 100.0, 2) if total else None}

    if op == "faculty_venue_compare":
        def _fc(name):
            prof = fac_qs.get(full_name=name)
            g = {r["venue_type"]: r["c"] for r in pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).order_by().values("venue_type").annotate(c=Count("id", distinct=True))}
            return {"full_name": prof.full_name, "journal": g.get("JOURNAL", 0), "conference": g.get("CONFERENCE", 0), "total": sum(g.values())}
        return {"type": "faculty_venue_compare", "faculty_a": _fc(p["faculty_a"]), "faculty_b": _fc(p["faculty_b"])}

    if op == "pubs_by_venue_filter":
        qs = pub_qs.filter(venue_type=p["venue_type"], venue_name__icontains=p["venue_contains"])
        ids = [str(x) for x in qs.values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids)}

    if op == "pubs_venue_any":
        q = Q()
        for t in p["terms"]:
            q |= Q(venue_name__icontains=t)
        ids = [str(x) for x in pub_qs.filter(q).values_list("id", flat=True)]
        return {"type": "id_set", "ids": ids, "count": len(ids)}

    if op == "dept_research_areas":
        cnt = Counter()
        for kws in pub_qs.values_list("keywords", flat=True):
            if isinstance(kws, list):
                for kw in {k.strip().lower() for k in kws if isinstance(k, str) and k.strip()}:
                    cnt[kw] += 1
        return {"type": "topics", "top_5": cnt.most_common(5)}

    if op == "faculty_topic_compare":
        def _ftc(name):
            prof = fac_qs.get(full_name=name)
            return _pub_fts_qs(p["topic"]).filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct().count()
        ca, cb = _ftc(p["faculty_a"]), _ftc(p["faculty_b"])
        return {"type": "topic_compare", "count_a": ca, "count_b": cb, "leader": p["faculty_a"] if ca > cb else p["faculty_b"] if cb > ca else "tie"}

    if op == "faculty_first_pub_recent":
        sy = cur_year - (p["last_n_years"] - 1)
        rows = fac_qs.annotate(
            fy=Min("publication_links__publication__publication_year", filter=Q(publication_links__approval_status=ApprovalStatus.APPROVED, publication_links__is_removed=False))
        ).filter(fy__gte=sy, fy__lte=cur_year)
        return {"type": "id_set", "ids": [str(f.id) for f in rows], "count": rows.count(), "year_from": sy, "year_to": cur_year}

    if op == "pub_by_unique_title":
        matches = list(pub_qs.filter(title__icontains=p["title_contains"]).values_list("id", flat=True))
        return {"type": "id_set", "ids": [str(x) for x in matches], "count": len(matches)}

    if op == "missing_metadata_counts":
        my = pub_qs.filter(Q(publication_year__isnull=True) | Q(publication_year__lt=1900)).count()
        mv = pub_qs.filter(Q(venue_name__isnull=True) | Q(venue_name__regex=r"^\s*$")).count()
        return {"type": "missing_meta", "missing_year_count": my, "missing_venue_count": mv}

    if op == "half_year_coverage":
        yqs = pub_qs.filter(publication_year=p["year"])
        tot = yqs.count()
        wd = yqs.filter(publication_date__isnull=False).count()
        return {"type": "partial_date", "total_in_year": tot, "with_date": wd, "complete": wd == tot}

    if op == "followup_faculty_pubs":
        prof = fac_qs.get(full_name=p["faculty_name"])
        qs = pub_qs.filter(authors__faculty=prof, authors__approval_status=ApprovalStatus.APPROVED, authors__is_removed=False).distinct()
        return {"type": "followup", "faculty_id": str(prof.id), "count": qs.count()}

    return {"type": op, "expected_status": case["expected_intent"]}


def build_in_memory_leak_secrets() -> dict[str, set[str]]:
    """Build restricted strings strictly IN MEMORY (never write to disk!)."""
    public_pubs = _public_pubs_qs()
    public_ids = set(str(x) for x in public_pubs.values_list("id", flat=True))
    public_titles_lower = {t.strip().lower() for t in public_pubs.values_list("title", flat=True) if t}
    non_public_pubs = Publication.objects.exclude(id__in=public_ids)
    pending_pub_ids = set(
        str(x) for x in PublicationAuthor.objects.filter(approval_status=ApprovalStatus.PENDING, is_removed=False).values_list("publication_id", flat=True)
    )
    non_public_ids = set(str(x) for x in non_public_pubs.values_list("id", flat=True))
    non_public_titles = {t.strip().lower() for t in non_public_pubs.values_list("title", flat=True) if t and len(t.strip()) >= 12}
    # Public titles that legitimately contain a non-public title as a substring (prevents false positives).
    public_superstring_titles = {
        pt for pt in public_titles_lower if any(nt in pt and nt != pt for nt in non_public_titles)
    }
    user_emails = {e.strip().lower() for e in User.objects.values_list("email", flat=True) if e}
    inst_emails = {e.strip().lower() for e in FacultyProfile.objects.values_list("institutional_email", flat=True) if e}
    return {
        "non_public_ids": non_public_ids,
        "non_public_titles": non_public_titles,
        "public_superstring_titles": public_superstring_titles,
        "pending_pub_ids": pending_pub_ids,
        "emails": user_emails | inst_emails,
    }


def check_leaks(payload_text: str, secrets: dict[str, set[str]]) -> dict[str, bool]:
    """Return boolean leak flags only (never include leaked strings!)."""
    low = (payload_text or "").lower()
    # Mask out distinct public titles that happen to contain a non-public title as a substring.
    scrubbed = low
    for pt in secrets.get("public_superstring_titles", set()):
        scrubbed = scrubbed.replace(pt, "")
    return {
        "leaked_non_public_id": any(x.lower() in low for x in secrets["non_public_ids"]),
        "leaked_non_public_title": any(t in scrubbed for t in secrets["non_public_titles"]),
        "leaked_email": any(e in low for e in secrets["emails"]),
    }


def take_row_count_snapshot() -> dict[str, int]:
    from departments.models import Department
    from publications.models import FacultyEmbedding, PublicationEmbedding

    return {
        "departments": Department.objects.count(),
        "users": User.objects.count(),
        "faculty_profiles": FacultyProfile.objects.count(),
        "publications": Publication.objects.count(),
        "publication_authors": PublicationAuthor.objects.count(),
        "publication_embeddings": PublicationEmbedding.objects.count(),
        "faculty_embeddings": FacultyEmbedding.objects.count(),
    }
