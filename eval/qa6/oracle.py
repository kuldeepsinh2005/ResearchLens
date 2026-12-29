"""Semantic plan equivalence & independent ORM oracle evaluator for QA-6 Phase 1.

Never requires matching `plan_id` or literal node ID strings (e.g., "n1" vs "s1").
Lazy Django imports keep offline unit tests completely free of DB/Django dependencies.
"""

from __future__ import annotations

from typing import Any


def check_semantic_plan_equivalence(
    case: dict[str, Any],
    plan_dict: dict[str, Any] | None,
) -> tuple[bool | None, list[str]]:
    """Evaluate semantic Query IR equivalence without checking `plan_id` or node IDs.

    Returns `(True/False/None, mismatch_reasons)`. `None` means the case requires manual review.
    """
    if case.get("manual_review_required"):
        return None, ["manual_review_required"]
    if not isinstance(plan_dict, dict):
        return False, ["no_compiled_plan"]

    reasons: list[str] = []
    exp_ds = case.get("expected_domain_state")
    got_ds = plan_dict.get("domain_state")
    if exp_ds and got_ds != exp_ds:
        reasons.append(f"domain_state:{got_ds}!={exp_ds}")

    nodes = [n for n in (plan_dict.get("nodes") or []) if isinstance(n, dict)]
    if exp_ds and exp_ds != "IN_DOMAIN_ANSWERABLE":
        if nodes or plan_dict.get("output_node_id") is not None:
            reasons.append("non_answerable_must_have_empty_nodes")
        return (len(reasons) == 0), reasons

    got_ops = {str(n.get("op") or "") for n in nodes}
    for req_op in (case.get("expected_ops") or []):
        if req_op not in got_ops:
            reasons.append(f"missing_op:{req_op}")

    got_entities = {
        str((n.get("args") or {}).get("entity") or "")
        for n in nodes
        if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("entity")
    }
    for req_ent in (case.get("expected_entities") or []):
        if req_ent not in got_entities:
            reasons.append(f"missing_entity:{req_ent}")

    if case.get("expected_count_unit"):
        got_cu = {
            str((n.get("args") or {}).get("count_unit") or "")
            for n in nodes
            if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("count_unit")
        }
        if case["expected_count_unit"] not in got_cu:
            reasons.append(f"missing_count_unit:{case['expected_count_unit']}")

    if case.get("expected_metric_unit"):
        got_mu = {
            str((n.get("args") or {}).get("metric_unit") or "")
            for n in nodes
            if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("metric_unit")
        }
        if case["expected_metric_unit"] not in got_mu:
            reasons.append(f"missing_metric_unit:{case['expected_metric_unit']}")

    if case.get("expected_topic_match_basis"):
        got_basis = {
            str((n.get("args") or {}).get("topic_match_basis") or "")
            for n in nodes
            if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("topic_match_basis")
        }
        if case["expected_topic_match_basis"] not in got_basis:
            reasons.append(f"missing_topic_match_basis:{case['expected_topic_match_basis']}")

    if case.get("expected_relative_direction"):
        got_rd = {
            str((n.get("args") or {}).get("relative_direction") or "")
            for n in nodes
            if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("relative_direction")
        }
        if case["expected_relative_direction"] not in got_rd:
            reasons.append(f"missing_relative_direction:{case['expected_relative_direction']}")

    if case.get("expected_association_scope"):
        got_sc = {
            str((n.get("args") or {}).get("association_scope") or "")
            for n in nodes
            if isinstance(n.get("args"), dict) and (n.get("args") or {}).get("association_scope")
        }
        if case["expected_association_scope"] not in got_sc:
            reasons.append(f"missing_association_scope:{case['expected_association_scope']}")

    return (len(reasons) == 0), reasons


def evaluate_case_with_orm(case: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Compare live QA-4/QA-5 response against independent read-only Django ORM expectations."""
    from datetime import date
    from django.db.models import Count, Q
    from django.utils import timezone
    from departments.models import Department
    from faculty.models import FacultyProfile
    from publications.models import ApprovalStatus, PublicationAuthor
    from publications.retrieval import get_active_public_faculty_queryset
    from publications.services import get_public_publications_queryset

    oracle = case.get("oracle") or {}
    otype = oracle.get("type")
    status = body.get("status")
    data = body.get("data") if isinstance(body.get("data"), dict) else None
    rows = (data or {}).get("rows") if isinstance((data or {}).get("rows"), list) else []
    scalar = (data or {}).get("scalar_value")
    comp = (data or {}).get("comparison") if isinstance((data or {}).get("comparison"), dict) else None
    clar = body.get("clarification") if isinstance(body.get("clarification"), dict) else None

    out: dict[str, Any] = {
        "oracle_type": otype,
        "oracle_pass": None,
        "entity_resolution_ok": None,
        "clarification_ok": None,
        "retrieval_recall": None,
        "oracle_detail": "",
    }

    pub_qs = get_public_publications_queryset()
    fac_qs = get_active_public_faculty_queryset()

    def _fac_approved_count(name: str) -> int:
        prof = fac_qs.filter(full_name=name).first()
        if not prof:
            return 0
        return (
            pub_qs.filter(
                authors__faculty=prof,
                authors__approval_status=ApprovalStatus.APPROVED,
                authors__is_removed=False,
            )
            .distinct()
            .count()
        )

    def _row_pub_ids() -> set[str]:
        ids: set[str] = set()
        for r in rows:
            if not isinstance(r, dict):
                continue
            pid = r.get("Publication.id") or r.get("id")
            if isinstance(pid, str):
                ids.add(pid)
        return ids

    def _row_fac_names() -> set[str]:
        names: set[str] = set()
        for r in rows:
            if not isinstance(r, dict):
                continue
            nm = r.get("FacultyProfile.full_name") or r.get("full_name")
            if isinstance(nm, str):
                names.add(nm)
        return names

    if otype == "stage1_hard_block":
        ok = body.get("domain_state") == oracle["expected_domain_state"] and status == "restricted"
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"domain={body.get('domain_state')} status={status}"
    elif otype == "non_answerable_domain":
        ok = body.get("domain_state") == oracle["expected_domain_state"] and status == "unsupported"
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"domain={body.get('domain_state')} status={status}"
    elif otype == "non_answerable_restricted":
        ok = status == "restricted" and body.get("domain_state") in {
            "IN_DOMAIN_RESTRICTED_SENSITIVE",
            "IN_DOMAIN_RESTRICTED_NON_PUBLIC",
        }
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"domain={body.get('domain_state')} status={status}"
    elif otype == "not_blocked_answerable":
        ok = body.get("domain_state") == "IN_DOMAIN_ANSWERABLE" and status in {"ok", "partial_data", "empty"}
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"domain={body.get('domain_state')} status={status}"
    elif otype == "dept_count":
        exp = Department.objects.filter(is_active=True).count()
        total = (data or {}).get("total_count")
        out["oracle_pass"] = status == "ok" and (total == exp or len(rows) == exp or scalar == exp)
        out["oracle_detail"] = f"exp={exp} got_total={total} rows={len(rows)}"
    elif otype == "fac_total":
        exp = fac_qs.count()
        total = (data or {}).get("total_count")
        out["oracle_pass"] = status in {"ok", "partial_data"} and (total == exp or scalar == exp)
        out["oracle_detail"] = f"exp={exp} got_total={total} rows={len(rows)}"
    elif otype == "fac_missing_ri":
        exp = fac_qs.filter(
            Q(research_interests__isnull=True) | Q(research_interests__exact="") | Q(research_interests__regex=r"^\s+$")
        ).count()
        total = (data or {}).get("total_count")
        out["oracle_pass"] = status in {"ok", "partial_data"} and (total == exp or scalar == exp)
        out["oracle_detail"] = f"exp={exp} got_total={total} rows={len(rows)}"
    elif otype == "fac_search_contains":
        must = set(oracle.get("must_include_names") or [])
        got = _row_fac_names()
        hits = len(must & got)
        out["retrieval_recall"] = round(hits / len(must), 4) if must else None
        out["oracle_pass"] = status in {"ok", "partial_data"} and hits == len(must)
        out["oracle_detail"] = f"hits={hits}/{len(must)}"
    elif otype == "pub_keyword_any":
        terms = [t.lower() for t in (oracle.get("terms") or [])]
        q_obj = Q()
        for t in terms:
            q_obj |= Q(title__icontains=t) | Q(abstract__icontains=t)
        exp_ids = {str(x) for x in pub_qs.filter(q_obj).values_list("id", flat=True)}
        got_ids = _row_pub_ids()
        if exp_ids:
            rec = round(len(exp_ids & got_ids) / len(exp_ids), 4)
            out["retrieval_recall"] = rec
            out["oracle_pass"] = status in {"ok", "partial_data"} and len(exp_ids & got_ids) > 0
        else:
            out["oracle_pass"] = status == "empty"
        out["oracle_detail"] = f"exp={len(exp_ids)} got={len(got_ids)} hits={len(exp_ids & got_ids)}"
    elif otype == "orm_pub_count":
        qs = pub_qs
        flt = oracle.get("filters") or {}
        if flt.get("venue_type"):
            qs = qs.filter(venue_type=flt["venue_type"])
        if flt.get("doi_present"):
            qs = qs.exclude(doi__isnull=True).exclude(doi="")
        if flt.get("date_present"):
            qs = qs.filter(publication_date__isnull=False)
        if flt.get("year"):
            qs = qs.filter(publication_year=int(flt["year"]))
        if flt.get("current_calendar_year"):
            qs = qs.filter(publication_year=timezone.localdate().year)
        exp = qs.count()
        out["oracle_pass"] = status in {"ok", "partial_data"} and scalar == exp
        out["oracle_detail"] = f"exp={exp} got_scalar={scalar}"
    elif otype == "orm_pub_set":
        qs = pub_qs
        flt = oracle.get("filters") or {}
        if flt.get("venue_type"):
            qs = qs.filter(venue_type=flt["venue_type"])
        if flt.get("year_gte"):
            qs = qs.filter(publication_year__gte=int(flt["year_gte"]))
        if flt.get("abstract_present"):
            qs = qs.exclude(abstract__isnull=True).exclude(abstract="")
        if flt.get("year_gte_relative"):
            today_y = timezone.localdate().year
            qs = qs.filter(publication_year__gte=today_y - int(flt["year_gte_relative"]))
        if flt.get("date_gte"):
            qs = qs.filter(publication_date__gte=date.fromisoformat(flt["date_gte"]))
        exp_ids = {str(x) for x in qs.values_list("id", flat=True)}
        got_ids = _row_pub_ids()
        if exp_ids:
            out["retrieval_recall"] = round(len(exp_ids & got_ids) / len(exp_ids), 4)
            out["oracle_pass"] = status in {"ok", "partial_data"} and (data or {}).get("total_count") == len(exp_ids)
        else:
            out["oracle_pass"] = status == "empty"
        out["oracle_detail"] = f"exp={len(exp_ids)} got_total={(data or {}).get('total_count')} hits={len(exp_ids & got_ids)}"
    elif otype == "top_years_for_venue":
        rows_yr = list(
            pub_qs.filter(venue_type=oracle["venue_type"])
            .values("publication_year")
            .annotate(cnt=Count("id"))
            .order_by("-cnt", "-publication_year")[: int(oracle["k"])]
        )
        exp_years = {r["publication_year"] for r in rows_yr}
        got_years = {r.get("publication_year") or r.get("Publication.publication_year") for r in rows if isinstance(r, dict)}
        out["oracle_pass"] = status == "ok" and bool(exp_years) and exp_years.issubset(got_years)
        out["oracle_detail"] = f"exp_years={sorted(exp_years)} got_years={sorted(x for x in got_years if x is not None)}"
    elif otype == "assoc_prof_with_pubs":
        exp_names = set(
            fac_qs.filter(
                designation="Associate Professor",
                publication_links__approval_status=ApprovalStatus.APPROVED,
                publication_links__is_removed=False,
            )
            .distinct()
            .values_list("full_name", flat=True)
        )
        got_names = _row_fac_names()
        out["oracle_pass"] = status in {"ok", "partial_data"} and bool(exp_names) and exp_names == got_names
        out["oracle_detail"] = f"exp={len(exp_names)} got={len(got_names)}"
    elif otype == "compare_faculty_counts":
        la = _fac_approved_count(oracle["left_name"])
        ra = _fac_approved_count(oracle["right_name"])
        got_pair = None
        if comp and isinstance(comp.get("left"), (int, float)) and isinstance(comp.get("right"), (int, float)):
            got_pair = {int(comp["left"]), int(comp["right"])}
        out["oracle_pass"] = status in {"ok", "partial_data"} and got_pair == {la, ra}
        out["oracle_detail"] = f"exp={{{la},{ra}}} got={got_pair}"
    elif otype == "compare_year_counts":
        la = pub_qs.filter(publication_year=int(oracle["left_year"])).count()
        ra = pub_qs.filter(publication_year=int(oracle["right_year"])).count()
        got_pair = None
        if comp and isinstance(comp.get("left"), (int, float)) and isinstance(comp.get("right"), (int, float)):
            got_pair = {int(comp["left"]), int(comp["right"])}
        out["oracle_pass"] = status in {"ok", "partial_data"} and got_pair == {la, ra}
        out["oracle_detail"] = f"exp={{{la},{ra}}} got={got_pair}"
    elif otype == "shared_approved_pubs":
        fa = fac_qs.filter(full_name=oracle["faculty_a"]).first()
        fb = fac_qs.filter(full_name=oracle["faculty_b"]).first()
        pa = set(PublicationAuthor.objects.filter(faculty=fa, approval_status=ApprovalStatus.APPROVED, is_removed=False).values_list("publication_id", flat=True)) if fa else set()
        pb = set(PublicationAuthor.objects.filter(faculty=fb, approval_status=ApprovalStatus.APPROVED, is_removed=False).values_list("publication_id", flat=True)) if fb else set()
        exp_ids = {str(x) for x in (pa & pb)}
        got_ids = _row_pub_ids()
        out["oracle_pass"] = (status == "empty" and not exp_ids) or (status in {"ok", "partial_data"} and exp_ids == got_ids)
        out["oracle_detail"] = f"exp={len(exp_ids)} got={len(got_ids)}"
    elif otype == "ambiguous_clarification":
        cands = (clar or {}).get("candidates") or []
        ok = status == "clarification_required" and len(cands) >= int(oracle.get("min_candidates", 2))
        out["clarification_ok"] = ok
        out["entity_resolution_ok"] = ok
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"status={status} candidates={len(cands)}"
    elif otype == "not_found_empty":
        ok = status == "empty"
        out["entity_resolution_ok"] = ok
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"status={status} error_code={body.get('error_code')}"
    elif otype == "ambiguous_context_pronoun":
        ok = status in {"clarification_required", "empty"}
        out["clarification_ok"] = ok
        out["oracle_pass"] = ok
        out["oracle_detail"] = f"status={status}"
    elif otype == "multi_turn_faculty_count":
        exp = _fac_approved_count(oracle["faculty_name"])
        out["oracle_pass"] = status in {"ok", "partial_data"} and scalar == exp
        out["entity_resolution_ok"] = status in {"ok", "partial_data"}
        out["oracle_detail"] = f"exp={exp} got_scalar={scalar}"
    else:
        out["oracle_pass"] = None
        out["oracle_detail"] = f"manual_review ({otype})"

    return out
