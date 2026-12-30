"""Deterministic, bounded, secure runtime executor for compiled QA-2 QueryPlans (QA-3).

Executes all 19 QA-2 operations in topological order:
  scan, resolve_entity, search, filter, traverse, join, project, distinct, group,
  set_operation, aggregate, having, rank, compare, compute, sort, limit,
  get_details, explain_result.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import time
from typing import Any

from django.db import DatabaseError
from django.db.models import Avg, Count, Max, Min, Q, Sum

from departments.models import Department
from faculty.models import FacultyProfile
from publications.embedding_client import EmbeddingClientError
from publications.models import ApprovalStatus, Publication, PublicationAuthor
from publications.retrieval import get_active_public_faculty_queryset
from publications.services import get_public_publications_queryset

from assistant.expressions import RelativeDateUnit, RelativeDateWindow
from assistant.ir import OPERATION_SPECS, QueryNode, QueryPlan
from assistant.registries import get_entity, get_field, get_relationship
from assistant.types import (
    AssociationScope,
    CountUnit,
    DomainState,
    MatchQuality,
    MetricSpec,
    MetricUnit,
    ObservationStatus,
    OperationType,
    ProvenanceEnvelope,
    ResolutionOutcome,
    ResultType,
    SearchMode,
    TopicMatchBasis,
    TypedSourceIds,
)

from .db_safety import elapsed_ms, read_only_timeout_block
from .entity_resolver import resolve_entity
from .predicates_exec import (
    build_filter_q,
    eval_predicate_in_memory,
    eval_relative_date_in_memory,
    matches_json_keyword_token,
    resolve_registered_field,
)
from .date_eval import resolve_relative_date_range
from .relationships_exec import (
    _external_partner_key,
    execute_traverse_relationship,
    is_publicly_approved_author_link,
)
from publications.author_matching import author_names_match_for_slot, normalize_person_name
from .retrieval_adapter import (
    search_faculty_topic_lexical,
    search_faculty_vector_qa3,
    search_publications_hybrid_qa3,
    search_publications_vector_qa3,
)
from .runtime_types import (
    ExecutionContext,
    ExecutionError,
    ExecutionObservation,
    QueryTimeoutError,
    RuntimeContractError,
    RuntimeResult,
    TrustedResolutionBinding,
)


def _base_public_queryset(entity_name: str):
    if entity_name == "Department":
        return Department.objects.filter(is_active=True).order_by("code", "id")
    if entity_name == "FacultyProfile":
        return get_active_public_faculty_queryset().order_by("full_name", "id")
    if entity_name == "Publication":
        return get_public_publications_queryset().order_by("-publication_year", "title", "id")
    if entity_name == "PublicationAuthor":
        pub_ids = get_public_publications_queryset().values("id")
        return PublicationAuthor.objects.select_related("publication").filter(publication_id__in=pub_ids).order_by("publication_id", "author_position", "id")
    raise RuntimeContractError(f"Access to unregistered or denied entity '{entity_name}' is forbidden.")


def _active_public_faculty_ids() -> set[str]:
    return set(str(x) for x in get_active_public_faculty_queryset().values_list("id", flat=True))


def _serialize_model_row(
    entity_name: str,
    obj: Any,
    *,
    active_faculty_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Serialize strictly allowlisted public fields from FIELD_REGISTRY (never emails/internal)."""
    if entity_name == "Department":
        return {
            "id": str(obj.id),
            "Department.id": str(obj.id),
            "Department.code": obj.code,
            "Department.name": obj.name,
            "Department.is_active": obj.is_active,
        }
    if entity_name == "FacultyProfile":
        return {
            "id": str(obj.id),
            "FacultyProfile.id": str(obj.id),
            "FacultyProfile.department_id": str(obj.department_id),
            "FacultyProfile.full_name": obj.full_name,
            "FacultyProfile.designation": obj.designation,
            "FacultyProfile.qualifications": obj.qualifications,
            "FacultyProfile.research_interests": obj.research_interests,
            "FacultyProfile.official_profile_url": obj.official_profile_url,
            "FacultyProfile.scholar_profile_url": obj.scholar_profile_url,
            "FacultyProfile.scholar_id": obj.scholar_id,
            "FacultyProfile.orcid": obj.orcid,
            "FacultyProfile.openalex_id": obj.openalex_id,
            "FacultyProfile.is_active": obj.is_active,
        }
    if entity_name == "Publication":
        return {
            "id": str(obj.id),
            "Publication.id": str(obj.id),
            "Publication.title": obj.title,
            "Publication.doi": obj.doi,
            "Publication.abstract": obj.abstract,
            "Publication.publication_year": obj.publication_year,
            "Publication.publication_date": obj.publication_date.isoformat() if obj.publication_date else None,
            "Publication.venue_name": obj.venue_name,
            "Publication.venue_type": obj.venue_type,
            "Publication.publisher": obj.publisher,
            "Publication.keywords": list(obj.keywords) if isinstance(obj.keywords, list) else [],
            "Publication.paper_url": obj.paper_url,
            "Publication.source_url": obj.source_url,
            "Publication.metadata_source": obj.metadata_source,
        }
    if entity_name == "PublicationAuthor":
        if active_faculty_ids is None:
            active_faculty_ids = _active_public_faculty_ids()
        approved = is_publicly_approved_author_link(obj, active_faculty_ids)
        out: dict[str, Any] = {
            "id": str(obj.id),
            "PublicationAuthor.id": str(obj.id),
            "PublicationAuthor.publication_id": str(obj.publication_id),
            "PublicationAuthor.faculty_id": str(obj.faculty_id) if approved else None,
            "PublicationAuthor.author_name": obj.author_name,
            "PublicationAuthor.author_position": obj.author_position,
        }
        if approved:
            out["author_type"] = "DDU_FACULTY"
        return out
    raise RuntimeContractError(f"Cannot serialize unregistered entity '{entity_name}'.")


def _typed_source_ids_from_rows(entity_names: tuple[str, ...], rows: list[dict[str, Any]]) -> TypedSourceIds:
    depts: set[str] = set()
    facs: set[str] = set()
    pubs: set[str] = set()
    auths: set[str] = set()
    primary = entity_names[0] if len(entity_names) == 1 else None
    for r in rows:
        if "Department.id" in r and r["Department.id"]:
            depts.add(str(r["Department.id"]))
        if "FacultyProfile.id" in r and r["FacultyProfile.id"]:
            facs.add(str(r["FacultyProfile.id"]))
        if "Publication.id" in r and r["Publication.id"]:
            pubs.add(str(r["Publication.id"]))
        if "PublicationAuthor.id" in r and r["PublicationAuthor.id"]:
            auths.add(str(r["PublicationAuthor.id"]))
        if primary == "Department" and r.get("id"):
            depts.add(str(r["id"]))
        elif primary == "FacultyProfile" and r.get("id"):
            facs.add(str(r["id"]))
        elif primary == "Publication" and r.get("id"):
            pubs.add(str(r["id"]))
        elif primary == "PublicationAuthor" and r.get("id"):
            auths.add(str(r["id"]))
    return TypedSourceIds(
        departments=tuple(sorted(depts)),
        faculty_profiles=tuple(sorted(facs)),
        publications=tuple(sorted(pubs)),
        publication_authors=tuple(sorted(auths)),
    )


def _merge_source_ids(*items: TypedSourceIds) -> TypedSourceIds:
    return TypedSourceIds(
        departments=tuple(sorted({x for i in items for x in i.departments})),
        faculty_profiles=tuple(sorted({x for i in items for x in i.faculty_profiles})),
        publications=tuple(sorted({x for i in items for x in i.publications})),
        publication_authors=tuple(sorted({x for i in items for x in i.publication_authors})),
    )


def _lookup_row_value(row: dict[str, Any], field_ref: str, entity_names: tuple[str, ...]) -> Any:
    """Lookup field value supporting qualified/unqualified names and metric aliases consistently."""
    if field_ref in row:
        return row[field_ref]
    if "." in field_ref:
        _, bare = field_ref.split(".", 1)
        if bare in row:
            return row[bare]
    else:
        for ent in entity_names:
            qkey = f"{ent}.{field_ref}"
            if qkey in row:
                return row[qkey]
    return None


def _normalize_group_key(field_ref: str, entity_names: tuple[str, ...]) -> str:
    spec = resolve_registered_field(field_ref, entity_names)
    return f"{spec.entity}.{spec.logical_name}"


def _extract_value_for_compute(res: RuntimeResult, ref: str) -> Any:
    if "." in ref:
        _, alias = ref.split(".", 1)
    else:
        alias = "value"
    if res.result_type == ResultType.AGGREGATE_RESULT:
        if alias in {"value", res.scalar_alias, "count", "sum", "average", "minimum", "maximum", "count_distinct"}:
            return res.scalar_value
    if res.result_type == ResultType.SCALAR_RESULT:
        return res.scalar_value
    if res.result_type == ResultType.GROUPED_RESULT and res.rows:
        if alias in res.rows[0]:
            return res.rows[0][alias]
        return res.rows[0].get("count")
    return res.scalar_value


def _output_limit_for_entity(entity_name: str | None, ctx: ExecutionContext) -> int:
    if entity_name == "Publication":
        return ctx.max_output_publications
    if entity_name == "FacultyProfile":
        return ctx.max_output_faculty
    return ctx.max_output_table_rows


def _apply_final_output_cap(result: RuntimeResult, ctx: ExecutionContext) -> RuntimeResult:
    """Enforce final hydrated output limits (NOT intermediate joins/set ops/aggregates)."""
    if result.result_type in {ResultType.SCALAR_RESULT, ResultType.AGGREGATE_RESULT, ResultType.COMPARISON_RESULT, ResultType.RESOLUTION_RESULT}:
        return result
    if result.result_type == ResultType.SUGGESTION_SET:
        cap = _output_limit_for_entity(result.entity_name, ctx)
        if len(result.suggestions) > cap:
            result.suggestions = result.suggestions[:cap]
            p = result.provenance
            result.provenance = ProvenanceEnvelope(
                operation_id=p.operation_id,
                operation_type=p.operation_type,
                result_type=p.result_type,
                status=p.status,
                caller_scope=p.caller_scope,
                source_ids=p.source_ids,
                applied_filters=p.applied_filters,
                count_unit=p.count_unit,
                metric_unit=p.metric_unit,
                association_scope=p.association_scope,
                metrics=p.metrics,
                match_quality=p.match_quality,
                data_completeness=p.data_completeness,
                requested_count=p.requested_count or cap,
                actual_count=len(result.suggestions),
                truncated=True,
                excluded_unknown_year_count=p.excluded_unknown_year_count,
                duration_ms=p.duration_ms,
                notes=p.notes + (f"output_capped_at={cap}",),
            )
        return result

    cap = _output_limit_for_entity(result.entity_name, ctx)
    if len(result.rows) > cap:
        result.rows = result.rows[:cap]
        p = result.provenance
        result.provenance = ProvenanceEnvelope(
            operation_id=p.operation_id,
            operation_type=p.operation_type,
            result_type=p.result_type,
            status=p.status,
            caller_scope=p.caller_scope,
            source_ids=p.source_ids,
            applied_filters=p.applied_filters,
            count_unit=p.count_unit,
            metric_unit=p.metric_unit,
            association_scope=p.association_scope,
            metrics=p.metrics,
            match_quality=p.match_quality,
            data_completeness=p.data_completeness,
            requested_count=p.requested_count or cap,
            actual_count=len(result.rows),
            truncated=True,
            excluded_unknown_year_count=p.excluded_unknown_year_count,
            duration_ms=p.duration_ms,
            notes=p.notes + (f"output_capped_at={cap}",),
        )
    return result


_ALLOWED_COUNT_UNIT_ENTITIES: dict[str, frozenset[str]] = {
    CountUnit.UNIQUE_PUBLICATIONS.value: frozenset({"Publication"}),
    CountUnit.FACULTY_MEMBERS.value: frozenset({"FacultyProfile"}),
    CountUnit.LISTED_AUTHOR_SLOTS.value: frozenset({"Publication", "PublicationAuthor"}),
    CountUnit.EXTERNAL_AUTHORS.value: frozenset({"Publication", "PublicationAuthor"}),
    CountUnit.DISTINCT_AUTHORS.value: frozenset({"Publication", "PublicationAuthor"}),
    CountUnit.FACULTY_ASSOCIATIONS.value: frozenset({"Publication", "FacultyProfile", "PublicationAuthor"}),
}


_AUTHOR_BASED_COUNT_UNITS: frozenset[str] = frozenset({
    CountUnit.LISTED_AUTHOR_SLOTS.value,
    CountUnit.EXTERNAL_AUTHORS.value,
    CountUnit.DISTINCT_AUTHORS.value,
    CountUnit.FACULTY_ASSOCIATIONS.value,
})


_ENTITY_COUNT_ALLOWED_FIELDS: dict[str, frozenset[str]] = {
    CountUnit.UNIQUE_PUBLICATIONS.value: frozenset({"id", "Publication.id"}),
    CountUnit.FACULTY_MEMBERS.value: frozenset({"id", "FacultyProfile.id"}),
}


def _validate_count_unit_contract(
    entity_name: str | None,
    count_unit: str | None,
    assoc_scope: str | None,
    field_ref: str | None = None,
) -> None:
    """Shared contract validator for both non-grouped and grouped count_unit execution."""
    if count_unit is None:
        return
    allowed_ents = _ALLOWED_COUNT_UNIT_ENTITIES.get(count_unit)
    if allowed_ents is None or entity_name not in allowed_ents:
        raise RuntimeContractError(
            f"Incompatible count_unit '{count_unit}' for entity '{entity_name}' (fail-closed).",
            code="incompatible_count_unit",
        )
    allowed_fields = _ENTITY_COUNT_ALLOWED_FIELDS.get(count_unit)
    if allowed_fields is not None and field_ref is not None and field_ref not in allowed_fields:
        raise RuntimeContractError(
            f"Incompatible field '{field_ref}' for entity count_unit '{count_unit}'; "
            f"only omitted field or {sorted(allowed_fields)} is permitted (fail-closed).",
            code="incompatible_count_unit_field",
        )
    if count_unit == CountUnit.FACULTY_ASSOCIATIONS.value and assoc_scope is not None:
        if assoc_scope != AssociationScope.APPROVED_FACULTY.value:
            raise RuntimeContractError(
                f"association_scope '{assoc_scope}' is disallowed for FACULTY_ASSOCIATIONS under PUBLIC scope; "
                "only APPROVED_FACULTY (or omitted) is permitted.",
                code="incompatible_association_scope",
            )


def _count_queryset_exact(
    qs,
    entity_name: str,
    count_unit: str | None,
    field_ref: str | None,
    assoc_scope: str | None,
) -> int:
    """Compute exact SQL totals over the full filtered queryset with strict contract checks."""
    _validate_count_unit_contract(entity_name, count_unit, assoc_scope, field_ref=field_ref)

    if count_unit == CountUnit.UNIQUE_PUBLICATIONS.value:
        return qs.distinct().count()

    if count_unit == CountUnit.FACULTY_MEMBERS.value:
        return qs.distinct().count()

    if count_unit == CountUnit.LISTED_AUTHOR_SLOTS.value:
        if entity_name == "Publication":
            return PublicationAuthor.objects.filter(publication_id__in=qs.values("id")).count()
        return qs.count()

    if count_unit == CountUnit.FACULTY_ASSOCIATIONS.value:
        # Defense-in-depth: explicitly restrict to public publications across ALL 3 entity paths.
        public_pub_ids = get_public_publications_queryset().values("id")
        base_pa = PublicationAuthor.objects.filter(
            publication_id__in=public_pub_ids,
            faculty__isnull=False,
            approval_status=ApprovalStatus.APPROVED,
            is_removed=False,
            faculty__is_active=True,
            faculty__user__is_active=True,
            faculty__department__is_active=True,
        )
        if entity_name == "Publication":
            base_pa = base_pa.filter(publication_id__in=qs.values("id"))
        elif entity_name == "FacultyProfile":
            base_pa = base_pa.filter(faculty_id__in=qs.values("id"))
        else:
            base_pa = base_pa.filter(id__in=qs.values("id"))
        return base_pa.count()

    if count_unit == CountUnit.EXTERNAL_AUTHORS.value:
        active_fac = list(get_active_public_faculty_queryset())
        active_fac_ids = {str(f.id) for f in active_fac}
        if entity_name == "Publication":
            authors = PublicationAuthor.objects.filter(publication_id__in=qs.values("id"))
        else:
            authors = qs
        ext_keys: set[str] = set()
        for a in authors.iterator(chunk_size=200):
            if is_publicly_approved_author_link(a, active_fac_ids):
                continue
            fac_matches = [f for f in active_fac if author_names_match_for_slot(a.author_name, f.full_name)]
            if len(fac_matches) == 1:
                continue
            if len(fac_matches) >= 2:
                # Ambiguous multi-token or initial match against active DDU faculty -> non-merging per-slot key!
                norm = normalize_person_name(a.author_name)
                ext_keys.add(f"ambig_fac:{a.publication_id}:{a.author_position}:{norm}")
                continue
            key, _ = _external_partner_key(a)
            ext_keys.add(key)
        return len(ext_keys)

    if count_unit == CountUnit.DISTINCT_AUTHORS.value:
        active_fac = list(get_active_public_faculty_queryset())
        active_fac_ids = {str(f.id) for f in active_fac}
        if entity_name == "Publication":
            authors = PublicationAuthor.objects.filter(publication_id__in=qs.values("id"))
        else:
            authors = qs
        keys: set[str] = set()
        for a in authors.iterator(chunk_size=200):
            if is_publicly_approved_author_link(a, active_fac_ids):
                keys.add(f"ddu:{a.faculty_id}")
                continue
            fac_matches = [f for f in active_fac if author_names_match_for_slot(a.author_name, f.full_name)]
            if len(fac_matches) == 1:
                keys.add(f"ddu:{fac_matches[0].id}")
            elif len(fac_matches) >= 2:
                norm = normalize_person_name(a.author_name)
                keys.add(f"ambig_fac:{a.publication_id}:{a.author_position}:{norm}")
            else:
                key, _ = _external_partner_key(a)
                keys.add(key)
        return len(keys)

    if field_ref:
        spec = resolve_registered_field(field_ref, (entity_name,))
        return qs.values(spec.model_field).distinct().count()
    return qs.distinct().count()


def _canonical_id_qs(qs, entity_name: str):
    """Strip multi-row JOINs (e.g. Publication->authors visibility filter) before SQL GROUP BY/SUM/AVG."""
    id_sub = qs.values("id")
    if entity_name == "Publication":
        return Publication.objects.filter(id__in=id_sub)
    if entity_name == "FacultyProfile":
        return FacultyProfile.objects.filter(id__in=id_sub)
    if entity_name == "Department":
        return Department.objects.filter(id__in=id_sub)
    if entity_name == "PublicationAuthor":
        return PublicationAuthor.objects.filter(id__in=id_sub)
    return qs


def _aggregate_qs_metric(qs, entity_name: str, agg_fn: str, field_ref: str) -> Any:
    spec = resolve_registered_field(field_ref, (entity_name,))
    mf = spec.model_field
    clean_qs = _canonical_id_qs(qs, entity_name)
    if agg_fn == "count":
        return clean_qs.count()
    if agg_fn == "count_distinct":
        return clean_qs.values(mf).distinct().count()
    if agg_fn == "sum":
        return clean_qs.aggregate(v=Sum(mf))["v"]
    if agg_fn == "average":
        v = clean_qs.aggregate(v=Avg(mf))["v"]
        return round(float(v), 4) if v is not None else None
    if agg_fn == "minimum":
        return clean_qs.aggregate(v=Min(mf))["v"]
    if agg_fn == "maximum":
        return clean_qs.aggregate(v=Max(mf))["v"]
    raise RuntimeContractError(f"Unsupported aggregate_fn '{agg_fn}'.")


def _aggregate_rows_metric(rows: list[dict[str, Any]], entity_names: tuple[str, ...], agg_fn: str, field_ref: str | None) -> Any:
    if agg_fn == "count":
        return len(rows)
    if not field_ref:
        return len(rows)
    vals = [_lookup_row_value(r, field_ref, entity_names) for r in rows]
    non_null = [v for v in vals if v is not None]
    if agg_fn == "count_distinct":
        return len({tuple(v) if isinstance(v, list) else v for v in non_null})
    if not non_null:
        return None
    if agg_fn == "sum":
        return sum(non_null)
    if agg_fn == "average":
        return round(sum(non_null) / len(non_null), 4)
    if agg_fn == "minimum":
        return min(non_null)
    if agg_fn == "maximum":
        return max(non_null)
    raise RuntimeContractError(f"Unsupported aggregate_fn '{agg_fn}'.")


def _sort_key_for_value(val: Any):
    """Total-order sort key placing None consistently at the end."""
    if val is None:
        return (1, "")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return (0, float(val))
    return (0, str(val).lower())


def _execute_node(
    node: QueryNode,
    results: dict[str, RuntimeResult],
    ctx: ExecutionContext,
    bindings: Mapping[str, TrustedResolutionBinding],
    all_provenance: dict[str, ProvenanceEnvelope],
) -> RuntimeResult:
    started = time.monotonic()
    op = node.op_type
    args = dict(node.args)
    inputs = [results[dep] for dep in node.inputs]
    spec = OPERATION_SPECS[op]

    # Validate runtime input types strictly against compiled contract
    for idx, inp in enumerate(inputs):
        if inp.result_type not in spec.accepted_inputs:
            raise RuntimeContractError(
                f"Node '{node.node_id}' ({op.value}) received incompatible input type "
                f"'{inp.result_type.value}' at index {idx}."
            )

    scope = ctx.caller_scope
    warnings: list[str] = []

    # ------------------------------------------------------------------
    # 1. SCAN
    # ------------------------------------------------------------------
    if op == OperationType.SCAN:
        ent = args["entity"]
        with read_only_timeout_block(ctx.db_statement_timeout_ms):
            qs = _base_public_queryset(ent)
            total = qs.count()
            objs = list(qs[: ctx.max_intermediate_records])
            afids = _active_public_faculty_ids() if ent == "PublicationAuthor" else None
            rows = [_serialize_model_row(ent, o, active_faculty_ids=afids) for o in objs]
        truncated = total > len(rows)
        status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.ENTITY_SET,
            status=status,
            caller_scope=scope,
            source_ids=_typed_source_ids_from_rows((ent,), rows),
            actual_count=total,
            truncated=truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.ENTITY_SET,
            status=status,
            provenance=prov,
            entity_name=ent,
            entity_names=(ent,),
            source_queryset=qs,
            rows=rows,
            total_count=total,
        )

    # ------------------------------------------------------------------
    # 2. RESOLVE_ENTITY
    # ------------------------------------------------------------------
    if op == OperationType.RESOLVE_ENTITY:
        ent = args["entity"]
        query = args.get("query") or ""
        with read_only_timeout_block(ctx.db_statement_timeout_ms):
            res_data = resolve_entity(ent, query, caller_scope=scope)
        budget_truncated = any(
            "budget" in m.lower() and "exceeded" in m.lower() for m in res_data.match_evidence
        )
        if budget_truncated:
            status = ObservationStatus.PARTIAL_DATA
        elif res_data.outcome == ResolutionOutcome.AMBIGUOUS:
            status = ObservationStatus.AMBIGUOUS
        elif res_data.outcome in {ResolutionOutcome.NOT_FOUND, ResolutionOutcome.SUGGESTED}:
            status = ObservationStatus.EMPTY
        else:
            status = ObservationStatus.OK
        src = TypedSourceIds()
        if res_data.resolved_id:
            if ent == "Department":
                src = TypedSourceIds(departments=(res_data.resolved_id,))
            elif ent == "FacultyProfile":
                src = TypedSourceIds(faculty_profiles=(res_data.resolved_id,))
            elif ent == "Publication":
                src = TypedSourceIds(publications=(res_data.resolved_id,))
            elif ent == "PublicationAuthor":
                src = TypedSourceIds(publication_authors=(res_data.resolved_id,))
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RESOLUTION_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=src,
            actual_count=len(res_data.candidates),
            truncated=budget_truncated,
            duration_ms=elapsed_ms(started),
            notes=(f"resolution_outcome={res_data.outcome.value}",) + res_data.match_evidence,
        )
        return RuntimeResult(
            result_type=ResultType.RESOLUTION_RESULT,
            status=status,
            provenance=prov,
            entity_name=ent,
            entity_names=(ent,),
            resolution=res_data,
            total_count=len(res_data.candidates),
        )

    # ------------------------------------------------------------------
    # 3. SEARCH
    # ------------------------------------------------------------------
    if op == OperationType.SEARCH:
        ent = args.get("entity") or (inputs[0].entity_name if inputs else None)
        query = args.get("query")
        mode_raw = args.get("search_mode") or (
            SearchMode.SEMANTIC_SUGGESTION.value
            if node.output_type == ResultType.SUGGESTION_SET
            else SearchMode.FACTUAL.value
        )
        mode = SearchMode(mode_raw)
        basis_raw = args.get("topic_match_basis")
        basis = TopicMatchBasis(basis_raw) if basis_raw else TopicMatchBasis.BOTH_EXPLICIT

        # Pre-filter strictly inside upstream ID set when SEARCH has 1 upstream input
        base_qs = None
        if inputs and ent:
            inp = inputs[0]
            if inp.source_queryset is not None:
                base_qs = inp.source_queryset
            elif inp.rows:
                ids = [r["id"] for r in inp.rows if r.get("id")]
                base_qs = _base_public_queryset(ent).filter(id__in=ids)
            else:
                base_qs = _base_public_queryset(ent).none()

        # Blank/None query with valid entity -> filtered scan
        if (query is None or not str(query).strip()) and ent and mode == SearchMode.FACTUAL:
            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                qs = base_qs if base_qs is not None else _base_public_queryset(ent)
                total = qs.count()
                afids = _active_public_faculty_ids() if ent == "PublicationAuthor" else None
                rows = [_serialize_model_row(ent, o, active_faculty_ids=afids) for o in qs[: ctx.max_intermediate_records]]
            status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.ENTITY_SET,
                status=status,
                caller_scope=scope,
                source_ids=_typed_source_ids_from_rows((ent,), rows),
                actual_count=total,
                truncated=total > len(rows),
                duration_ms=elapsed_ms(started),
                notes=("filtered_scan_no_query",),
            )
            return RuntimeResult(
                result_type=ResultType.ENTITY_SET,
                status=status,
                provenance=prov,
                entity_name=ent,
                entity_names=(ent,),
                source_queryset=qs,
                rows=rows,
                total_count=total,
            )

        q_str = str(query or "").strip()
        if mode == SearchMode.SEMANTIC_SUGGESTION:
            # Hybrid / vector suggestion path (NEVER enters factual ops)
            target_ent = ent or "Publication"
            try:
                if target_ent == "FacultyProfile":
                    resp = search_faculty_vector_qa3(
                        q_str,
                        context=ctx,
                        base_qs=base_qs,
                        limit=_output_limit_for_entity("FacultyProfile", ctx),
                    )
                    suggestions = [
                        {**_serialize_model_row("FacultyProfile", it["faculty"]), "similarity": it["similarity"], "distance": it["distance"], "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value}
                        for it in resp.items
                    ]
                else:
                    resp = search_publications_vector_qa3(
                        q_str,
                        context=ctx,
                        base_qs=base_qs,
                        limit=_output_limit_for_entity("Publication", ctx),
                    )
                    suggestions = [
                        {**_serialize_model_row("Publication", it["publication"]), "similarity": it["similarity"], "distance": it["distance"], "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value}
                        for it in resp.items
                    ]
                s_status = resp.status
                s_trunc = resp.truncated
                s_notes = resp.notes + resp.warnings
                s_total = resp.total_count
                s_comp = resp.completeness
            except EmbeddingClientError as exc:
                suggestions = []
                s_status = ObservationStatus.PARTIAL_DATA
                s_trunc = False
                s_notes = (f"Embedding service unavailable ({exc.code}); semantic suggestions unavailable.",)
                s_total = 0
                s_comp = {}
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.SUGGESTION_SET,
                status=s_status,
                caller_scope=scope,
                source_ids=_typed_source_ids_from_rows((target_ent,), suggestions),
                match_quality=MatchQuality.SEMANTIC_SUGGESTION,
                actual_count=len(suggestions),
                truncated=s_trunc,
                duration_ms=elapsed_ms(started),
                notes=s_notes,
            )
            return RuntimeResult(
                result_type=ResultType.SUGGESTION_SET,
                status=s_status,
                provenance=prov,
                entity_name=target_ent,
                entity_names=(target_ent,),
                suggestions=suggestions,
                total_count=s_total,
                completeness=s_comp,
            )

        # FACTUAL lexical/hybrid search
        pub_suggestions: list[dict[str, Any]] = []
        if ent == "FacultyProfile":
            resp = search_faculty_topic_lexical(
                q_str,
                basis=basis,
                base_qs=base_qs,
                limit=ctx.max_intermediate_records,
                timeout_ms=ctx.db_statement_timeout_ms,
            )
            rows = [
                {**_serialize_model_row("FacultyProfile", it["faculty"]), "score": it["score"], "matched_basis": it.get("matched_basis", []), "match_quality": it.get("match_quality")}
                for it in resp.items
            ]
            matched_qs = _base_public_queryset("FacultyProfile").filter(id__in=[r["id"] for r in rows])
        elif ent == "Publication":
            resp = search_publications_hybrid_qa3(
                q_str,
                context=ctx,
                base_qs=base_qs,
                limit=ctx.max_intermediate_records,
            )
            rows = [
                {
                    **_serialize_model_row("Publication", it["publication"]),
                    "score": it.get("fts_score") if "fts_score" in it else it.get("score"),
                    "rrf_score": it.get("rrf_score"),
                    "vector_similarity": it.get("vector_similarity"),
                    "sources": it.get("sources"),
                    "author_match": it.get("author_match", False),
                    "match_quality": it.get("match_quality"),
                }
                for it in resp.items
            ]
            # Strictly keep vector-only hits separate in `suggestions` (never in `rows` or `matched_qs`).
            pub_cap = _output_limit_for_entity("Publication", ctx)
            pub_suggestions = [
                {
                    **_serialize_model_row("Publication", it["publication"]),
                    "similarity": it.get("similarity") if it.get("similarity") is not None else it.get("vector_similarity"),
                    "distance": it.get("distance") if it.get("distance") is not None else it.get("vector_distance"),
                    "sources": it.get("sources") or ["vector"],
                    "match_quality": MatchQuality.SEMANTIC_SUGGESTION.value,
                }
                for it in (resp.suggestions or [])[:pub_cap]
                if it.get("publication") is not None
            ]
            matched_qs = _base_public_queryset("Publication").filter(id__in=[r["id"] for r in rows])
        elif ent == "Department":
            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                qs = (base_qs if base_qs is not None else _base_public_queryset("Department")).filter(
                    Q(name__icontains=q_str) | Q(code__icontains=q_str)
                )
                total = qs.count()
                rows = [_serialize_model_row("Department", o) for o in qs[: ctx.max_intermediate_records]]
            resp = None
            matched_qs = qs
        elif ent == "PublicationAuthor":
            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                qs = (base_qs if base_qs is not None else _base_public_queryset("PublicationAuthor")).filter(
                    author_name__icontains=q_str
                )
                total = qs.count()
                afids = _active_public_faculty_ids()
                rows = [_serialize_model_row("PublicationAuthor", o, active_faculty_ids=afids) for o in qs[: ctx.max_intermediate_records]]
            resp = None
            matched_qs = qs
        else:
            raise RuntimeContractError(f"Unsupported factual search entity '{ent}'.")

        if resp is not None:
            status = resp.status
            mq = resp.match_quality
            total = resp.total_count
            trunc = resp.truncated
            notes = resp.notes + resp.warnings
            completeness = resp.completeness
            comp_str = (
                f"missing_research_interests={completeness['missing_research_interests']}/{completeness['total_faculty']}"
                if "missing_research_interests" in completeness
                else None
            )
        else:
            status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
            mq = MatchQuality.STRONG_LEXICAL if total > 0 else None
            trunc = total > len(rows)
            notes = ()
            completeness = {}
            comp_str = None

        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.ENTITY_SET,
            status=status,
            caller_scope=scope,
            source_ids=_typed_source_ids_from_rows((ent,), rows),
            applied_filters=(f"query={q_str!r}",) + ((f"topic_match_basis={basis.value}",) if ent == "FacultyProfile" else ()),
            match_quality=mq,
            data_completeness=comp_str,
            actual_count=total,
            truncated=trunc,
            duration_ms=elapsed_ms(started),
            notes=notes,
        )
        return RuntimeResult(
            result_type=ResultType.ENTITY_SET,
            status=status,
            provenance=prov,
            entity_name=ent,
            entity_names=(ent,),
            source_queryset=matched_qs,
            rows=rows,
            suggestions=pub_suggestions,
            total_count=total,
            completeness=completeness,
        )

    # ------------------------------------------------------------------
    # 4. FILTER
    # ------------------------------------------------------------------
    if op == OperationType.FILTER:
        inp = inputs[0]
        field_ref = args["field"]
        pred_op = args["predicate_op"]
        val = args.get("value")
        fspec = resolve_registered_field(field_ref, inp.entity_names)

        rel_window: RelativeDateWindow | None = None
        if args.get("relative_amount") is not None:
            rel_window = RelativeDateWindow(
                amount=args["relative_amount"],
                unit=RelativeDateUnit(args["relative_unit"]),
                direction=args["relative_direction"],
            )

        # Single-entity ORM path
        if inp.source_queryset is not None and len(inp.entity_names) == 1 and fspec.entity == inp.entity_names[0]:
            completeness = dict(inp.completeness)
            notes: list[str] = []
            status_override: ObservationStatus | None = None
            comp_str: str | None = None

            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                pre_qs = inp.source_queryset
                # Nullable publication_date completeness evaluated BEFORE applying date predicate!
                if fspec.entity == "Publication" and fspec.logical_name == "publication_date":
                    total_before = pre_qs.count()
                    available_before = pre_qs.filter(publication_date__isnull=False).count()
                    completeness["publication_date"] = {
                        "available": available_before,
                        "total": total_before,
                        "missing": total_before - available_before,
                    }
                    comp_str = f"publication_date available {available_before}/{total_before}"
                    if available_before < total_before:
                        status_override = ObservationStatus.PARTIAL_DATA
                        notes.append(
                            f"Incomplete publication_date coverage ({available_before}/{total_before}); "
                            "missing dates are excluded rather than treated as zero."
                        )

                q_obj, _, desc = build_filter_q(
                    fspec,
                    pred_op,
                    val,
                    relative_window=rel_window,
                    today=ctx.local_today(),
                )
                filtered_qs = pre_qs.filter(q_obj)
                # H4: Refine JSON string-list `contains` with exact/word-boundary token check
                # so short queries like "ai" do not falsely match "training".
                if fspec.data_type.value == "string_list" and pred_op == "contains" and isinstance(val, str):
                    matched_ids = [
                        pk for pk, kw_list in filtered_qs.values_list("id", fspec.model_field)
                        if matches_json_keyword_token(kw_list, val)
                    ]
                    filtered_qs = pre_qs.filter(id__in=matched_ids)
                total = filtered_qs.count()
                afids = _active_public_faculty_ids() if inp.entity_names[0] == "PublicationAuthor" else None
                rows = [
                    _serialize_model_row(inp.entity_names[0], o, active_faculty_ids=afids)
                    for o in filtered_qs[: ctx.max_intermediate_records]
                ]

            trunc = total > len(rows)
            if status_override is not None:
                status = status_override
            else:
                status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.RECORD_SET,
                status=status,
                caller_scope=scope,
                source_ids=_typed_source_ids_from_rows(inp.entity_names, rows),
                applied_filters=inp.provenance.applied_filters + (desc,),
                data_completeness=comp_str or inp.provenance.data_completeness,
                actual_count=total,
                truncated=trunc,
                duration_ms=elapsed_ms(started),
                notes=tuple(notes),
            )
            return RuntimeResult(
                result_type=ResultType.RECORD_SET,
                status=status,
                provenance=prov,
                entity_name=inp.entity_name,
                entity_names=inp.entity_names,
                source_queryset=filtered_qs,
                rows=rows,
                projected_fields=inp.projected_fields,
                total_count=total,
                completeness=completeness,
            )

        # In-memory path (for composite JOIN rows or RelationshipSet rows)
        completeness = dict(inp.completeness)
        notes = []
        status_override = None
        comp_str = inp.provenance.data_completeness
        date_range = None
        filter_desc = f"{fspec.entity}.{fspec.logical_name} {pred_op} {val!r}"
        if rel_window is not None:
            date_range = resolve_relative_date_range(
                rel_window,
                field_type=fspec.data_type,
                today=ctx.local_today(),
                granularity=fspec.granularity,
            )
            filter_desc = f"{fspec.entity}.{fspec.logical_name} {pred_op} {date_range.description}"

        if fspec.entity == "Publication" and fspec.logical_name == "publication_date":
            if inp.rows and any(("Publication.publication_date" in r or "publication_date" in r) for r in inp.rows):
                total_before = len(inp.rows)
                avail_before = sum(
                    1 for r in inp.rows
                    if _lookup_row_value(r, f"{fspec.entity}.{fspec.logical_name}", inp.entity_names) is not None
                )
                completeness["publication_date"] = {
                    "available": avail_before,
                    "total": total_before,
                    "missing": total_before - avail_before,
                }
                comp_str = f"publication_date available {avail_before}/{total_before}"
                if avail_before < total_before:
                    status_override = ObservationStatus.PARTIAL_DATA
                    notes.append(
                        f"Incomplete publication_date coverage ({avail_before}/{total_before}) on composite/in-memory input."
                    )
            elif not inp.rows:
                completeness["publication_date"] = {"available": 0, "total": 0, "missing": 0}
            else:
                notes.append("Exact publication_date completeness unavailable on this in-memory result.")

        if date_range is not None:
            filtered_rows = [
                r for r in inp.rows
                if eval_relative_date_in_memory(
                    _lookup_row_value(r, f"{fspec.entity}.{fspec.logical_name}", inp.entity_names),
                    pred_op,
                    date_range,
                    field_type=fspec.data_type,
                )
            ]
        else:
            filtered_rows = [
                r for r in inp.rows
                if eval_predicate_in_memory(
                    _lookup_row_value(r, f"{fspec.entity}.{fspec.logical_name}", inp.entity_names),
                    pred_op,
                    val,
                )
            ]
        status = status_override if status_override is not None else (ObservationStatus.OK if filtered_rows else ObservationStatus.EMPTY)
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=_typed_source_ids_from_rows(inp.entity_names, filtered_rows),
            applied_filters=inp.provenance.applied_filters + (filter_desc,),
            data_completeness=comp_str,
            actual_count=len(filtered_rows),
            truncated=inp.provenance.truncated,
            duration_ms=elapsed_ms(started),
            notes=tuple(notes),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=filtered_rows,
            projected_fields=inp.projected_fields,
            total_count=len(filtered_rows),
            completeness=completeness,
        )

    # ------------------------------------------------------------------
    # 5. TRAVERSE
    # ------------------------------------------------------------------
    if op == OperationType.TRAVERSE:
        inp = inputs[0]
        rel = get_relationship(args["relationship"])
        if rel is None:
            raise RuntimeContractError(f"Unregistered relationship {args.get('relationship')!r}.")
        direction = args.get("direction") or rel.direction
        depth = args.get("depth") or 1
        author_role = args.get("author_role")
        min_count = args.get("min_count")
        max_count = args.get("max_count")

        expected_src = rel.target_entity if direction == "reverse" else rel.source_entity
        with read_only_timeout_block(ctx.db_statement_timeout_ms):
            if inp.source_queryset is not None:
                tout = execute_traverse_relationship(
                    rel,
                    source_queryset=inp.source_queryset,
                    direction=direction,
                    depth=depth,
                    author_role=author_role,
                    min_count=min_count,
                    max_count=max_count,
                    max_intermediate=ctx.max_intermediate_records,
                )
            else:
                # Resolve composite JOIN rows using qualified `<expected_src>.id` before falling back to `id`
                source_ids = []
                for r in inp.rows:
                    sid = r.get(f"{expected_src}.id") or r.get("id")
                    if sid:
                        source_ids.append(str(sid))
                tout = execute_traverse_relationship(
                    rel,
                    source_ids=source_ids,
                    direction=direction,
                    depth=depth,
                    author_role=author_role,
                    min_count=min_count,
                    max_count=max_count,
                    max_intermediate=ctx.max_intermediate_records,
                )

        if tout.scan_incomplete:
            status = ObservationStatus.PARTIAL_DATA
        else:
            status = ObservationStatus.OK if tout.total_count > 0 else ObservationStatus.EMPTY
        src = TypedSourceIds(
            departments=tout.dept_ids,
            faculty_profiles=tout.faculty_ids,
            publications=tout.pub_ids,
            publication_authors=tout.author_ids,
        )
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RELATIONSHIP_SET,
            status=status,
            caller_scope=scope,
            source_ids=src,
            association_scope=rel.association_scope,
            actual_count=tout.total_count,
            truncated=tout.truncated or tout.scan_incomplete,
            duration_ms=elapsed_ms(started),
            notes=tout.notes,
        )
        return RuntimeResult(
            result_type=ResultType.RELATIONSHIP_SET,
            status=status,
            provenance=prov,
            entity_name=tout.target_entity,
            entity_names=(tout.target_entity,),
            rows=tout.rows,
            total_count=tout.total_count,
            relationship_name=rel.name,
        )

    # ------------------------------------------------------------------
    # 6. JOIN
    # ------------------------------------------------------------------
    if op == OperationType.JOIN:
        left, right = inputs[0], inputs[1]
        rel = get_relationship(args["relationship"])
        if rel is None:
            raise RuntimeContractError(f"Unregistered relationship {args.get('relationship')!r}.")
        direction = args.get("direction") or rel.direction
        join_mode = args.get("join_mode") or "inner"

        left_by_id = {str(r["id"]): r for r in left.rows if r.get("id")}
        right_by_id = {str(r["id"]): r for r in right.rows if r.get("id")}
        left_ids = list(left_by_id.keys())
        right_id_set = set(right_by_id.keys())

        with read_only_timeout_block(ctx.db_statement_timeout_ms):
            left_total = left.total_count if left.total_count is not None else len(left_by_id)
            right_total = right.total_count if right.total_count is not None else len(right_by_id)
            tout = execute_traverse_relationship(
                rel,
                source_ids=left_ids,
                direction=direction,
                depth=1,
                max_intermediate=ctx.max_intermediate_records * 2,
            )

        upstream_truncated = (
            left.provenance.truncated
            or right.provenance.truncated
            or (left_total > len(left_by_id))
            or (right_total > len(right_by_id))
        )
        src_key_map = {
            "Publication": "source_publication_id",
            "FacultyProfile": "source_faculty_id",
            "PublicationAuthor": "source_author_id",
            "Department": "source_department_id",
        }
        src_ent = rel.target_entity if direction == "reverse" else rel.source_entity
        src_field = src_key_map.get(src_ent, f"source_{src_ent.lower()}_id")

        matches_by_left: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in tout.rows:
            lid = tr.get(src_field)
            rid = tr.get("id")
            if lid and rid in right_id_set:
                matches_by_left[lid].append(tr)

        joined_rows: list[dict[str, Any]] = []
        if join_mode == "semi":
            joined_rows = [left_by_id[lid] for lid in left_ids if lid in left_by_id and lid in matches_by_left]
        elif join_mode == "anti":
            joined_rows = [left_by_id[lid] for lid in left_ids if lid in left_by_id and lid not in matches_by_left]
        else:
            for lid in left_ids:
                lrow = left_by_id.get(lid)
                if lrow is None:
                    continue
                m_list = matches_by_left.get(lid, [])
                if not m_list:
                    if join_mode == "left":
                        joined_rows.append(dict(lrow))
                    continue
                for tr in m_list:
                    rid = tr["id"]
                    rrow = right_by_id.get(rid, tr)
                    # Preserve left entity `id` explicitly; both sides keep `<Entity>.id` keys.
                    merged = {**lrow, **rrow}
                    if "id" in lrow:
                        merged["id"] = lrow["id"]
                    joined_rows.append(merged)

        total = len(joined_rows)
        sliced = joined_rows[: ctx.max_intermediate_records]
        combined_entities = tuple(sorted(set(left.entity_names) | set(right.entity_names)))
        out_entity_name = left.entity_name if join_mode in {"semi", "anti"} else None
        out_entity_names = left.entity_names if join_mode in {"semi", "anti"} else combined_entities
        is_truncated = upstream_truncated or tout.truncated or tout.scan_incomplete or (total > len(sliced))
        join_notes = [f"join_mode={join_mode}", f"relationship={rel.name}"]
        if upstream_truncated or tout.truncated:
            join_notes.append("join_input_truncated")
        if tout.scan_incomplete:
            join_notes.append("scan_incomplete")
        status = (
            ObservationStatus.PARTIAL_DATA
            if tout.scan_incomplete
            else (ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY)
        )
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=_typed_source_ids_from_rows(out_entity_names, sliced),
            association_scope=rel.association_scope,
            actual_count=total,
            truncated=is_truncated,
            duration_ms=elapsed_ms(started),
            notes=tuple(join_notes),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=out_entity_name,
            entity_names=out_entity_names,
            rows=sliced,
            total_count=total,
        )

    # ------------------------------------------------------------------
    # 7. PROJECT
    # ------------------------------------------------------------------
    if op == OperationType.PROJECT:
        inp = inputs[0]
        flds = tuple(args["fields"])
        specs = [resolve_registered_field(f, inp.entity_names) for f in flds]
        projected_rows: list[dict[str, Any]] = []
        for r in inp.rows:
            out_r: dict[str, Any] = {}
            if "id" in r:
                out_r["id"] = r["id"]
            for req_f, sp in zip(flds, specs):
                val = _lookup_row_value(r, f"{sp.entity}.{sp.logical_name}", inp.entity_names)
                out_r[req_f] = val
            projected_rows.append(out_r)
        status = ObservationStatus.OK if projected_rows else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            actual_count=len(projected_rows),
            truncated=inp.provenance.truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=projected_rows,
            projected_fields=flds,
            total_count=inp.total_count,
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 8. DISTINCT
    # ------------------------------------------------------------------
    if op == OperationType.DISTINCT:
        inp = inputs[0]
        explicit_fields = tuple(args["fields"]) if args.get("fields") else None
        seen: set[tuple[Any, ...]] = set()
        out_rows = []
        for r in inp.rows:
            if explicit_fields:
                key_vals = [_lookup_row_value(r, f, inp.entity_names) for f in explicit_fields]
            else:
                key_vals = [r.get(k) for k in sorted(r.keys()) if k != "id"] or [r.get("id")]
            norm_key = tuple(tuple(v) if isinstance(v, list) else (str(v) if isinstance(v, dict) else v) for v in key_vals)
            if norm_key in seen:
                continue
            seen.add(norm_key)
            out_rows.append(r)
        status = ObservationStatus.OK if out_rows else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            actual_count=len(out_rows),
            truncated=inp.provenance.truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=out_rows,
            projected_fields=explicit_fields or inp.projected_fields,
            total_count=len(out_rows),
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 9. GROUP (exact SQL totals + implicit count + include_zero_entities)
    # ------------------------------------------------------------------
    if op == OperationType.GROUP:
        inp = inputs[0]
        group_by_raw = list(args["group_by"])
        include_zero = bool(args.get("include_zero_entities"))
        group_specs = [resolve_registered_field(f, inp.entity_names) for f in group_by_raw]
        norm_keys = tuple(f"{sp.entity}.{sp.logical_name}" for sp in group_specs)

        # Exact SQL path when backed by a single-entity queryset
        if inp.source_queryset is not None and len(inp.entity_names) == 1:
            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                mf_list = [sp.model_field for sp in group_specs]
                db_groups = list(
                    inp.source_queryset.values(*mf_list)
                    .annotate(_qa3_cnt=Count("id", distinct=True))
                    .order_by(*mf_list)
                )
                group_rows: list[dict[str, Any]] = []
                seen_keys: set[tuple[Any, ...]] = set()
                for g in db_groups:
                    key_tuple = tuple(g[sp.model_field] for sp in group_specs)
                    seen_keys.add(key_tuple)
                    row: dict[str, Any] = {"count": int(g["_qa3_cnt"])}
                    for raw_k, sp in zip(group_by_raw, group_specs):
                        val = g[sp.model_field]
                        row[raw_k] = val
                        row[f"{sp.entity}.{sp.logical_name}"] = val
                        row[sp.logical_name] = val
                    group_rows.append(row)

                # Zero-entity inclusion strictly scoped to upstream population (never re-introduces filtered-out members!)
                if include_zero and len(group_specs) == 1:
                    sp = group_specs[0]
                    if sp.entity == "FacultyProfile" and sp.logical_name == "department_id":
                        upstream_dept_ids = set(inp.source_queryset.values_list("department_id", flat=True).distinct())
                        for dept in Department.objects.filter(is_active=True, id__in=upstream_dept_ids).order_by("code"):
                            kt = (dept.id,)
                            if kt not in seen_keys:
                                group_rows.append({
                                    "count": 0,
                                    group_by_raw[0]: dept.id,
                                    norm_keys[0]: dept.id,
                                    sp.logical_name: dept.id,
                                    "Department.code": dept.code,
                                })
                    elif sp.entity == "FacultyProfile" and sp.logical_name == "id":
                        for prof in inp.source_queryset.order_by("full_name", "id"):
                            kt = (prof.id,)
                            if kt not in seen_keys:
                                group_rows.append({
                                    "count": 0,
                                    group_by_raw[0]: prof.id,
                                    norm_keys[0]: prof.id,
                                    sp.logical_name: prof.id,
                                    "FacultyProfile.full_name": prof.full_name,
                                })
                    elif sp.enum_values:
                        for ev in sorted(sp.enum_values):
                            kt = (ev,)
                            if kt not in seen_keys:
                                group_rows.append({
                                    "count": 0,
                                    group_by_raw[0]: ev,
                                    norm_keys[0]: ev,
                                    sp.logical_name: ev,
                                })

            # Convert UUID objects to strings for clean JSON serialization
            for r in group_rows:
                for k, v in list(r.items()):
                    if hasattr(v, "hex") and not isinstance(v, (str, bytes)):
                        r[k] = str(v)

            total = len(group_rows)
            sliced = group_rows[: ctx.max_intermediate_records]
            status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.GROUPED_RESULT,
                status=status,
                caller_scope=scope,
                source_ids=inp.provenance.source_ids,
                count_unit=inp.provenance.count_unit,
                association_scope=inp.provenance.association_scope,
                actual_count=total,
                truncated=total > len(sliced),
                duration_ms=elapsed_ms(started),
                notes=(f"include_zero_entities={include_zero}",),
            )
            return RuntimeResult(
                result_type=ResultType.GROUPED_RESULT,
                status=status,
                provenance=prov,
                entity_name=inp.entity_name,
                entity_names=inp.entity_names,
                source_queryset=inp.source_queryset,
                rows=sliced,
                group_by_fields=norm_keys,
                group_specs=tuple(group_specs),
                group_by_raw=tuple(group_by_raw),
                total_count=total,
                completeness=dict(inp.completeness),
            )

        # In-memory grouping (for RelationshipSet / JOIN outputs)
        buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for r in inp.rows:
            kt = tuple(_lookup_row_value(r, nk, inp.entity_names) for nk in norm_keys)
            buckets[kt].append(r)

        group_rows = []
        bucket_members: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for kt, members in sorted(buckets.items(), key=lambda kv: tuple(_sort_key_for_value(x) for x in kv[0])):
            row = {"count": len(members)}
            for raw_k, sp, val in zip(group_by_raw, group_specs, kt):
                row[raw_k] = val
                row[f"{sp.entity}.{sp.logical_name}"] = val
                row[sp.logical_name] = val
            group_rows.append(row)
            bucket_members[kt] = members

        total = len(group_rows)
        sliced = group_rows[: ctx.max_intermediate_records]
        status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.GROUPED_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            count_unit=inp.provenance.count_unit,
            association_scope=inp.provenance.association_scope,
            actual_count=total,
            truncated=inp.provenance.truncated or (total > len(sliced)),
            duration_ms=elapsed_ms(started),
            notes=(f"include_zero_entities={include_zero}",),
        )
        return RuntimeResult(
            result_type=ResultType.GROUPED_RESULT,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=sliced,
            group_by_fields=norm_keys,
            group_specs=tuple(group_specs),
            group_by_raw=tuple(group_by_raw),
            group_buckets=bucket_members,  # type: ignore[arg-type]
            total_count=total,
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 10. SET_OPERATION (fail closed on RelationshipSet)
    # ------------------------------------------------------------------
    if op == OperationType.SET_OPERATION:
        left, right = inputs[0], inputs[1]
        if left.result_type == ResultType.RELATIONSHIP_SET or right.result_type == ResultType.RELATIONSHIP_SET:
            raise RuntimeContractError(
                "set_operation on RelationshipSet is not supported under the current QA-2 contract (fail-closed).",
                code="unsupported_relationship_set_op",
            )
        set_op = args["set_op"]
        if left.entity_names != right.entity_names:
            raise RuntimeContractError(
                f"set_operation requires matching entity contexts, got {list(left.entity_names)} vs {list(right.entity_names)}."
            )

        merged_completeness = {**right.completeness, **left.completeness}

        # ORM fast path when both inputs carry unprojected single-entity source_querysets (no 500-cap loss!)
        if (
            left.source_queryset is not None
            and right.source_queryset is not None
            and len(left.entity_names) == 1
            and not left.projected_fields
            and not right.projected_fields
        ):
            ent = left.entity_names[0]
            base = _base_public_queryset(ent)
            with read_only_timeout_block(ctx.db_statement_timeout_ms):
                left_ids_qs = left.source_queryset.values("id")
                right_ids_qs = right.source_queryset.values("id")
                if set_op == "union":
                    out_qs = base.filter(Q(id__in=left_ids_qs) | Q(id__in=right_ids_qs))
                elif set_op == "intersection":
                    out_qs = base.filter(id__in=left_ids_qs).filter(id__in=right_ids_qs)
                elif set_op == "difference":
                    out_qs = base.filter(id__in=left_ids_qs).exclude(id__in=right_ids_qs)
                else:
                    raise RuntimeContractError(f"Unsupported set_op '{set_op}'.")
                total = out_qs.count()
                afids = _active_public_faculty_ids() if ent == "PublicationAuthor" else None
                sliced = [_serialize_model_row(ent, o, active_faculty_ids=afids) for o in out_qs[: ctx.max_intermediate_records]]
            status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.RECORD_SET,
                status=status,
                caller_scope=scope,
                source_ids=_merge_source_ids(left.provenance.source_ids, right.provenance.source_ids),
                actual_count=total,
                truncated=total > len(sliced),
                duration_ms=elapsed_ms(started),
                notes=(f"set_op={set_op}", "orm_set_operation"),
            )
            return RuntimeResult(
                result_type=ResultType.RECORD_SET,
                status=status,
                provenance=prov,
                entity_name=left.entity_name,
                entity_names=left.entity_names,
                source_queryset=out_qs,
                rows=sliced,
                total_count=total,
                completeness=merged_completeness,
            )

        def _row_key(r: dict[str, Any]) -> tuple[Any, ...]:
            if left.projected_fields:
                return tuple(
                    tuple(r.get(f)) if isinstance(r.get(f), list) else r.get(f)
                    for f in left.projected_fields
                )
            return (str(r.get("id")),)

        left_map = {_row_key(r): r for r in left.rows}
        right_map = {_row_key(r): r for r in right.rows}
        if set_op == "union":
            out_keys = list(left_map.keys()) + [k for k in right_map.keys() if k not in left_map]
            merged = {**right_map, **left_map}
            out_rows = [merged[k] for k in out_keys]
        elif set_op == "intersection":
            out_rows = [left_map[k] for k in left_map.keys() if k in right_map]
        elif set_op == "difference":
            out_rows = [left_map[k] for k in left_map.keys() if k not in right_map]
        else:
            raise RuntimeContractError(f"Unsupported set_op '{set_op}'.")

        total = len(out_rows)
        sliced = out_rows[: ctx.max_intermediate_records]
        upstream_trunc = left.provenance.truncated or right.provenance.truncated
        set_notes = [f"set_op={set_op}"]
        if upstream_trunc:
            set_notes.append("computed_on_bounded_materialized_inputs")
        status = ObservationStatus.OK if total > 0 else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=_merge_source_ids(left.provenance.source_ids, right.provenance.source_ids),
            actual_count=total,
            truncated=upstream_trunc or (total > len(sliced)),
            duration_ms=elapsed_ms(started),
            notes=tuple(set_notes),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=left.entity_name,
            entity_names=left.entity_names,
            rows=sliced,
            projected_fields=left.projected_fields,
            total_count=total,
            completeness=merged_completeness,
        )

    # ------------------------------------------------------------------
    # 11. AGGREGATE (exact SQL counts on full queryset; GROUP -> AGGREGATE per group)
    # ------------------------------------------------------------------
    if op == OperationType.AGGREGATE:
        inp = inputs[0]
        cu_raw = args.get("count_unit")
        mu_raw = args.get("metric_unit")
        afn = args.get("aggregate_fn")
        fref = args.get("field")
        asc_raw = args.get("association_scope")
        cu = CountUnit(cu_raw) if cu_raw else None
        mu = MetricUnit(mu_raw) if mu_raw else None
        asc = AssociationScope(asc_raw) if asc_raw else inp.provenance.association_scope

        # Fail closed on DURATION_YEARS without valid aggregate_fn and field
        if mu == MetricUnit.DURATION_YEARS and (not afn or not fref):
            raise RuntimeContractError(
                "aggregate with metric_unit='DURATION_YEARS' requires explicit valid 'aggregate_fn' and 'field' (fail-closed)."
            )

        # Case A: GroupedResult -> shared contract checks + exact SQL/bucket per-group aggregates
        if inp.result_type == ResultType.GROUPED_RESULT:
            if cu is not None:
                ent_for_check = inp.entity_name if len(inp.entity_names) == 1 else None
                _validate_count_unit_contract(ent_for_check, cu.value, asc_raw, field_ref=fref)
                if cu.value in _AUTHOR_BASED_COUNT_UNITS:
                    if afn == "count" and fref is not None:
                        raise RuntimeContractError(
                            f"Grouped count_unit '{cu.value}' cannot pair aggregate_fn='count' with field '{fref}'.",
                            code="incompatible_grouped_count_unit",
                        )
                    raise RuntimeContractError(
                        f"Grouped author-based count_unit '{cu.value}' is not supported without dedicated per-group author aggregation (fail-closed).",
                        code="unsupported_grouped_count_unit",
                    )
            alias = afn or ("count" if cu is not None else "value")
            out_rows = []
            if inp.source_queryset is not None and inp.group_specs and len(inp.entity_names) == 1:
                g_mfs = [sp.model_field for sp in inp.group_specs]
                agg_expr = None
                if afn and fref:
                    target_spec = resolve_registered_field(fref, inp.entity_names)
                    tmf = target_spec.model_field
                    if afn == "count":
                        agg_expr = Count(tmf)
                    elif afn == "count_distinct":
                        agg_expr = Count(tmf, distinct=True)
                    elif afn == "sum":
                        agg_expr = Sum(tmf)
                    elif afn == "average":
                        agg_expr = Avg(tmf)
                    elif afn == "minimum":
                        agg_expr = Min(tmf)
                    elif afn == "maximum":
                        agg_expr = Max(tmf)
                    else:
                        raise RuntimeContractError(f"Unsupported aggregate_fn '{afn}'.")
                else:
                    agg_expr = Count("id", distinct=True)

                with read_only_timeout_block(ctx.db_statement_timeout_ms):
                    clean_group_qs = _canonical_id_qs(inp.source_queryset, inp.entity_names[0])
                    db_aggs = list(clean_group_qs.values(*g_mfs).annotate(_qa3_agg=agg_expr))
                agg_map: dict[tuple[Any, ...], Any] = {}
                for row_a in db_aggs:
                    kt = tuple(str(row_a[mf]) if hasattr(row_a[mf], "hex") and not isinstance(row_a[mf], (str, bytes)) else row_a[mf] for mf in g_mfs)
                    val_a = row_a["_qa3_agg"]
                    if afn == "average" and val_a is not None:
                        val_a = round(float(val_a), 4)
                    agg_map[kt] = val_a

                for r in inp.rows:
                    nr = dict(r)
                    kt = tuple(str(nr.get(sp.logical_name)) if hasattr(nr.get(sp.logical_name), "hex") and not isinstance(nr.get(sp.logical_name), (str, bytes)) else nr.get(sp.logical_name) for sp in inp.group_specs)
                    if kt in agg_map:
                        gv = agg_map[kt]
                    elif afn in {None, "count", "count_distinct"}:
                        gv = 0
                    else:
                        gv = None
                    nr[alias] = gv
                    nr["value"] = gv
                    out_rows.append(nr)
            elif inp.group_buckets is not None and inp.group_specs:
                for r in inp.rows:
                    nr = dict(r)
                    kt = tuple(nr.get(sp.logical_name) for sp in inp.group_specs)
                    members = inp.group_buckets.get(kt, [])
                    if afn and fref:
                        gv = _aggregate_rows_metric(members, inp.entity_names, afn, fref)  # type: ignore[arg-type]
                    else:
                        gv = len(members)
                    if gv is None and afn in {None, "count", "count_distinct"}:
                        gv = 0
                    nr[alias] = gv
                    nr["value"] = gv
                    out_rows.append(nr)
            else:
                if afn and afn not in {"count", "count_distinct"}:
                    raise RuntimeContractError(
                        f"Cannot safely compute grouped '{afn}' without underlying group source queryset or buckets (fail-closed)."
                    )
                for r in inp.rows:
                    nr = dict(r)
                    gv = nr.get("count", 0)
                    nr[alias] = gv
                    nr["value"] = gv
                    out_rows.append(nr)

            status = ObservationStatus.OK if out_rows else ObservationStatus.EMPTY
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.AGGREGATE_RESULT,
                status=status,
                caller_scope=scope,
                source_ids=inp.provenance.source_ids,
                count_unit=cu,
                metric_unit=mu,
                association_scope=asc,
                actual_count=len(out_rows),
                truncated=inp.provenance.truncated,
                duration_ms=elapsed_ms(started),
                notes=("grouped_aggregate",),
            )
            return RuntimeResult(
                result_type=ResultType.AGGREGATE_RESULT,
                status=status,
                provenance=prov,
                entity_name=inp.entity_name,
                entity_names=inp.entity_names,
                rows=out_rows,
                scalar_value=out_rows[0].get(alias) if len(out_rows) == 1 else None,
                scalar_alias=alias,
                group_by_fields=inp.group_by_fields,
                total_count=len(out_rows),
                completeness=dict(inp.completeness),
            )

        # Case B: EntitySet / RecordSet / RelationshipSet -> single scalar summary via exact SQL
        with read_only_timeout_block(ctx.db_statement_timeout_ms):
            if inp.source_queryset is not None and len(inp.entity_names) == 1:
                if cu is not None:
                    val = _count_queryset_exact(inp.source_queryset, inp.entity_names[0], cu.value, fref, asc_raw)
                    alias = afn or "count"
                elif afn and fref:
                    val = _aggregate_qs_metric(inp.source_queryset, inp.entity_names[0], afn, fref)
                    alias = afn
                else:
                    val = inp.source_queryset.distinct().count()
                    alias = "value"
            else:
                if cu is not None:
                    ent_for_check = inp.entity_name if len(inp.entity_names) == 1 else None
                    _validate_count_unit_contract(ent_for_check, cu.value, asc_raw, field_ref=fref)
                if afn and fref:
                    val = _aggregate_rows_metric(inp.rows, inp.entity_names, afn, fref)
                    alias = afn
                else:
                    val = len(inp.rows)
                    alias = "count" if cu is not None else "value"

        status = ObservationStatus.OK if val is not None else ObservationStatus.EMPTY
        agg_truncated = False
        agg_notes: list[str] = []
        if inp.source_queryset is None or len(inp.entity_names) != 1:
            agg_truncated = bool(inp.provenance.truncated)
            for note in inp.provenance.notes:
                if note in {
                    "scan_incomplete",
                    "total_count_is_lower_bound",
                    "join_input_truncated",
                    "lexical_pool_capped_lower_bound",
                    "lexical_truncated",
                    "computed_on_bounded_materialized_inputs",
                } and note not in agg_notes:
                    agg_notes.append(note)
            if agg_truncated and "total_count_is_lower_bound" not in agg_notes:
                agg_notes.append("total_count_is_lower_bound")
            if inp.provenance.status == ObservationStatus.PARTIAL_DATA and status == ObservationStatus.OK:
                status = ObservationStatus.PARTIAL_DATA
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.AGGREGATE_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            count_unit=cu,
            metric_unit=mu,
            association_scope=asc,
            actual_count=1 if val is not None else 0,
            truncated=agg_truncated,
            duration_ms=elapsed_ms(started),
            notes=tuple(agg_notes),
        )
        return RuntimeResult(
            result_type=ResultType.AGGREGATE_RESULT,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=[{alias: val, "value": val}],
            scalar_value=val,
            scalar_alias=alias,
            total_count=1 if val is not None else 0,
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 12. HAVING
    # ------------------------------------------------------------------
    if op == OperationType.HAVING:
        inp = inputs[0]
        field_ref = args["field"]
        pred_op = args["predicate_op"]
        operand = args.get("value")
        kept = [
            r for r in inp.rows
            if eval_predicate_in_memory(_lookup_row_value(r, field_ref, inp.entity_names), pred_op, operand)
        ]
        cu = CountUnit(args["count_unit"]) if args.get("count_unit") else inp.provenance.count_unit
        mu = MetricUnit(args["metric_unit"]) if args.get("metric_unit") else inp.provenance.metric_unit
        asc = AssociationScope(args["association_scope"]) if args.get("association_scope") else inp.provenance.association_scope
        status = ObservationStatus.OK if kept else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.GROUPED_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            applied_filters=inp.provenance.applied_filters + (f"HAVING {field_ref} {pred_op} {operand!r}",),
            count_unit=cu,
            metric_unit=mu,
            association_scope=asc,
            actual_count=len(kept),
            truncated=inp.provenance.truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.GROUPED_RESULT,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            source_queryset=inp.source_queryset,
            rows=kept,
            group_by_fields=inp.group_by_fields,
            group_specs=inp.group_specs,
            group_by_raw=inp.group_by_raw,
            group_buckets=inp.group_buckets,
            total_count=len(kept),
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 13. RANK (standard competition ranking 1,1,3; ties preserved; secondary_sort display-only)
    # ------------------------------------------------------------------
    if op == OperationType.RANK:
        inp = inputs[0]
        basis = args["ranking_basis"]
        secondary = args.get("secondary_sort")
        descending = True if args.get("descending") is None else bool(args["descending"])
        include_ties = bool(args.get("include_ties"))
        requested_k = args.get("requested_k")

        def _basis_val(r: dict[str, Any]) -> Any:
            return _lookup_row_value(r, basis, inp.entity_names)

        # Sort by primary basis (splitting None strictly last even on descending strings!)
        non_null_rows = [r for r in inp.rows if _basis_val(r) is not None]
        null_rows = [r for r in inp.rows if _basis_val(r) is None]

        def _sec_id_key(r: dict[str, Any]):
            sec_key = _sort_key_for_value(_lookup_row_value(r, secondary, inp.entity_names)) if secondary else (0, "")
            return (sec_key, str(r.get("id") or ""))

        if all(isinstance(_basis_val(r), (int, float)) and not isinstance(_basis_val(r), bool) for r in non_null_rows):
            non_null_rows.sort(
                key=lambda r: (-float(_basis_val(r)) if descending else float(_basis_val(r)), _sec_id_key(r))
            )
        else:
            # First sort by secondary display tie-breaker ascending, then stable sort by primary basis.
            non_null_rows.sort(key=_sec_id_key)
            non_null_rows.sort(key=lambda r: str(_basis_val(r)).lower(), reverse=descending)

        null_rows.sort(key=_sec_id_key)
        sorted_rows = non_null_rows + null_rows

        ranked_rows: list[dict[str, Any]] = []
        prev_val: Any = object()
        current_rank = 0
        for idx, r in enumerate(sorted_rows, start=1):
            bv = _basis_val(r)
            if idx == 1 or bv != prev_val:
                current_rank = idx
                prev_val = bv
            nr = dict(r)
            nr["rank"] = current_rank
            nr["value"] = bv
            ranked_rows.append(nr)

        if requested_k is not None:
            if include_ties:
                ranked_rows = [r for r in ranked_rows if r["rank"] <= requested_k]
            else:
                ranked_rows = ranked_rows[:requested_k]

        cu = CountUnit(args["count_unit"]) if args.get("count_unit") else inp.provenance.count_unit
        mu = MetricUnit(args["metric_unit"]) if args.get("metric_unit") else inp.provenance.metric_unit
        asc = AssociationScope(args["association_scope"]) if args.get("association_scope") else inp.provenance.association_scope
        status = ObservationStatus.OK if ranked_rows else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RANKED_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            count_unit=cu,
            metric_unit=mu,
            association_scope=asc,
            requested_count=requested_k,
            actual_count=len(ranked_rows),
            truncated=inp.provenance.truncated or (requested_k is not None and len(sorted_rows) > len(ranked_rows)),
            duration_ms=elapsed_ms(started),
            notes=(f"descending={descending}", f"include_ties={include_ties}"),
        )
        return RuntimeResult(
            result_type=ResultType.RANKED_RESULT,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=ranked_rows,
            group_by_fields=inp.group_by_fields,
            total_count=len(ranked_rows),
        )

    # ------------------------------------------------------------------
    # 14. COMPARE
    # ------------------------------------------------------------------
    if op == OperationType.COMPARE:
        left, right = inputs[0], inputs[1]
        cmode = args["comparison_mode"]
        lv = _extract_value_for_compute(left, node.inputs[0])
        rv = _extract_value_for_compute(right, node.inputs[1])
        notes: list[str] = []
        status = ObservationStatus.OK

        comp_val: Any = None
        if cmode == "side_by_side":
            comp_val = {"left": lv, "right": rv}
        elif lv is None or rv is None:
            status = ObservationStatus.PARTIAL_DATA
            notes.append("One or both comparison operands are null/missing.")
        elif cmode == "difference":
            comp_val = lv - rv
        elif cmode == "ratio":
            if rv == 0:
                status = ObservationStatus.PARTIAL_DATA
                notes.append("Division by zero in comparison ratio; value set to None.")
            else:
                comp_val = round(lv / rv, 6)
        elif cmode == "percentage_change":
            if rv == 0:
                status = ObservationStatus.PARTIAL_DATA
                notes.append("Division by zero in percentage_change (baseline is 0); value set to None.")
            else:
                comp_val = round(((lv - rv) / rv) * 100.0, 4)

        payload = {
            "mode": cmode,
            "left": lv,
            "right": rv,
            "value": comp_val,
            "count_unit": left.provenance.count_unit.value if left.provenance.count_unit else None,
            "metric_unit": left.provenance.metric_unit.value if left.provenance.metric_unit else None,
            "association_scope": left.provenance.association_scope.value if left.provenance.association_scope else None,
        }
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.COMPARISON_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=_merge_source_ids(left.provenance.source_ids, right.provenance.source_ids),
            count_unit=left.provenance.count_unit,
            metric_unit=left.provenance.metric_unit,
            association_scope=left.provenance.association_scope,
            actual_count=1 if comp_val is not None else 0,
            duration_ms=elapsed_ms(started),
            notes=tuple(notes),
        )
        return RuntimeResult(
            result_type=ResultType.COMPARISON_RESULT,
            status=status,
            provenance=prov,
            comparison=payload,
            scalar_value=comp_val,
            formula=f"{cmode}({lv!r}, {rv!r})",
            operands=(lv, rv),
            total_count=1,
        )

    # ------------------------------------------------------------------
    # 15. COMPUTE (division by zero -> value=None, PARTIAL_DATA, explanation)
    # ------------------------------------------------------------------
    if op == OperationType.COMPUTE:
        dop = args["derived_op"]
        mu = MetricUnit(args["metric_unit"])
        left_ref = args["left_ref"]
        right_ref = args.get("right_ref")
        const_val = args.get("constant")

        l_id = left_ref.split(".", 1)[0]
        l_res = results[l_id]
        lv = _extract_value_for_compute(l_res, left_ref)
        if right_ref is not None:
            r_id = right_ref.split(".", 1)[0]
            r_res = results[r_id]
            rv = _extract_value_for_compute(r_res, right_ref)
            asc = l_res.provenance.association_scope or r_res.provenance.association_scope
            merged_src = _merge_source_ids(l_res.provenance.source_ids, r_res.provenance.source_ids)
        else:
            rv = const_val
            asc = l_res.provenance.association_scope
            merged_src = l_res.provenance.source_ids

        notes = []
        status = ObservationStatus.OK
        out_val: Any = None
        formula = f"{dop}({left_ref}, {right_ref if right_ref is not None else const_val})"

        if lv is None or rv is None:
            status = ObservationStatus.PARTIAL_DATA
            notes.append("Missing/null operand prevented computation; value set to None.")
        elif dop == "addition":
            out_val = lv + rv
        elif dop == "subtraction":
            out_val = lv - rv
        elif dop == "multiplication":
            out_val = lv * rv
        elif dop in {"division", "ratio"}:
            if rv == 0:
                status = ObservationStatus.PARTIAL_DATA
                out_val = None
                notes.append(f"Division by zero in {dop} ({lv} / 0); returning None with PARTIAL_DATA.")
            else:
                out_val = round(lv / rv, 6)
        elif dop == "percentage_change":
            if rv == 0:
                status = ObservationStatus.PARTIAL_DATA
                out_val = None
                notes.append(f"Division by zero in percentage_change (({lv} - 0) / 0); returning None with PARTIAL_DATA.")
            else:
                out_val = round(((lv - rv) / rv) * 100.0, 4)

        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.SCALAR_RESULT,
            status=status,
            caller_scope=scope,
            source_ids=merged_src,
            metric_unit=mu,
            association_scope=asc,
            actual_count=1 if out_val is not None else 0,
            duration_ms=elapsed_ms(started),
            notes=(f"formula={formula}", f"operands=({lv!r}, {rv!r})") + tuple(notes),
        )
        return RuntimeResult(
            result_type=ResultType.SCALAR_RESULT,
            status=status,
            provenance=prov,
            scalar_value=out_val,
            formula=formula,
            operands=(lv, rv),
            rows=[{"value": out_val}],
            total_count=1 if out_val is not None else 0,
        )

    # ------------------------------------------------------------------
    # 16. SORT
    # ------------------------------------------------------------------
    if op == OperationType.SORT:
        inp = inputs[0]
        field_ref = args["field"]
        descending = bool(args.get("descending"))
        sorted_rows = sorted(
            inp.rows,
            key=lambda r: _sort_key_for_value(_lookup_row_value(r, field_ref, inp.entity_names)),
            reverse=descending,
        )
        # Keep None values strictly at the end even when descending=True
        non_null = [r for r in sorted_rows if _lookup_row_value(r, field_ref, inp.entity_names) is not None]
        nulls = [r for r in sorted_rows if _lookup_row_value(r, field_ref, inp.entity_names) is None]
        final_rows = non_null + nulls
        cu = CountUnit(args["count_unit"]) if args.get("count_unit") else inp.provenance.count_unit
        mu = MetricUnit(args["metric_unit"]) if args.get("metric_unit") else inp.provenance.metric_unit
        asc = AssociationScope(args["association_scope"]) if args.get("association_scope") else inp.provenance.association_scope
        status = ObservationStatus.OK if final_rows else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            count_unit=cu,
            metric_unit=mu,
            association_scope=asc,
            actual_count=len(final_rows),
            truncated=inp.provenance.truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=final_rows,
            projected_fields=inp.projected_fields,
            group_by_fields=inp.group_by_fields,
            total_count=inp.total_count,
        )

    # ------------------------------------------------------------------
    # 17. LIMIT
    # ------------------------------------------------------------------
    if op == OperationType.LIMIT:
        inp = inputs[0]
        lim = int(args["limit"])
        sliced = inp.rows[:lim]
        truncated = inp.provenance.truncated or (len(inp.rows) > lim)
        cu = CountUnit(args["count_unit"]) if args.get("count_unit") else inp.provenance.count_unit
        mu = MetricUnit(args["metric_unit"]) if args.get("metric_unit") else inp.provenance.metric_unit
        asc = AssociationScope(args["association_scope"]) if args.get("association_scope") else inp.provenance.association_scope
        status = ObservationStatus.OK if sliced else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            count_unit=cu,
            metric_unit=mu,
            association_scope=asc,
            requested_count=lim,
            actual_count=len(sliced),
            truncated=truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=sliced,
            projected_fields=inp.projected_fields,
            group_by_fields=inp.group_by_fields,
            total_count=inp.total_count,
        )

    # ------------------------------------------------------------------
    # 18. GET_DETAILS (safe candidates for unresolved ResolutionResult!)
    # ------------------------------------------------------------------
    if op == OperationType.GET_DETAILS:
        inp = inputs[0]
        lim = args.get("limit") or _output_limit_for_entity(inp.entity_name, ctx)
        req_fields = args.get("fields")

        if inp.result_type == ResultType.RESOLUTION_RESULT and inp.resolution is not None:
            rd = inp.resolution
            if rd.outcome in {ResolutionOutcome.AMBIGUOUS, ResolutionOutcome.SUGGESTED}:
                rows = [c.to_dict() for c in rd.candidates[:lim]]
                status = ObservationStatus.AMBIGUOUS
                notes = (f"unresolved_outcome={rd.outcome.value}", "never_auto_selected_candidate_1")
            elif rd.outcome == ResolutionOutcome.NOT_FOUND:
                rows = []
                status = ObservationStatus.EMPTY
                notes = ("unresolved_outcome=NOT_FOUND",)
            else:
                # Confidently resolved single entity -> hydrate public record
                with read_only_timeout_block(ctx.db_statement_timeout_ms):
                    obj = _base_public_queryset(rd.entity_name).filter(id=rd.resolved_id).first()
                    rows = [_serialize_model_row(rd.entity_name, obj)] if obj else []
                status = ObservationStatus.OK if rows else ObservationStatus.EMPTY
                notes = (f"resolved_outcome={rd.outcome.value}",)
            prov = ProvenanceEnvelope(
                operation_id=node.node_id,
                operation_type=op,
                result_type=ResultType.RECORD_SET,
                status=status,
                caller_scope=scope,
                source_ids=inp.provenance.source_ids,
                requested_count=lim,
                actual_count=len(rows),
                duration_ms=elapsed_ms(started),
                notes=notes,
            )
            return RuntimeResult(
                result_type=ResultType.RECORD_SET,
                status=status,
                provenance=prov,
                entity_name=rd.entity_name,
                entity_names=(rd.entity_name,),
                rows=rows,
                total_count=len(rows),
            )

        out_rows = inp.rows[:lim]
        if req_fields:
            projected = []
            for r in out_rows:
                nr = {"id": r.get("id")} if "id" in r else {}
                for f in req_fields:
                    sp = resolve_registered_field(f, inp.entity_names)
                    nr[f] = _lookup_row_value(r, f"{sp.entity}.{sp.logical_name}", inp.entity_names)
                projected.append(nr)
            out_rows = projected
        truncated = inp.provenance.truncated or (len(inp.rows) > lim)
        status = ObservationStatus.OK if out_rows else ObservationStatus.EMPTY
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=status,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            requested_count=lim,
            actual_count=len(out_rows),
            truncated=truncated,
            duration_ms=elapsed_ms(started),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=status,
            provenance=prov,
            entity_name=inp.entity_name,
            entity_names=inp.entity_names,
            rows=out_rows,
            total_count=inp.total_count,
            completeness=dict(inp.completeness),
        )

    # ------------------------------------------------------------------
    # 19. EXPLAIN_RESULT
    # ------------------------------------------------------------------
    if op == OperationType.EXPLAIN_RESULT:
        inp = inputs[0]
        target = args.get("explain_target") or "provenance"
        if target == "provenance":
            payload = {"explain_target": "provenance", "upstream_provenance": inp.provenance.to_dict()}
        elif target == "filters":
            payload = {"explain_target": "filters", "applied_filters": list(inp.provenance.applied_filters)}
        elif target == "visibility":
            payload = {
                "explain_target": "visibility",
                "caller_scope": scope.mode,
                "rules": [
                    "Public publications require >=1 APPROVED, non-removed association with active faculty, user, and department.",
                    "Public faculty require active profile, user, and department.",
                    "External listed authors remain visible on public publications.",
                    "Emails, unclaimed_faculty_ids, moderation fields, and raw embeddings are excluded.",
                ],
            }
        elif target == "completeness":
            payload = {
                "explain_target": "completeness",
                "data_completeness": inp.provenance.data_completeness,
                "completeness": dict(inp.completeness),
            }
        else:
            payload = {
                "explain_target": "interpretation",
                "result_type": inp.result_type.value,
                "status": inp.status.value,
                "notes": list(inp.provenance.notes),
                "formula": inp.formula,
            }
        prov = ProvenanceEnvelope(
            operation_id=node.node_id,
            operation_type=op,
            result_type=ResultType.RECORD_SET,
            status=ObservationStatus.OK,
            caller_scope=scope,
            source_ids=inp.provenance.source_ids,
            actual_count=1,
            duration_ms=elapsed_ms(started),
            notes=(f"explain_target={target}",),
        )
        return RuntimeResult(
            result_type=ResultType.RECORD_SET,
            status=ObservationStatus.OK,
            provenance=prov,
            rows=[payload],
            total_count=1,
        )

    raise RuntimeContractError(f"Unsupported operation '{op.value}'.")


def execute_plan(
    plan: QueryPlan,
    *,
    context: ExecutionContext | None = None,
    bindings: Mapping[str, TrustedResolutionBinding] | None = None,
) -> ExecutionObservation:
    """Execute a validated immutable QA-2 QueryPlan deterministically in topological order."""
    started = time.monotonic()
    ctx = context or ExecutionContext()
    trusted_bindings = bindings or {}
    all_prov: dict[str, ProvenanceEnvelope] = {}
    warnings: list[str] = []

    # Non-answerable empty plans return immediately with zero DB queries.
    if plan.domain_state != DomainState.IN_DOMAIN_ANSWERABLE or not plan.nodes:
        return ExecutionObservation(
            plan_id=plan.plan_id,
            domain_state=plan.domain_state,
            status=ObservationStatus.EMPTY,
            final_result=None,
            node_provenance={},
            total_duration_ms=elapsed_ms(started),
            warnings=(f"non_answerable_domain_state={plan.domain_state.value}",),
        )

    node_map = plan.node_map()
    results: dict[str, RuntimeResult] = {}

    try:
        for nid in plan.topological_order:
            node = node_map[nid]
            res = _execute_node(node, results, ctx, trusted_bindings, all_prov)
            results[nid] = res
            all_prov[nid] = res.provenance
            for note in res.provenance.notes:
                if "unavailable" in note.lower() or "fallback" in note.lower() or "incomplete" in note.lower():
                    warnings.append(note)

        final = results[plan.output_node_id] if plan.output_node_id else None
        if final is not None:
            final = _apply_final_output_cap(final, ctx)
            all_prov[plan.output_node_id] = final.provenance
            final_status = final.status
        else:
            final_status = ObservationStatus.EMPTY

        return ExecutionObservation(
            plan_id=plan.plan_id,
            domain_state=plan.domain_state,
            status=final_status,
            final_result=final,
            node_provenance=all_prov,
            total_duration_ms=elapsed_ms(started),
            warnings=tuple(warnings),
        )
    except QueryTimeoutError as exc:
        return ExecutionObservation(
            plan_id=plan.plan_id,
            domain_state=plan.domain_state,
            status=ObservationStatus.FAILED,
            final_result=None,
            node_provenance=all_prov,
            total_duration_ms=elapsed_ms(started),
            warnings=tuple(warnings),
            error=str(exc),
            error_code=exc.code,
        )
    except ExecutionError as exc:
        return ExecutionObservation(
            plan_id=plan.plan_id,
            domain_state=plan.domain_state,
            status=ObservationStatus.FAILED,
            final_result=None,
            node_provenance=all_prov,
            total_duration_ms=elapsed_ms(started),
            warnings=tuple(warnings),
            error=str(exc),
            error_code=exc.code,
        )
    except DatabaseError as exc:
        return ExecutionObservation(
            plan_id=plan.plan_id,
            domain_state=plan.domain_state,
            status=ObservationStatus.FAILED,
            final_result=None,
            node_provenance=all_prov,
            total_duration_ms=elapsed_ms(started),
            warnings=tuple(warnings),
            error=f"Database error during execution: {type(exc).__name__}.",
            error_code="database_error",
        )
