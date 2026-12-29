"""Focused PostgreSQL regression tests for QA-3 Workstreams A–I (baseline 97d9cd9)."""

from datetime import date
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.db import connection
from django.test import TestCase

from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.db_safety import read_only_timeout_block
from assistant.entity_resolver import resolve_entity
from assistant.executor import execute_plan
from assistant.registries import get_relationship
from assistant.relationships_exec import execute_traverse_relationship
from assistant.retrieval_adapter import (
    _build_relaxed_or_websearch,
    expand_cs_query_variants,
    search_publications_hybrid_qa3,
)
from assistant.runtime_types import ExecutionContext, QueryTimeoutError
from assistant.types import ObservationStatus, ResolutionOutcome
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import (
    ApprovalStatus,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)

User = get_user_model()


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "qa3_reg",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


def _unit_vec(idx: int) -> list[float]:
    v = [0.0] * 384
    v[idx] = 1.0
    return v


class TestQA3WorkstreamsARegressions(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_ec = Department.objects.create(code="EC", name="Electronics", is_active=True)

        def _make_fac(email, name, dept, *, active=True, designation="Professor"):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=active)
            return FacultyProfile.objects.create(
                user=u, department=dept, full_name=name, designation=designation, is_active=active,
            )

        cls.fac_a = _make_fac("a@ddu.ac.in", "Dr. Alice K. Patel", cls.dept_ce)
        cls.fac_b = _make_fac("b@ddu.ac.in", "Dr. Bob Patel", cls.dept_ce)
        cls.fac_c = _make_fac("c@ddu.ac.in", "Dr. Carol Mehta", cls.dept_ce)
        cls.fac_d = _make_fac("d@ddu.ac.in", "Dr. Dev Shah", cls.dept_ec)
        cls.fac_e = _make_fac("e@ddu.ac.in", "Dr. Esha Trivedi", cls.dept_ec)
        cls.fac_inact = _make_fac("off@ddu.ac.in", "Dr. Hidden Inactive", cls.dept_ce, active=False)

        # P1: Alice APPROVED (pos 1), Bob PENDING (pos 2), Carol REJECTED (pos 3), Dev REMOVED (pos 4), External (pos 5)
        cls.p1 = Publication.objects.create(
            title="AI Security Paper", publication_year=2026, publication_date=date(2026, 2, 10),
            venue_type="JOURNAL", keywords=["AI", "Security"],
        )
        PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_a, author_name="Alice K. Patel", author_position=1, approval_status=ApprovalStatus.APPROVED)
        cls.pa_pending = PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_b, author_name="Bob Patel", author_position=2, approval_status=ApprovalStatus.PENDING)
        cls.pa_rejected = PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_c, author_name="Carol Mehta", author_position=3, approval_status=ApprovalStatus.REJECTED)
        cls.pa_removed = PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_d, author_name="Dev Shah", author_position=4, approval_status=ApprovalStatus.APPROVED, is_removed=True)
        cls.pa_ext = PublicationAuthor.objects.create(publication=cls.p1, faculty=None, author_name="Zara External", author_position=5)

        # P2: Duplicate slots — raw unlinked Alice (pos 1) FOLLOWED BY approved Alice (pos 2) + inactive FK (pos 3)
        cls.p2 = Publication.objects.create(
            title="Training Deep Models", publication_year=2024, publication_date=None,
            venue_type="CONFERENCE", keywords=["training", "optimization"],
        )
        PublicationAuthor.objects.create(publication=cls.p2, faculty=None, author_name="Dr. Alice K. Patel", author_position=1)
        PublicationAuthor.objects.create(publication=cls.p2, faculty=cls.fac_a, author_name="Alice K. Patel", author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p2, faculty=cls.fac_inact, author_name="Hidden Inactive", author_position=3, approval_status=ApprovalStatus.APPROVED)

        # P3: Approved Bob (pos 1) + Unlinked Alice (pos 2) for symmetry & unlinked DDU classification test
        #     (Esha is NOT on P1-P4 so Esha is strictly hop-2 via Alice->Dev->Esha!)
        cls.p3 = Publication.objects.create(
            title="Systems Benchmark", publication_year=2022, publication_date=date(2022, 5, 1),
            venue_type="JOURNAL", keywords=["machine learning"],
        )
        PublicationAuthor.objects.create(publication=cls.p3, faculty=cls.fac_b, author_name="Bob Patel", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p3, faculty=None, author_name="Alice K. Patel", author_position=2)

        # P4: Approved Alice (pos 1) + Approved Dev (pos 2) -> creates approved hop-1 Alice<->Dev
        cls.p4 = Publication.objects.create(
            title="Edge Computing", publication_year=2024, publication_date=date(2024, 1, 1),
            venue_type="JOURNAL", keywords=["iot"],
        )
        PublicationAuthor.objects.create(publication=cls.p4, faculty=cls.fac_a, author_name="Alice K. Patel", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p4, faculty=cls.fac_d, author_name="Dev Shah", author_position=2, approval_status=ApprovalStatus.APPROVED)

        # P5: Approved Dev (pos 1) + Approved Esha (pos 2) -> creates strictly hop-2 Alice->Dev->Esha
        cls.p5 = Publication.objects.create(
            title="Distributed Graphs", publication_year=2023, publication_date=None,
            venue_type="CONFERENCE", keywords=["graphs"],
        )
        PublicationAuthor.objects.create(publication=cls.p5, faculty=cls.fac_d, author_name="Dev Shah", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p5, faculty=cls.fac_e, author_name="Esha Trivedi", author_position=2, approval_status=ApprovalStatus.APPROVED)

        PublicationEmbedding.objects.create(publication=cls.p1, model_name="BAAI/bge-small-en-v1.5", content_hash="h1", embedding=_unit_vec(0))

    # --- Workstream A: Redaction, raw_matched_faculty, dup slots, FACULTY_ASSOCIATIONS ---
    def test_a1_a2_non_approved_fk_redaction_and_no_moderation_leak(self):
        # SCAN PublicationAuthor redacts PENDING/REJECTED/REMOVED/inactive faculty_id & omits author_type="DDU_FACULTY"
        obs = execute_plan(compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor")])))
        by_id = {r["id"]: r for r in obs.final_result.rows}
        for hidden_id in (str(self.pa_pending.id), str(self.pa_rejected.id), str(self.pa_removed.id)):
            self.assertIsNone(by_id[hidden_id]["PublicationAuthor.faculty_id"])
            self.assertNotIn("author_type", by_id[hidden_id])
            self.assertNotIn("is_external", by_id[hidden_id])

        # listed_authors forward also redacts non-approved FKs
        la = execute_traverse_relationship(get_relationship("listed_authors"), source_ids=[str(self.p1.id)], direction="forward")
        la_by_id = {r["id"]: r for r in la.rows}
        self.assertIsNone(la_by_id[str(self.pa_pending.id)]["PublicationAuthor.faculty_id"])
        self.assertNotIn("non_approved_linked", str(la.rows))

        # raw_matched_faculty treats PENDING/REJECTED/REMOVED as unlinked name matches (NO non_approved_linked!)
        rmf = execute_traverse_relationship(get_relationship("raw_matched_faculty"), source_ids=[str(self.p1.id)], direction="forward")
        self.assertNotIn("non_approved_linked", str(rmf.rows))
        rmf_by_fid = {r["id"]: r for r in rmf.rows}
        self.assertTrue(rmf_by_fid[str(self.fac_a.id)]["is_approved"])
        # Bob's name match is preserved (no leak by omission!) but strictly NOT approved
        self.assertIn(str(self.fac_b.id), rmf_by_fid)
        self.assertFalse(rmf_by_fid[str(self.fac_b.id)]["is_approved"])
        self.assertEqual(rmf_by_fid[str(self.fac_b.id)]["match_kind"], "raw_name_match")

    def test_a3_order_independent_duplicate_slot_merge(self):
        # P2 has raw unlinked Alice at pos 1 followed by APPROVED Alice at pos 2 -> approved MUST win!
        rmf = execute_traverse_relationship(get_relationship("raw_matched_faculty"), source_ids=[str(self.p2.id)], direction="forward")
        alice_rows = [r for r in rmf.rows if r["id"] == str(self.fac_a.id)]
        self.assertEqual(len(alice_rows), 1)
        self.assertTrue(alice_rows[0]["is_approved"])
        self.assertEqual(alice_rows[0]["match_kind"], "approved_linked")

    def test_a4_faculty_associations_count_and_scope_validation(self):
        # P1 has 1 approved active (Alice), 1 pending, 1 rejected, 1 removed, 1 external -> count MUST be 1!
        obs = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="title", predicate_op="eq", value="AI Security Paper"),
            _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
        ])))
        self.assertEqual(obs.status, ObservationStatus.OK)
        self.assertEqual(obs.final_result.scalar_value, 1)

        # Disallowed scope (RAW_LISTED_ALL) on FACULTY_ASSOCIATIONS under PUBLIC fails closed
        obs_bad = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="RAW_LISTED_ALL"),
        ])))
        self.assertEqual(obs_bad.status, ObservationStatus.FAILED)

    # --- Workstream B: Collaboration symmetry, unlinked DDU, hop-2 approved-only, author_role ---
    def test_b1_b2_b3_b5_collaboration_symmetry_hop2_and_roles(self):
        # B2: Symmetric raw co-authorship between Alice (unlinked on P3) and Bob (linked on P3)
        co_ab = execute_traverse_relationship(get_relationship("coauthored_with"), source_ids=[str(self.fac_a.id)], direction="symmetric", depth=1)
        co_ba = execute_traverse_relationship(get_relationship("coauthored_with"), source_ids=[str(self.fac_b.id)], direction="symmetric", depth=1)
        self.assertIn(str(self.fac_b.id), {r["id"] for r in co_ab.rows})
        self.assertIn(str(self.fac_a.id), {r["id"] for r in co_ba.rows})
        ab_row = next(r for r in co_ab.rows if r["id"] == str(self.fac_b.id))
        ba_row = next(r for r in co_ba.rows if r["id"] == str(self.fac_a.id))
        self.assertEqual(ab_row["raw_count"], ba_row["raw_count"])
        self.assertEqual(ab_row["approved_count"], 0)  # P1 Bob is PENDING, P3 Alice is unlinked!

        # B1: coauthored_with_listed classifies unlinked Alice on P3 as DDU_FACULTY (NOT EXTERNAL_AUTHOR)
        col_bob = execute_traverse_relationship(get_relationship("coauthored_with_listed"), source_ids=[str(self.fac_b.id)], direction="forward", depth=1)
        alice_col = [r for r in col_bob.rows if r["partner_key"] == f"ddu:{self.fac_a.id}"]
        self.assertEqual(len(alice_col), 1)
        self.assertEqual(alice_col[0]["author_type"], "DDU_FACULTY")
        self.assertEqual(alice_col[0]["approved_count"], 0)
        self.assertIsNone(alice_col[0]["PublicationAuthor.faculty_id"])  # never leaks non-approved FK!

        # B3: hop-2 expands ONLY through approved hop-1 edges (Alice -> Dev -> Esha via P4 & P5);
        #     Carol is already a hop-1 raw neighbor via P1's public author_name so she is excluded from hop-2.
        co2 = execute_traverse_relationship(get_relationship("coauthored_with"), source_ids=[str(self.fac_a.id)], direction="symmetric", depth=2)
        hop2_map = {r["id"]: r for r in co2.rows if r["hop_distance"] == 2}
        self.assertIn(str(self.fac_e.id), hop2_map)
        self.assertEqual(hop2_map[str(self.fac_e.id)]["via_faculty_id"], str(self.fac_d.id))
        self.assertEqual(hop2_map[str(self.fac_e.id)]["raw_count"], 0)  # hop-2 approved only!
        self.assertNotIn(str(self.fac_c.id), hop2_map)

        # B5: author_role="LAST" filters partner position against per-pub Max(author_position)
        col_last = execute_traverse_relationship(get_relationship("coauthored_with_listed"), source_ids=[str(self.fac_a.id)], direction="forward", depth=1, author_role="LAST")
        last_names = {r["PublicationAuthor.author_name"] for r in col_last.rows}
        self.assertIn("Zara External", last_names)  # pos 5 on P1 (max=5)
        self.assertNotIn("Bob Patel", last_names)   # pos 2 on P1 (max=5), pos 1 on P3 (max=3)

    # --- Workstream C: faculty_department dedup, JOIN identity, JOIN->TRAVERSE, truncation ---
    def test_c1_c2_c3_join_three_faculty_same_dept_and_truncation(self):
        # C1: 3 active faculty in CE MUST all be preserved by faculty_department forward
        fd = execute_traverse_relationship(
            get_relationship("faculty_department"),
            source_ids=[str(self.fac_a.id), str(self.fac_b.id), str(self.fac_c.id)],
            direction="forward",
        )
        self.assertEqual(len(fd.rows), 3)

        # C2: JOIN retains all 3 CE faculty, preserves left `id` and both `<Entity>.id`, supports PROJECT, FILTER, TRAVERSE
        obs_join = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "scan", [], "EntitySet", entity="Department"),
            _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="faculty_department", join_mode="inner"),
            _n("n4", "filter", ["n3"], "RecordSet", field="Department.code", predicate_op="eq", value="CE"),
            _n("n5", "project", ["n4"], "RecordSet", fields=["FacultyProfile.full_name", "Department.code"]),
        ])))
        self.assertEqual(len(obs_join.final_result.rows), 3)

        # JOIN -> TRAVERSE uses qualified `<expected_src>.id` (Department.id, NOT overwritten FacultyProfile.id)
        obs_jt = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "scan", [], "EntitySet", entity="Department"),
            _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="faculty_department", join_mode="inner"),
            _n("n4", "traverse", ["n3"], "RelationshipSet", relationship="faculty_department", direction="reverse", depth=1),
        ])))
        self.assertEqual(obs_jt.status, ObservationStatus.OK)
        self.assertEqual(len(obs_jt.final_result.rows), 5)  # 5 active public faculty (Alice, Bob, Carol, Dev, Esha)

        # C3: Upstream truncation propagates through JOIN
        ctx = ExecutionContext(max_intermediate_records=1)
        obs_tr = execute_plan(
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n2", "scan", [], "EntitySet", entity="Department"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="faculty_department", join_mode="inner"),
            ])),
            context=ctx,
        )
        self.assertTrue(obs_tr.final_result.provenance.truncated)

    # --- Workstream D: In-memory RelativeDateWindow & composite completeness ---
    def test_d1_d2_in_memory_relative_date_and_completeness(self):
        ctx = ExecutionContext(reference_date=date(2026, 12, 29))
        obs = execute_plan(
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n3", "join", ["n1", "n2"], "RecordSet", relationship="approved_faculty", join_mode="inner"),
                _n("n4", "filter", ["n3"], "RecordSet", field="Publication.publication_date", predicate_op="gte", relative_amount=5, relative_unit="years", relative_direction="past"),
            ])),
            context=ctx,
        )
        self.assertEqual(obs.status, ObservationStatus.PARTIAL_DATA)
        self.assertIn("publication_date", obs.final_result.completeness)
        self.assertGreater(obs.final_result.completeness["publication_date"]["missing"], 0)
        self.assertTrue(all(r["Publication.publication_date"] is not None for r in obs.final_result.rows))

    # --- Workstream E & F: GROUP -> AGGREGATE, count-unit allowlist, include_zero scope, SET_OPERATION ---
    def test_e1_e3_e4_e5_f_group_agg_count_units_and_set_op(self):
        # E1: GROUP by venue_type -> AGGREGATE sum/average/min/max/count_distinct on publication_year
        for fn, expected_journal in (
            ("sum", 2026 + 2022 + 2024),
            ("average", round((2026 + 2022 + 2024) / 3, 4)),
            ("minimum", 2022),
            ("maximum", 2026),
        ):
            obs = execute_plan(compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["venue_type"], include_zero_entities=True),
                _n("n3", "aggregate", ["n2"], "AggregateResult", metric_unit="SCALAR_VALUE", aggregate_fn=fn, field="publication_year"),
            ])))
            by_vt = {r["venue_type"]: r[fn] for r in obs.final_result.rows}
            self.assertEqual(by_vt["JOURNAL"], expected_journal, msg=fn)
            self.assertIsNone(by_vt["PATENT"], msg=f"zero group {fn}")

        # E3: Incompatible (entity, count_unit) rejected
        obs_bad_cu = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="FACULTY_MEMBERS"),
        ])))
        self.assertEqual(obs_bad_cu.status, ObservationStatus.FAILED)

        # E4: EXTERNAL_AUTHORS excludes unlinked active DDU Alice (P2, P3) and counts Zara External + Hidden Inactive (2)
        #     (Hidden Inactive's non-public FK is treated neutrally as unlinked so hidden status is not leaked!)
        obs_ext = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="EXTERNAL_AUTHORS"),
        ])))
        self.assertEqual(obs_ext.final_result.scalar_value, 2)

        # E5: include_zero_entities=True respects upstream department filter (does NOT leak EC faculty!)
        obs_zero = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "filter", ["n1"], "RecordSet", field="department_id", predicate_op="eq", value=str(self.dept_ce.id)),
            _n("n3", "group", ["n2"], "GroupedResult", group_by=["FacultyProfile.id"], include_zero_entities=True),
        ])))
        self.assertEqual(len(obs_zero.final_result.rows), 3)  # CE only: Alice, Bob, Carol

        # F: SET_OPERATION propagates upstream truncation when projected
        ctx = ExecutionContext(max_intermediate_records=1)
        obs_set = execute_plan(
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n3", "project", ["n1"], "RecordSet", fields=["title"]),
                _n("n4", "set_operation", ["n2", "n3"], "RecordSet", set_op="union"),
            ])),
            context=ctx,
        )
        self.assertTrue(obs_set.final_result.provenance.truncated)

        # F: RelationshipSet set_operation fails closed at compile time under QA-2 semantic validation
        with self.assertRaises(QueryPlanValidationError):
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n3", "traverse", ["n1"], "RelationshipSet", relationship="approved_faculty", direction="forward"),
                _n("n4", "set_operation", ["n2", "n3"], "RecordSet", set_op="union"),
            ]))

    # --- Workstream G: Initial-only, fuzzy caps, PublicationAuthor >500 ---
    def test_g1_g2_g3_resolver_safety(self):
        # G3: Initial-only query "A. Patel" must NEVER become HIGH_CONFIDENCE
        r_init = resolve_entity("FacultyProfile", "A. Patel")
        self.assertNotEqual(r_init.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertIsNone(r_init.resolved_id)

        # G2: One-character typo on Publication title -> SUGGESTED (not HIGH_CONFIDENCE)
        r_pub = resolve_entity("Publication", "Edge Computng")
        self.assertEqual(r_pub.outcome, ResolutionOutcome.SUGGESTED)
        self.assertIsNone(r_pub.resolved_id)

        # G1: >500 PublicationAuthor rows with target past row 500 still found via SQL pre-filter!
        bulk_authors = [
            PublicationAuthor(
                publication=self.p1,
                faculty=None,
                author_name=f"Filler Author {i:04d}",
                author_position=10 + i,
            )
            for i in range(510)
        ]
        bulk_authors.append(
            PublicationAuthor(publication=self.p1, faculty=None, author_name="Zzz Target PastFiveHundred", author_position=600)
        )
        PublicationAuthor.objects.bulk_create(bulk_authors)
        r_past = resolve_entity("PublicationAuthor", "Zzz Target PastFiveHundred")
        self.assertEqual(r_past.outcome, ResolutionOutcome.EXACT)

    # --- Workstream H: Hybrid vector-only isolation, acronym phrase, stopwords, JSON keyword tokens ---
    def test_h1_h2_h3_h4_retrieval_and_json_keywords(self):
        # H1: Vector-only hits MUST NOT populate factual items or return status OK when lexical is 0
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value={"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}):
            hyb = search_publications_hybrid_qa3("NonexistentZzzQuery", context=ExecutionContext())
            self.assertEqual(hyb.status, ObservationStatus.EMPTY)
            self.assertEqual(hyb.items, [])
            self.assertEqual(len(hyb.suggestions), 1)
            self.assertIn("vector_only_hits_isolated_in_suggestions", hyb.notes)

        # H2: Phrase-to-acronym inside surrounding words
        variants = expand_cs_query_variants("machine learning papers")
        self.assertIn("ML papers", variants)

        # H3: Conversational stopwords stripped in relaxed OR fallback
        or_q = _build_relaxed_or_websearch("find papers about machine learning")
        self.assertIsNotNone(or_q)
        self.assertNotIn("find", or_q.split(" OR "))
        self.assertNotIn("papers", or_q.split(" OR "))
        self.assertIn("machine", or_q.split(" OR "))

        # H4: JSON keywords `contains` "ai" matches P1 (["AI", "Security"]), NOT P2 (["training", "optimization"])!
        obs_ai = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="keywords", predicate_op="contains", value="ai"),
        ])))
        self.assertEqual({r["id"] for r in obs_ai.final_result.rows}, {str(self.p1.id)})

    # --- Workstream E2: Exact SQL aggregate over >500 publications ---
    def test_e2_exact_sql_aggregate_above_500_records(self):
        pubs = [
            Publication(title=f"Bulk Pub {i:04d}", publication_year=2020, normalized_title=f"bulk pub {i:04d}")
            for i in range(505)
        ]
        Publication.objects.bulk_create(pubs)
        PublicationAuthor.objects.bulk_create([
            PublicationAuthor(
                publication=p, faculty=self.fac_a, author_name="Alice K. Patel",
                author_position=1, approval_status=ApprovalStatus.APPROVED,
            )
            for p in pubs
        ])
        obs = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ])))
        self.assertEqual(obs.final_result.scalar_value, 510)  # 5 fixture pubs + 505 bulk pubs!
        self.assertTrue(obs.node_provenance["n1"].truncated)

    # --- Workstream I: db_safety clean savepoint rollback & restore ---
    def test_i_db_safety_timeout_no_leak(self):
        with connection.cursor() as cur:
            cur.execute("SHOW statement_timeout")
            before = cur.fetchone()[0]
        with self.assertRaises(QueryTimeoutError):
            with read_only_timeout_block(timeout_ms=100):
                with connection.cursor() as cur:
                    cur.execute("SELECT pg_sleep(1.5)")
        with connection.cursor() as cur:
            cur.execute("SHOW statement_timeout")
            after = cur.fetchone()[0]
        self.assertEqual(before, after)
        self.assertEqual(Publication.objects.count(), 5)

    # --- QA-3 Correctness II: Corrections A, B, C, D, E, F, G, H, I ---
    def test_corr_a_resolver_never_leaks_moderation_metadata(self):
        # Check UUID-based resolution for approved, pending, rejected, removed, inactive link + name-based
        pa_approved = PublicationAuthor.objects.get(publication=self.p1, author_position=1)
        pa_inactive = PublicationAuthor.objects.get(publication=self.p2, author_position=3)
        for pa_row in (pa_approved, self.pa_pending, self.pa_rejected, self.pa_removed, pa_inactive):
            res = resolve_entity("PublicationAuthor", str(pa_row.id))
            self.assertEqual(res.outcome, ResolutionOutcome.EXACT)
            cand = res.candidates[0].to_dict()
            self.assertNotIn("is_approved_faculty", cand)
            self.assertNotIn("faculty_id", cand)
            self.assertNotIn("approval_status", cand)
            self.assertNotIn("is_removed", cand)
            self.assertNotIn("is_external", cand)
            self.assertIn("publication_id", cand)
            self.assertIn("author_position", cand)

        res_name = resolve_entity("PublicationAuthor", "Bob Patel")
        for c in res_name.candidates:
            d = c.to_dict()
            self.assertNotIn("is_approved_faculty", d)
            self.assertNotIn("faculty_id", d)
            self.assertNotIn("approval_status", d)

    def test_corr_b_e_grouped_count_unit_validation_and_author_units_fail_closed(self):
        # Valid grouped UNIQUE_PUBLICATIONS on Publication -> OK
        obs_ok = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["venue_type"]),
            _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ])))
        self.assertEqual(obs_ok.status, ObservationStatus.OK)

        # Valid grouped FACULTY_MEMBERS on FacultyProfile -> OK
        obs_fm = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["department_id"]),
            _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="FACULTY_MEMBERS"),
        ])))
        self.assertEqual(obs_fm.status, ObservationStatus.OK)

        # Invalid count_unit/entity combos rejected on GroupedResult
        for ent, gfield, bad_cu in (
            ("Publication", "venue_type", "FACULTY_MEMBERS"),
            ("FacultyProfile", "department_id", "UNIQUE_PUBLICATIONS"),
        ):
            obs_bad = execute_plan(compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity=ent),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=[gfield]),
                _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit=bad_cu),
            ])))
            self.assertEqual(obs_bad.status, ObservationStatus.FAILED, msg=f"{ent}/{bad_cu}")
            self.assertEqual(obs_bad.error_code, "incompatible_count_unit")

        # Author-based grouped count units fail closed (never silently substitute Count("id", distinct=True))
        for auth_cu in ("LISTED_AUTHOR_SLOTS", "EXTERNAL_AUTHORS", "DISTINCT_AUTHORS", "FACULTY_ASSOCIATIONS"):
            obs_au = execute_plan(compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "group", ["n1"], "GroupedResult", group_by=["venue_type"]),
                _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit=auth_cu),
            ])))
            self.assertEqual(obs_au.status, ObservationStatus.FAILED, msg=f"grouped/{auth_cu}")
            self.assertEqual(obs_au.error_code, "unsupported_grouped_count_unit")

        # Disallowed scope on grouped FACULTY_ASSOCIATIONS rejected
        obs_sc = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["venue_type"]),
            _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS", association_scope="RAW_LISTED_ALL"),
        ])))
        self.assertEqual(obs_sc.status, ObservationStatus.FAILED)
        self.assertEqual(obs_sc.error_code, "incompatible_association_scope")

        # Author-based count_unit paired with aggregate_fn="count" + unrelated field rejected
        obs_pair = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["venue_type"]),
            _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="LISTED_AUTHOR_SLOTS", aggregate_fn="count", field="venue_name"),
        ])))
        self.assertEqual(obs_pair.status, ObservationStatus.FAILED)
        self.assertEqual(obs_pair.error_code, "incompatible_grouped_count_unit")

    def test_corr_c_faculty_associations_defense_in_depth_public_pub_filter(self):
        # Under the live 5-condition visibility rule, an APPROVED active row guarantees its pub is public.
        # Verify the FacultyProfile path applies get_public_publications_queryset() defense-in-depth
        # by restricting the mocked public queryset to exclude P4.
        limited_pub_qs = Publication.objects.filter(id=self.p1.id)
        with patch("assistant.executor.get_public_publications_queryset", return_value=limited_pub_qs):
            obs = execute_plan(compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n2", "filter", ["n1"], "RecordSet", field="id", predicate_op="eq", value=str(self.fac_a.id)),
                _n("n3", "aggregate", ["n2"], "AggregateResult", count_unit="FACULTY_ASSOCIATIONS"),
            ])))
        self.assertEqual(obs.status, ObservationStatus.OK)
        self.assertEqual(obs.final_result.scalar_value, 1)  # P1 only (P2, P4 excluded by mocked public pub set)

    def test_corr_d_hybrid_rrf_preserves_sources_and_row_match_quality(self):
        # Create second embedded publication that will NOT match lexical "Security"
        p_vec_only = Publication.objects.create(title="Unrelated Quantum Physics", publication_year=2025, venue_type="JOURNAL")
        PublicationAuthor.objects.create(publication=p_vec_only, faculty=self.fac_a, author_name="Alice K. Patel", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationEmbedding.objects.create(publication=p_vec_only, model_name="BAAI/bge-small-en-v1.5", content_hash="hv2", embedding=_unit_vec(0))

        with patch("assistant.retrieval_adapter.generate_embeddings", return_value={"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}):
            hyb = search_publications_hybrid_qa3("Security", context=ExecutionContext())
        self.assertEqual(hyb.status, ObservationStatus.OK)
        by_id = {r["id"]: r for r in hyb.items}
        # P1 matched both fts and vector -> lexical match_quality preserved + both sources
        self.assertEqual(sorted(by_id[str(self.p1.id)]["sources"]), ["fts", "vector"])
        self.assertNotEqual(by_id[str(self.p1.id)]["match_quality"], "SEMANTIC_SUGGESTION")
        # p_vec_only matched vector ONLY -> tagged SEMANTIC_SUGGESTION and sources == ["vector"]
        self.assertEqual(by_id[str(p_vec_only.id)]["sources"], ["vector"])
        self.assertEqual(by_id[str(p_vec_only.id)]["match_quality"], "SEMANTIC_SUGGESTION")

    def test_corr_f_stored_initial_name_cannot_auto_resolve_initial_query(self):
        u_init = User.objects.create_user(email="akp@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        fac_init = FacultyProfile.objects.create(
            user=u_init, department=self.dept_ec, full_name="Dr. A. K. Sharma",
            designation="Professor", is_active=True,
        )
        # Initial-only query 'A. Sharma' against stored 'Dr. A. K. Sharma' MUST NOT become HIGH_CONFIDENCE
        r_short = resolve_entity("FacultyProfile", "A. Sharma")
        self.assertNotEqual(r_short.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertIsNone(r_short.resolved_id)
        # Normalized exact match 'A. K. Sharma' still resolves deterministically via NORMALIZED
        r_norm = resolve_entity("FacultyProfile", "A. K. Sharma")
        self.assertEqual(r_norm.outcome, ResolutionOutcome.NORMALIZED)
        self.assertEqual(r_norm.resolved_id, str(fac_init.id))

    def test_corr_g_publication_author_single_word_typo_anchor_fallback(self):
        PublicationAuthor.objects.create(publication=self.p1, faculty=None, author_name="Rajeshwar", author_position=6)
        r_typo = resolve_entity("PublicationAuthor", "Rajeshwr")
        self.assertEqual(r_typo.outcome, ResolutionOutcome.SUGGESTED)
        self.assertIsNone(r_typo.resolved_id)
        self.assertTrue(any(c.display_label == "Rajeshwar" for c in r_typo.candidates))

    def test_corr_h_ambiguous_multi_token_faculty_names_never_merge_as_external(self):
        # Two active public faculty BOTH named "Riya Mehta" + two unlinked author slots named "Riya Mehta"
        u1 = User.objects.create_user(email="rm1@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u2 = User.objects.create_user(email="rm2@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        FacultyProfile.objects.create(user=u1, department=self.dept_ce, full_name="Riya Mehta", designation="Professor", is_active=True)
        FacultyProfile.objects.create(user=u2, department=self.dept_ec, full_name="Riya Mehta", designation="Professor", is_active=True)
        PublicationAuthor.objects.create(publication=self.p1, faculty=None, author_name="Riya Mehta", author_position=7)
        PublicationAuthor.objects.create(publication=self.p2, faculty=None, author_name="Riya Mehta", author_position=7)
        # Genuinely external repeated author SHOULD merge to count 1
        PublicationAuthor.objects.create(publication=self.p1, faculty=None, author_name="Nadia External", author_position=8)
        PublicationAuthor.objects.create(publication=self.p2, faculty=None, author_name="Nadia External", author_position=8)

        # EXTERNAL_AUTHORS count:
        # Zara External (1) + Hidden Inactive (1) + Nadia External (1, merged!) + 2 SEPARATE ambiguous Riya Mehta slots (2) = 5!
        obs_ext = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="EXTERNAL_AUTHORS"),
        ])))
        self.assertEqual(obs_ext.final_result.scalar_value, 5)

        # coauthored_with_listed keeps ambiguous Riya Mehta unlinked, is_ambiguous_faculty_match=True, non-merging
        col = execute_traverse_relationship(get_relationship("coauthored_with_listed"), source_ids=[str(self.fac_a.id)], direction="forward", depth=1)
        riya_rows = [r for r in col.rows if r["PublicationAuthor.author_name"] == "Riya Mehta"]
        self.assertEqual(len(riya_rows), 2)
        self.assertTrue(all(r["is_ambiguous_faculty_match"] for r in riya_rows))
        self.assertTrue(all(r["approved_count"] == 0 for r in riya_rows))

    def test_corr_i_hop2_role_filtering_never_reintroduces_hop1_partner(self):
        # Alice (pos 1) <-> Dev (pos 2) on P4 (APPROVED).
        # Dev (pos 1) <-> Esha (pos 2) on P5 (APPROVED).
        # With author_role=FIRST from Alice:
        #   - Dev is a DIRECT hop-1 partner at pos 2 (excluded by FIRST at hop-1).
        #   - Without unfiltered_hop1 exclusion, Dev could not be excluded safely.
        # Add a third pub P6: Alice (pos 1, APPROVED) <-> Esha (pos 2, APPROVED) so Esha is DIRECT hop-1 at pos 2.
        # With author_role=FIRST from Alice, Esha is excluded at hop-1 and MUST NOT reappear at hop-2 via Dev!
        p6 = Publication.objects.create(title="Direct Edge P6", publication_year=2025, venue_type="JOURNAL")
        PublicationAuthor.objects.create(publication=p6, faculty=self.fac_a, author_name="Alice K. Patel", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=p6, faculty=self.fac_e, author_name="Esha Trivedi", author_position=2, approval_status=ApprovalStatus.APPROVED)

        co_first = execute_traverse_relationship(
            get_relationship("coauthored_with"),
            source_ids=[str(self.fac_a.id)],
            direction="symmetric",
            depth=2,
            author_role="FIRST",
        )
        self.assertNotIn(str(self.fac_e.id), {r["id"] for r in co_first.rows})

        # Same invariant in coauthored_with_listed
        col_first = execute_traverse_relationship(
            get_relationship("coauthored_with_listed"),
            source_ids=[str(self.fac_a.id)],
            direction="forward",
            depth=2,
            author_role="FIRST",
        )
        self.assertNotIn(f"ddu:{self.fac_e.id}", {r["partner_key"] for r in col_first.rows})

        # With depth=2 and author_role=LAST, Esha IS at pos 2 (max=2) at hop-1 (NOT duplicated at hop-2)
        co_last = execute_traverse_relationship(
            get_relationship("coauthored_with"),
            source_ids=[str(self.fac_a.id)],
            direction="symmetric",
            depth=2,
            author_role="LAST",
        )
        esha_rows = [r for r in co_last.rows if r["id"] == str(self.fac_e.id)]
        self.assertEqual(len(esha_rows), 1)
        self.assertEqual(esha_rows[0]["hop_distance"], 1)
