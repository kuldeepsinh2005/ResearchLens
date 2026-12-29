"""PostgreSQL integration tests for QA-3 relationships, analytics, date math, and topic frequency."""

from datetime import date

from django.contrib.auth import get_user_model
from django.test import TestCase

from assistant.compiler import compile_plan
from assistant.date_eval import build_relative_date_q, resolve_relative_date_range
from assistant.executor import execute_plan
from assistant.expressions import FieldDataType, RelativeDateUnit, RelativeDateWindow
from assistant.registries import get_relationship
from assistant.relationships_exec import execute_traverse_relationship
from assistant.retrieval_adapter import compute_topic_frequencies
from assistant.runtime_types import ExecutionContext, RuntimeContractError
from assistant.types import ObservationStatus
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor

User = get_user_model()


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "qa3_rel",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA3RelationshipsAndAnalytics(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_ec = Department.objects.create(code="EC", name="Electronics", is_active=True)

        def _make_fac(email, name, dept, interests=None):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=True)
            return FacultyProfile.objects.create(
                user=u, department=dept, full_name=name, designation="Professor",
                research_interests=interests, is_active=True,
            )

        cls.fac_a = _make_fac("a@ddu.ac.in", "Dr. Alice Mehta", cls.dept_ce, "NLP, Machine Learning, NLP")
        cls.fac_b = _make_fac("b@ddu.ac.in", "Dr. Bob Shah", cls.dept_ce, "Machine Learning")
        cls.fac_c = _make_fac("c@ddu.ac.in", "Dr. Carol Desai", cls.dept_ec, None)
        cls.fac_zero = _make_fac("z@ddu.ac.in", "Dr. Zero Pub", cls.dept_ec, None)

        # P1: Alice (pos 1, APPROVED) + Bob (pos 2, APPROVED) + External "Priya External" (pos 3)
        cls.p1 = Publication.objects.create(
            title="Neural Parsing 2026",
            publication_year=2026,
            publication_date=date(2026, 3, 15),
            venue_type="JOURNAL",
            venue_name="   ",  # whitespace-only -> blank, NOT null!
            keywords=["NLP", "Transformers", "nlp"],
        )
        PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_a, author_name="Alice Mehta", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p1, faculty=cls.fac_b, author_name="Bob Shah", author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p1, faculty=None, author_name="Priya External", author_position=3)

        # P2: Bob (pos 1, APPROVED) + Carol (pos 2, APPROVED) + ambiguous initial-only "A. Patel" (pos 3)
        cls.p2 = Publication.objects.create(
            title="Vision Networks 2024",
            publication_year=2024,
            publication_date=None,  # missing date for completeness test
            venue_type="CONFERENCE",
            keywords=[],  # empty JSON list -> blank, NOT null!
        )
        PublicationAuthor.objects.create(publication=cls.p2, faculty=cls.fac_b, author_name="Bob Shah", author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p2, faculty=cls.fac_c, author_name="Carol Desai", author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p2, faculty=None, author_name="A. Patel", author_position=3)

        # P3: Unlinked Alice slot (faculty_id=NULL) + Bob (pos 2, APPROVED) + ambiguous "A. Patel" (pos 3)
        cls.p3 = Publication.objects.create(
            title="Shared Benchmark 2022",
            publication_year=2022,
            publication_date=date(2022, 6, 1),
            venue_type="JOURNAL",
            keywords=["Deep Learning"],
        )
        PublicationAuthor.objects.create(publication=cls.p3, faculty=None, author_name="Dr. Alice Mehta", author_position=1)
        PublicationAuthor.objects.create(publication=cls.p3, faculty=cls.fac_b, author_name="Bob Shah", author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p3, faculty=None, author_name="A. Patel", author_position=3)

        # P4: Same year 2024 as P2 for ranking ties + missing venue_name=NULL
        cls.p4 = Publication.objects.create(
            title="Graph Models 2024",
            publication_year=2024,
            publication_date=None,
            venue_type="CONFERENCE",
            keywords=["Deep Learning", "Graphs"],
        )
        PublicationAuthor.objects.create(publication=cls.p4, faculty=cls.fac_a, author_name="Alice Mehta", author_position=1, approval_status=ApprovalStatus.APPROVED)

    def test_all_six_relationships_coauthorship_and_author_roles(self):
        # 1. listed_authors with author_role=LAST resolves actual per-pub Max(author_position)
        listed_last = execute_traverse_relationship(
            get_relationship("listed_authors"),
            source_ids=[str(self.p1.id), str(self.p4.id)],
            direction="forward",
            author_role="LAST",
        )
        last_names = {r["PublicationAuthor.author_name"] for r in listed_last.rows}
        self.assertEqual(last_names, {"Priya External", "Alice Mehta"})

        # 2. approved_faculty excludes unlinked slot on P3
        app_p3 = execute_traverse_relationship(
            get_relationship("approved_faculty"),
            source_ids=[str(self.p3.id)],
            direction="forward",
        )
        self.assertEqual({r["id"] for r in app_p3.rows}, {str(self.fac_b.id)})

        # 3. raw_matched_faculty finds unlinked Alice on P3 tagged separately (NEVER promoted to approved)
        raw_p3 = execute_traverse_relationship(
            get_relationship("raw_matched_faculty"),
            source_ids=[str(self.p3.id)],
            direction="forward",
        )
        alice_raw = [r for r in raw_p3.rows if r["id"] == str(self.fac_a.id)]
        self.assertEqual(len(alice_raw), 1)
        self.assertEqual(alice_raw[0]["match_kind"], "raw_name_match")
        self.assertFalse(alice_raw[0]["is_approved"])

        # 4. faculty_department
        fdept = execute_traverse_relationship(
            get_relationship("faculty_department"),
            source_ids=[str(self.fac_a.id)],
            direction="forward",
        )
        self.assertEqual(fdept.rows[0]["Department.code"], "CE")

        # 5. coauthored_with (DDU only, depth 1 direct vs depth 2 co-author-of-co-author)
        co1 = execute_traverse_relationship(
            get_relationship("coauthored_with"),
            source_ids=[str(self.fac_a.id)],
            direction="symmetric",
            depth=1,
        )
        self.assertEqual({r["id"] for r in co1.rows}, {str(self.fac_b.id)})
        self.assertEqual(co1.rows[0]["hop_distance"], 1)
        self.assertEqual(co1.rows[0]["approved_count"], 1)  # P1 only
        self.assertEqual(co1.rows[0]["raw_count"], 2)       # P1 + unlinked P3

        co2 = execute_traverse_relationship(
            get_relationship("coauthored_with"),
            source_ids=[str(self.fac_a.id)],
            direction="symmetric",
            depth=2,
        )
        by_id = {r["id"]: r for r in co2.rows}
        self.assertIn(str(self.fac_c.id), by_id)
        self.assertEqual(by_id[str(self.fac_c.id)]["hop_distance"], 2)
        self.assertNotIn(str(self.fac_a.id), by_id)  # no self-loop!

        # 6. coauthored_with_listed: excludes own unlinked slot on P3, keeps external approved_count=0, keeps ambiguous "A. Patel" separate
        col = execute_traverse_relationship(
            get_relationship("coauthored_with_listed"),
            source_ids=[str(self.fac_a.id)],
            direction="forward",
            depth=1,
        )
        self.assertFalse(any("alice" in r["PublicationAuthor.author_name"].lower() for r in col.rows))
        ext_priya = [r for r in col.rows if r["PublicationAuthor.author_name"] == "Priya External"]
        self.assertEqual(len(ext_priya), 1)
        self.assertEqual(ext_priya[0]["author_type"], "EXTERNAL_AUTHOR")
        self.assertEqual(ext_priya[0]["approved_count"], 0)

        col_bob = execute_traverse_relationship(
            get_relationship("coauthored_with_listed"),
            source_ids=[str(self.fac_b.id)],
            direction="forward",
            depth=1,
        )
        a_patel_rows = [r for r in col_bob.rows if r["PublicationAuthor.author_name"] == "A. Patel"]
        self.assertEqual(len(a_patel_rows), 2)  # NOT silently merged across P2 & P3!
        self.assertTrue(all(r["is_ambiguous_external"] for r in a_patel_rows))

    def test_group_rank_aggregate_compare_compute_sort_limit_project_distinct_having_explain(self):
        # GROUP with include_zero_entities=True on FacultyProfile.id
        obs_g = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="FacultyProfile"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["FacultyProfile.id"], include_zero_entities=True),
        ])))
        self.assertEqual(obs_g.status, ObservationStatus.OK)
        self.assertEqual(len(obs_g.final_result.rows), 4)
        self.assertTrue(all("count" in r for r in obs_g.final_result.rows))

        # RANK descending with genuine ties (1, 1, 3) & include_ties=True
        obs_r = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="publication_year", requested_k=2, include_ties=True, descending=True, secondary_sort="title"),
        ])))
        ranks = [(r["Publication.publication_year"], r["rank"]) for r in obs_r.final_result.rows]
        self.assertEqual(ranks, [(2026, 1), (2024, 2), (2024, 2)])  # actual_count=3 > requested_k=2!
        self.assertEqual(obs_r.final_result.provenance.requested_count, 2)
        self.assertEqual(obs_r.final_result.provenance.actual_count, 3)

        # RANK ascending
        obs_asc = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "rank", ["n1"], "RankedResult", ranking_basis="publication_year", requested_k=1, descending=False),
        ])))
        self.assertEqual(obs_asc.final_result.rows[0]["Publication.publication_year"], 2022)

        # COMPUTE division by zero -> value=None, PARTIAL_DATA (never inf/NaN/0)
        obs_div0 = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", value=1999),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n4", "aggregate", ["n2"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n5", "compute", ["n3", "n4"], "ScalarResult", derived_op="division", left_ref="n3.count", right_ref="n4.count", metric_unit="RATIO"),
        ])))
        self.assertEqual(obs_div0.status, ObservationStatus.PARTIAL_DATA)
        self.assertIsNone(obs_div0.final_result.scalar_value)
        self.assertTrue(any("zero" in n.lower() for n in obs_div0.final_result.provenance.notes))

        # COMPARE difference
        obs_cmp = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="venue_type", predicate_op="eq", value="JOURNAL"),
            _n("n3", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n4", "aggregate", ["n2"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            _n("n5", "compare", ["n3", "n4"], "ComparisonResult", comparison_mode="difference"),
        ])))
        self.assertEqual(obs_cmp.status, ObservationStatus.OK)
        self.assertEqual(obs_cmp.final_result.scalar_value, 2)  # 4 total - 2 journals

        # PROJECT -> DISTINCT -> SORT -> LIMIT -> EXPLAIN_RESULT
        obs_pipe = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "project", ["n1"], "RecordSet", fields=["title", "venue_type"]),
            _n("n3", "distinct", ["n2"], "RecordSet", fields=["venue_type"]),
            _n("n4", "sort", ["n3"], "RecordSet", field="venue_type", descending=False),
            _n("n5", "limit", ["n4"], "RecordSet", limit=1),
            _n("n6", "explain_result", ["n5"], "RecordSet", explain_target="visibility"),
        ])))
        self.assertEqual(obs_pipe.status, ObservationStatus.OK)
        self.assertEqual(obs_pipe.final_result.rows[0]["explain_target"], "visibility")

        # GROUP -> HAVING -> AGGREGATE (retains per-group rows)
        obs_gha = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "group", ["n1"], "GroupedResult", group_by=["publication_year"]),
            _n("n3", "having", ["n2"], "GroupedResult", field="count", predicate_op="gte", value=2),
            _n("n4", "aggregate", ["n3"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
        ])))
        self.assertEqual(obs_gha.status, ObservationStatus.OK)
        self.assertEqual(len(obs_gha.final_result.rows), 1)
        self.assertEqual(obs_gha.final_result.rows[0]["publication_year"], 2024)

        # SET_OPERATION on EntitySet (union / intersection / difference)
        obs_set = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", value=2024),
            _n("n3", "set_operation", ["n1", "n2"], "RecordSet", set_op="difference"),
        ])))
        self.assertEqual(len(obs_set.final_result.rows), 2)

        # DURATION_YEARS aggregate without fn/field fails closed cleanly
        obs_dur = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "aggregate", ["n1"], "AggregateResult", metric_unit="DURATION_YEARS"),
        ])))
        self.assertEqual(obs_dur.status, ObservationStatus.FAILED)

    def test_is_null_vs_is_blank_strictly_distinct(self):
        # venue_name: P1="   " (blank, not null), P2=None, P3=None, P4=None
        obs_null = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="venue_name", predicate_op="is_null"),
        ])))
        self.assertEqual(obs_null.final_result.total_count, 3)

        obs_blank = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="venue_name", predicate_op="is_blank"),
        ])))
        self.assertEqual(obs_blank.final_result.total_count, 4)

        # keywords JSON list: P2=[] (blank)
        obs_kw = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="keywords", predicate_op="is_blank"),
        ])))
        self.assertEqual({r["id"] for r in obs_kw.final_result.rows}, {str(self.p2.id)})

    def test_relative_date_math_and_partial_date_completeness(self):
        # Feb 29 leap-year clamping
        r = resolve_relative_date_range(
            RelativeDateWindow(amount=1, unit=RelativeDateUnit.YEARS, direction="past"),
            field_type=FieldDataType.DATE,
            today=date(2024, 2, 29),
        )
        self.assertEqual(r.start, date(2023, 2, 28))
        self.assertEqual(r.end, date(2024, 2, 29))

        # current_calendar_year for year integer and date
        ry = resolve_relative_date_range(
            RelativeDateWindow(amount=1, unit=RelativeDateUnit.YEARS, direction="current_calendar_year"),
            field_type=FieldDataType.INTEGER,
            granularity="year",
            today=date(2026, 12, 29),
        )
        self.assertEqual((ry.start, ry.end), (2026, 2026))
        with self.assertRaises(RuntimeContractError):
            resolve_relative_date_range(
                RelativeDateWindow(amount=1, unit=RelativeDateUnit.MONTHS, direction="current_calendar_year"),
                field_type=FieldDataType.DATE,
                today=date(2026, 12, 29),
            )

        # rolling 5 years in 2026 -> 2022..2026
        r5 = resolve_relative_date_range(
            RelativeDateWindow(amount=5, unit=RelativeDateUnit.YEARS, direction="past"),
            field_type=FieldDataType.INTEGER,
            granularity="year",
            today=date(2026, 12, 29),
        )
        self.assertEqual((r5.start, r5.end), (2022, 2026))

        # Operator mapping check
        self.assertIsNotNone(build_relative_date_q("publication_year", "neq", r5))

        # Partial publication_date completeness evaluated AFTER non-date filters and BEFORE date predicate
        ctx = ExecutionContext(reference_date=date(2026, 12, 29))
        obs_partial = execute_plan(
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "filter", ["n1"], "RecordSet", field="venue_type", predicate_op="eq", value="CONFERENCE"),
                _n("n3", "filter", ["n2"], "RecordSet", field="publication_date", predicate_op="gte", relative_amount=5, relative_unit="years", relative_direction="past"),
            ])),
            context=ctx,
        )
        self.assertEqual(obs_partial.status, ObservationStatus.PARTIAL_DATA)
        # Only 2 CONFERENCE pubs (P2, P4), both missing publication_date -> 0/2
        self.assertEqual(obs_partial.final_result.completeness["publication_date"], {"available": 0, "total": 2, "missing": 2})

    def test_standalone_topic_frequencies(self):
        kw_freq = compute_topic_frequencies(source="keywords")
        self.assertEqual(kw_freq["total_records"], 4)
        self.assertEqual(kw_freq["records_missing_topics"], 1)  # P2=[]
        kw_map = {it["topic"]: it["count"] for it in kw_freq["items"]}
        self.assertEqual(kw_map["nlp"], 1)  # deduplicated within P1!
        self.assertEqual(kw_map["deep learning"], 2)  # P3 + P4

        int_freq = compute_topic_frequencies(source="research_interests")
        self.assertEqual(int_freq["total_records"], 4)
        self.assertEqual(int_freq["records_missing_topics"], 2)  # Carol + Zero
        int_map = {it["topic"]: it["count"] for it in int_freq["items"]}
        self.assertEqual(int_map["nlp"], 1)  # deduplicated within Alice!
        self.assertEqual(int_map["machine learning"], 2)  # Alice + Bob
