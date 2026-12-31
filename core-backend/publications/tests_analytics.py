"""Focused tests for Publication Analytics v1 endpoints, counting rules, and CSV export."""

import csv
import io
import uuid
from datetime import date

from django.contrib.auth import get_user_model
from django.test import TestCase
from rest_framework.test import APIClient

from accounts.models import UserRole
from departments.models import Department
from faculty.models import FacultyProfile

from .models import ApprovalStatus, Publication, PublicationAuthor, VenueType

User = get_user_model()

SUMMARY_URL = "/api/v1/publications/analytics/"
DRILLDOWN_URL = "/api/v1/publications/analytics/publications/"
EXPORT_URL = "/api/v1/publications/analytics/export/"


class PublicationAnalyticsTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering")
        cls.dept_it = Department.objects.create(code="IT", name="Information Technology")
        cls.dept_inactive = Department.objects.create(
            code="OLD", name="Inactive Department", is_active=False
        )

        # Active users & faculty profiles
        cls.user_super = User.objects.create_user(
            email="super@ddu.ac.in", password="Password123!", role=UserRole.SUPER_ADMIN
        )
        cls.user_dept_admin_ce = User.objects.create_user(
            email="admin.ce@ddu.ac.in",
            password="Password123!",
            role=UserRole.DEPT_ADMIN,
            department=cls.dept_ce,
        )

        cls.user_alice = User.objects.create_user(
            email="alice.private@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        cls.fac_alice = FacultyProfile.objects.create(
            user=cls.user_alice,
            department=cls.dept_ce,
            full_name="Dr. Alice Patel",
            designation="Professor",
            research_interests="Machine Learning, NLP",
            institutional_email="alice.private@ddu.ac.in",
        )

        cls.user_bob = User.objects.create_user(
            email="bob.private@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        cls.fac_bob = FacultyProfile.objects.create(
            user=cls.user_bob,
            department=cls.dept_it,
            full_name="Dr. Bob Shah",
            designation="Associate Professor",
            research_interests=None,  # Missing research interests
            institutional_email="bob.private@ddu.ac.in",
        )

        cls.user_carol = User.objects.create_user(
            email="carol.private@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        cls.fac_carol = FacultyProfile.objects.create(
            user=cls.user_carol,
            department=cls.dept_ce,
            full_name="Dr. Carol Desai",
            designation="Assistant Professor",
            research_interests="   ",  # Blank whitespace only -> missing
            institutional_email="carol.private@ddu.ac.in",
        )

        # Inactive faculty (excluded everywhere)
        cls.user_inactive_fac = User.objects.create_user(
            email="former@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        cls.fac_inactive = FacultyProfile.objects.create(
            user=cls.user_inactive_fac,
            department=cls.dept_ce,
            full_name="Dr. Former Member",
            designation="Professor",
            research_interests="Legacy Systems",
            is_active=False,
        )

        # Faculty with inactive user account (excluded everywhere)
        cls.user_deactivated = User.objects.create_user(
            email="deactivated@ddu.ac.in",
            password="Password123!",
            role=UserRole.FACULTY,
            is_active=False,
        )
        cls.fac_user_deactivated = FacultyProfile.objects.create(
            user=cls.user_deactivated,
            department=cls.dept_ce,
            full_name="Dr. Deactivated User",
            designation="Professor",
            research_interests="Security",
        )

        # Faculty in inactive department (excluded everywhere)
        cls.user_old_dept = User.objects.create_user(
            email="olddept@ddu.ac.in", password="Password123!", role=UserRole.FACULTY
        )
        cls.fac_old_dept = FacultyProfile.objects.create(
            user=cls.user_old_dept,
            department=cls.dept_inactive,
            full_name="Dr. Old Dept",
            designation="Professor",
            research_interests="Circuits",
        )

        # P1: Cross-department co-authored JOURNAL (2024), with DOI, date, abstract, venue_name
        cls.pub_cross = Publication.objects.create(
            title="Cross-Department Neural Search",
            doi="10.1000/cross.2024.1",
            publication_year=2024,
            publication_date=date(2024, 5, 10),
            venue_name="IEEE Access",
            venue_type=VenueType.JOURNAL,
            abstract="A detailed study of neural retrieval.",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_cross,
            faculty=cls.fac_alice,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_cross,
            faculty=cls.fac_bob,
            author_name="Bob Shah",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_cross,
            faculty=None,
            author_name="External Coauthor",
            author_position=3,
            approval_status=None,
        )

        # P2: CE solo CONFERENCE (2025), no DOI, no date, no abstract, has venue_name
        cls.pub_ce_2025 = Publication.objects.create(
            title="Distributed Graph Systems",
            doi=None,
            publication_year=2025,
            publication_date=None,
            venue_name="ACM SIGMOD",
            venue_type=VenueType.CONFERENCE,
            abstract="",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_ce_2025,
            faculty=cls.fac_alice,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )

        # P3: IT solo, null venue_type (UNSPECIFIED), missing year (0), formula-injection title & venue
        cls.pub_formula = Publication.objects.create(
            title="  =CMD|' /C calc'!A0",
            doi="10.1000/it.formula",
            publication_year=0,
            publication_date=None,
            venue_name="+Malicious Venue",
            venue_type=None,
            abstract="Edge metadata case.",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_formula,
            faculty=cls.fac_bob,
            author_name="@Bob Shah",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )

        # P4: Same-dept co-authored (Alice + Carol), BOOK_CHAPTER (2024)
        cls.pub_same_dept = Publication.objects.create(
            title="Foundations of Cloud Computing",
            doi="10.1000/ce.book.2024",
            publication_year=2024,
            publication_date=date(2024, 1, 20),
            venue_name="",
            venue_type=VenueType.BOOK_CHAPTER,
            abstract="Cloud architecture chapter.",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_same_dept,
            faculty=cls.fac_alice,
            author_name="Alice Patel",
            author_position=1,
            approval_status=ApprovalStatus.APPROVED,
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_same_dept,
            faculty=cls.fac_carol,
            author_name="Carol Desai",
            author_position=2,
            approval_status=ApprovalStatus.APPROVED,
        )

        # Excluded publications: PENDING, REJECTED, REMOVED, inactive faculty/user/dept
        for idx, (fac, status, removed) in enumerate(
            [
                (cls.fac_alice, ApprovalStatus.PENDING, False),
                (cls.fac_alice, ApprovalStatus.REJECTED, False),
                (cls.fac_alice, ApprovalStatus.APPROVED, True),
                (cls.fac_inactive, ApprovalStatus.APPROVED, False),
                (cls.fac_user_deactivated, ApprovalStatus.APPROVED, False),
                (cls.fac_old_dept, ApprovalStatus.APPROVED, False),
            ],
            start=1,
        ):
            p = Publication.objects.create(
                title=f"Excluded Paper {idx}",
                doi=f"10.1000/excluded.{idx}",
                publication_year=2025,
                venue_type=VenueType.PATENT,
            )
            PublicationAuthor.objects.create(
                publication=p,
                faculty=fac,
                author_name=fac.full_name,
                author_position=1,
                approval_status=status,
                is_removed=removed,
            )

    def _client_for(self, user=None) -> APIClient:
        client = APIClient()
        if user is not None:
            client.force_authenticate(user=user)
        return client

    def test_anonymous_access_denied_for_all_three_endpoints(self):
        client = self._client_for(None)
        for url in (SUMMARY_URL, DRILLDOWN_URL, f"{EXPORT_URL}?table=year"):
            res = client.get(url)
            self.assertIn(res.status_code, (401, 403), msg=f"Expected denial for {url}")

    def test_inactive_user_denied(self):
        client = self._client_for(self.user_deactivated)
        for url in (SUMMARY_URL, DRILLDOWN_URL, f"{EXPORT_URL}?table=faculty"):
            res = client.get(url)
            self.assertIn(res.status_code, (401, 403))

    def test_all_authenticated_roles_have_cross_department_access(self):
        for user in (self.user_alice, self.user_dept_admin_ce, self.user_super):
            client = self._client_for(user)
            res = client.get(SUMMARY_URL)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertEqual(data["kpis"]["total_publications"], 4)
            dept_codes = {row["department_code"] for row in data["tables"]["department"]}
            self.assertEqual(dept_codes, {"CE", "IT"})

            drill = client.get(DRILLDOWN_URL)
            self.assertEqual(drill.status_code, 200)
            self.assertEqual(drill.json()["count"], 4)

            exp = client.get(f"{EXPORT_URL}?table=department")
            self.assertEqual(exp.status_code, 200)

    def test_counting_rules_coauthorship_cross_dept_and_visibility(self):
        client = self._client_for(self.user_alice)
        data = client.get(SUMMARY_URL).json()

        # 4 distinct qualifying publications (all 6 excluded papers omitted)
        kpis = data["kpis"]
        self.assertEqual(kpis["total_publications"], 4)
        self.assertEqual(kpis["active_publishing_faculty"], 3)
        self.assertAlmostEqual(kpis["papers_per_active_faculty"], round(4 / 3, 2))
        self.assertEqual(kpis["doi_count"], 3)
        self.assertEqual(kpis["doi_percentage"], 75.0)

        # Missing year (pub_formula has publication_year=0)
        self.assertEqual(data["missing_year_count"], 1)
        year_labels = [row["label"] for row in data["charts"]["year_series"]]
        self.assertEqual(year_labels, ["2024", "2025", "Unspecified"])
        self.assertEqual(data["tables"]["year"][0]["label"], "2025")
        self.assertEqual(data["tables"]["year"][-1]["label"], "Unspecified")

        # Unspecified venue_type surfaced because pub_formula has venue_type=None
        self.assertTrue(data["include_unspecified_venue"])
        donut = {row["venue_type"]: row["count"] for row in data["charts"]["publication_types"]}
        self.assertEqual(donut["JOURNAL"], 1)
        self.assertEqual(donut["CONFERENCE"], 1)
        self.assertEqual(donut["BOOK_CHAPTER"], 1)
        self.assertEqual(donut["PATENT"], 0)
        self.assertEqual(donut["OTHER"], 0)
        self.assertEqual(donut["UNSPECIFIED"], 1)

        # Cross-dept paper counts once in CE and once in IT; faculty credits sum > unique total
        depts = {row["department_code"]: row for row in data["tables"]["department"]}
        self.assertEqual(depts["CE"]["total"], 3)  # P1, P2, P4
        self.assertEqual(depts["IT"]["total"], 2)  # P1, P3
        self.assertEqual(depts["CE"]["venue_breakdown"]["JOURNAL"], 1)
        self.assertEqual(depts["IT"]["venue_breakdown"]["JOURNAL"], 1)
        self.assertEqual(depts["IT"]["venue_breakdown"]["UNSPECIFIED"], 1)

        facs = {row["full_name"]: row for row in data["tables"]["faculty"]}
        self.assertEqual(facs["Dr. Alice Patel"]["total"], 3)  # P1, P2, P4
        self.assertEqual(facs["Dr. Bob Shah"]["total"], 2)     # P1, P3
        self.assertEqual(facs["Dr. Carol Desai"]["total"], 1)  # P4
        self.assertEqual(sum(r["total"] for r in data["tables"]["faculty"]), 6)

        # Consistent venue_type breakdown sums across year rows match donut totals
        for v_key in donut:
            year_sum = sum(r["venue_breakdown"][v_key] for r in data["tables"]["year"])
            self.assertEqual(year_sum, donut[v_key])

    def test_metadata_completeness_values(self):
        client = self._client_for(self.user_super)
        data = client.get(SUMMARY_URL).json()
        comp = {item["field"]: item for item in data["metadata_completeness"]}

        self.assertEqual(comp["doi"]["available"], 3)
        self.assertEqual(comp["doi"]["missing"], 1)
        self.assertEqual(comp["doi"]["percentage"], 75.0)

        self.assertEqual(comp["publication_year"]["available"], 3)
        self.assertEqual(comp["publication_year"]["missing"], 1)

        self.assertEqual(comp["publication_date"]["available"], 2)
        self.assertEqual(comp["publication_date"]["missing"], 2)

        self.assertEqual(comp["abstract"]["available"], 3)
        self.assertEqual(comp["abstract"]["missing"], 1)

        self.assertEqual(comp["venue_name"]["available"], 3)
        self.assertEqual(comp["venue_name"]["missing"], 1)

        # Only 3 active, publicly visible faculty (Alice has interests; Bob=None; Carol=whitespace)
        self.assertEqual(comp["faculty_research_interests"]["total"], 3)
        self.assertEqual(comp["faculty_research_interests"]["available"], 1)
        self.assertEqual(comp["faculty_research_interests"]["missing"], 2)

    def test_filters_combine_and_reject_invalid_inputs(self):
        client = self._client_for(self.user_alice)

        # Year range filter excludes missing-year 0 and 2025
        res_yr = client.get(f"{SUMMARY_URL}?year_from=2024&year_to=2024").json()
        self.assertEqual(res_yr["kpis"]["total_publications"], 2)
        self.assertEqual(res_yr["missing_year_count"], 0)
        self.assertFalse(res_yr["include_unspecified_venue"])

        # Department + matching faculty + venue_type
        res_combo = client.get(
            f"{SUMMARY_URL}?department={self.dept_ce.id}&faculty={self.fac_alice.id}&venue_type=JOURNAL"
        ).json()
        self.assertEqual(res_combo["kpis"]["total_publications"], 1)
        self.assertEqual(res_combo["kpis"]["active_publishing_faculty"], 1)
        self.assertEqual(
            [r["department_code"] for r in res_combo["tables"]["department"]], ["CE"]
        )

        # Valid department CE + valid faculty Bob (IT) -> normal AND -> 0 results, no division by zero
        res_empty = client.get(
            f"{SUMMARY_URL}?department={self.dept_ce.id}&faculty={self.fac_bob.id}"
        ).json()
        self.assertEqual(res_empty["kpis"]["total_publications"], 0)
        self.assertEqual(res_empty["kpis"]["active_publishing_faculty"], 0)
        self.assertEqual(res_empty["kpis"]["papers_per_active_faculty"], 0.0)
        self.assertEqual(res_empty["kpis"]["doi_percentage"], 0.0)

        # Invalid filters return HTTP 400
        self.assertEqual(client.get(f"{SUMMARY_URL}?year_from=2025&year_to=2024").status_code, 400)
        self.assertEqual(client.get(f"{SUMMARY_URL}?department=not-a-uuid").status_code, 400)
        self.assertEqual(client.get(f"{SUMMARY_URL}?department={uuid.uuid4()}").status_code, 400)
        self.assertEqual(client.get(f"{SUMMARY_URL}?faculty=bad").status_code, 400)
        self.assertEqual(client.get(f"{SUMMARY_URL}?faculty={uuid.uuid4()}").status_code, 400)
        self.assertEqual(client.get(f"{SUMMARY_URL}?venue_type=INVALID").status_code, 400)

    def test_drilldown_search_pagination_and_no_private_data(self):
        client = self._client_for(self.user_dept_admin_ce)
        page1 = client.get(f"{DRILLDOWN_URL}?page_size=2&page=1")
        self.assertEqual(page1.status_code, 200)
        body1 = page1.json()
        self.assertEqual(body1["count"], 4)
        self.assertEqual(len(body1["results"]), 2)
        self.assertIsNotNone(body1["next"])

        page2 = client.get(f"{DRILLDOWN_URL}?page_size=2&page=2").json()
        self.assertEqual(len(page2["results"]), 2)
        ids_1 = {r["id"] for r in body1["results"]}
        ids_2 = {r["id"] for r in page2["results"]}
        self.assertEqual(ids_1 & ids_2, set())

        # Search works
        search = client.get(f"{DRILLDOWN_URL}?q=Distributed").json()
        self.assertEqual(search["count"], 1)
        self.assertEqual(search["results"][0]["title"], "Distributed Graph Systems")

        # No private emails exposed anywhere in summary, drill-down, or filter options
        summary_text = client.get(SUMMARY_URL).content.decode("utf-8")
        drill_text = page1.content.decode("utf-8")
        for private_email in (
            "alice.private@ddu.ac.in",
            "bob.private@ddu.ac.in",
            "carol.private@ddu.ac.in",
        ):
            self.assertNotIn(private_email, summary_text)
            self.assertNotIn(private_email, drill_text)

    def test_csv_exports_utf8_bom_filters_full_dataset_and_formula_injection(self):
        client = self._client_for(self.user_alice)

        # Invalid export table -> 400
        self.assertEqual(client.get(f"{EXPORT_URL}?table=unknown").status_code, 400)

        # Publications CSV: full filtered dataset (even with page_size=1 in query string), UTF-8 BOM, formula guard
        res = client.get(f"{EXPORT_URL}?table=publications&page_size=1")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res["Content-Type"].startswith("text/csv"))
        self.assertIn("researchlens-analytics-publications.csv", res["Content-Disposition"])
        self.assertTrue(res.content.startswith(b"\xef\xbb\xbf"))

        decoded = res.content.decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(decoded)))
        self.assertEqual(len(rows), 5)  # header + all 4 qualifying publications

        # Ensure private emails are not in CSV
        self.assertNotIn("alice.private@ddu.ac.in", decoded)
        self.assertNotIn("bob.private@ddu.ac.in", decoded)

        # Check formula injection protection (leading whitespace, +, @)
        formula_row = next(r for r in rows[1:] if "CMD" in r[0])
        self.assertTrue(formula_row[0].startswith("'  =CMD"))
        self.assertTrue(formula_row[2].startswith("'+Malicious"))
        self.assertTrue(formula_row[5].startswith("'@Bob"))

        # Filtered export for year=2024..2024
        for table_name in ("year", "department", "faculty", "publications"):
            r = client.get(f"{EXPORT_URL}?table={table_name}&year_from=2024&year_to=2024")
            self.assertEqual(r.status_code, 200)
            self.assertIn(f"researchlens-analytics-{table_name}.csv", r["Content-Disposition"])
            parsed = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
            self.assertGreaterEqual(len(parsed), 2)
            if table_name == "publications":
                self.assertEqual(len(parsed), 3)  # header + 2 papers from 2024

    def test_summary_endpoint_uses_bounded_query_count(self):
        client = self._client_for(self.user_alice)
        # Exactly 8 bounded analytics/filter queries (force_authenticate skips user lookup; constant w.r.t. data size)
        with self.assertNumQueries(8):
            res = client.get(SUMMARY_URL)
            self.assertEqual(res.status_code, 200)
