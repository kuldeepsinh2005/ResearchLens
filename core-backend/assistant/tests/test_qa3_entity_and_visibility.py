"""PostgreSQL integration tests for QA-3 entity resolution, visibility, and security."""

from django.contrib.auth import get_user_model
from django.test import TestCase

from assistant.compiler import compile_plan
from assistant.entity_resolver import bind_resolution_result, resolve_entity
from assistant.executor import execute_plan
from assistant.runtime_types import RuntimeContractError
from assistant.types import CallerScope, ObservationStatus, ResolutionOutcome
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor

User = get_user_model()


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "qa3_ent",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


class TestQA3EntityResolutionAndVisibility(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_ec = Department.objects.create(code="EC", name="Electronics Engineering", is_active=True)
        cls.dept_off = Department.objects.create(code="OLD", name="Archived Department", is_active=False)

        def _make_fac(email, name, dept, *, fac_active=True, user_active=True, **kw):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=user_active)
            return FacultyProfile.objects.create(
                user=u,
                department=dept,
                full_name=name,
                designation=kw.pop("designation", "Assistant Professor"),
                institutional_email=email,
                is_active=fac_active,
                **kw,
            )

        cls.fac_alice = _make_fac(
            "alice@ddu.ac.in", "Dr. Alice K. Patel", cls.dept_ce,
            orcid="0000-0002-1825-0097", scholar_id="SCH_ALICE",
            research_interests="natural language processing, machine learning",
        )
        cls.fac_bob = _make_fac(
            "bob@ddu.ac.in", "Prof. Bob Patel", cls.dept_ec,
            research_interests="convolutional neural network",
        )
        cls.fac_charlie = _make_fac(
            "charlie@ddu.ac.in", "Dr. Rajeshwar Kulkarni", cls.dept_ce,
        )
        cls.fac_inactive = _make_fac("inact@ddu.ac.in", "Dr. Inactive Person", cls.dept_ce, fac_active=False)
        cls.fac_user_off = _make_fac("useroff@ddu.ac.in", "Dr. Disabled User", cls.dept_ce, user_active=False)
        cls.fac_dept_off = _make_fac("deptoff@ddu.ac.in", "Dr. Archived Dept Fac", cls.dept_off)

        # Public publication with approved Alice + external author
        cls.pub_public = Publication.objects.create(
            title="Transformers for Gujarati Morphology",
            publication_year=2025,
            doi="10.1000/gujarati.2025",
            venue_name="Journal of AI",
            venue_type="JOURNAL",
        )
        PublicationAuthor.objects.create(
            publication=cls.pub_public, faculty=cls.fac_alice, author_name="Alice K. Patel",
            author_position=1, approval_status=ApprovalStatus.APPROVED, is_removed=False,
            unclaimed_faculty_ids=[str(cls.fac_bob.id)],
        )
        cls.ext_author = PublicationAuthor.objects.create(
            publication=cls.pub_public, faculty=None, author_name="Priya External",
            author_position=2, approval_status=None, is_removed=False,
        )

        # Non-public publications (PENDING, REJECTED, removed, inactive faculty)
        cls.pub_pending = Publication.objects.create(title="Pending Draft Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=cls.pub_pending, faculty=cls.fac_bob, author_name="Bob Patel",
            author_position=1, approval_status=ApprovalStatus.PENDING, is_removed=False,
        )
        cls.pub_rejected = Publication.objects.create(title="Rejected Draft Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=cls.pub_rejected, faculty=cls.fac_bob, author_name="Bob Patel",
            author_position=1, approval_status=ApprovalStatus.REJECTED, is_removed=False,
        )
        cls.pub_removed = Publication.objects.create(title="Removed Draft Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=cls.pub_removed, faculty=cls.fac_bob, author_name="Bob Patel",
            author_position=1, approval_status=ApprovalStatus.APPROVED, is_removed=True,
        )
        cls.pub_inact_fac = Publication.objects.create(title="Inactive Fac Only Paper", publication_year=2025)
        PublicationAuthor.objects.create(
            publication=cls.pub_inact_fac, faculty=cls.fac_inactive, author_name="Inactive Person",
            author_position=1, approval_status=ApprovalStatus.APPROVED, is_removed=False,
        )

    def test_all_six_resolution_outcomes_and_honorific_stripping(self):
        # 1. EXACT (UUID, exact ORCID, exact DOI)
        r_uuid = resolve_entity("FacultyProfile", str(self.fac_alice.id))
        self.assertEqual(r_uuid.outcome, ResolutionOutcome.EXACT)
        self.assertEqual(r_uuid.resolved_id, str(self.fac_alice.id))

        r_orcid = resolve_entity("FacultyProfile", "0000-0002-1825-0097")
        self.assertEqual(r_orcid.outcome, ResolutionOutcome.EXACT)
        self.assertEqual(r_orcid.resolved_id, str(self.fac_alice.id))

        r_doi = resolve_entity("Publication", "https://doi.org/10.1000/gujarati.2025")
        self.assertEqual(r_doi.outcome, ResolutionOutcome.EXACT)
        self.assertEqual(r_doi.resolved_id, str(self.pub_public.id))

        # 2. NORMALIZED (honorific + conversational suffix stripped)
        r_norm = resolve_entity("FacultyProfile", "Alice K. Patel Ma'am")
        self.assertEqual(r_norm.outcome, ResolutionOutcome.NORMALIZED)
        self.assertEqual(r_norm.resolved_id, str(self.fac_alice.id))

        # 3. HIGH_CONFIDENCE (omitted middle initial, clear margin)
        r_hc = resolve_entity("FacultyProfile", "Alice Patel Sir")
        self.assertEqual(r_hc.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertEqual(r_hc.resolved_id, str(self.fac_alice.id))

        # 4. AMBIGUOUS (shared surname "Patel" -> never silently resolved)
        r_amb = resolve_entity("FacultyProfile", "Patel")
        self.assertEqual(r_amb.outcome, ResolutionOutcome.AMBIGUOUS)
        self.assertIsNone(r_amb.resolved_id)
        self.assertGreaterEqual(len(r_amb.candidates), 2)

        # 5. SUGGESTED (typo candidate -> never silently selected)
        r_sug = resolve_entity("FacultyProfile", "Rajeshwr Kulkarn")
        self.assertEqual(r_sug.outcome, ResolutionOutcome.SUGGESTED)
        self.assertIsNone(r_sug.resolved_id)
        self.assertGreaterEqual(len(r_sug.candidates), 1)

        # 6. NOT_FOUND
        r_nf = resolve_entity("FacultyProfile", "Zzz Completely Unknown")
        self.assertEqual(r_nf.outcome, ResolutionOutcome.NOT_FOUND)
        self.assertIsNone(r_nf.resolved_id)

        # Trusted binding refuses unresolved outcomes
        binding = bind_resolution_result(r_norm, caller_scope=CallerScope(mode="PUBLIC"))
        self.assertEqual(binding.resolved_id, str(self.fac_alice.id))
        with self.assertRaises(RuntimeContractError):
            bind_resolution_result(r_amb, caller_scope=CallerScope(mode="PUBLIC"))
        with self.assertRaises(RuntimeContractError):
            bind_resolution_result(r_sug, caller_scope=CallerScope(mode="PUBLIC"))

    def test_visibility_and_no_sensitive_field_leakage(self):
        # SCAN FacultyProfile excludes inactive profile, inactive user, inactive dept
        obs_f = execute_plan(compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="FacultyProfile")])))
        self.assertEqual(obs_f.status, ObservationStatus.OK)
        fids = {r["id"] for r in obs_f.final_result.rows}
        self.assertEqual(fids, {str(self.fac_alice.id), str(self.fac_bob.id), str(self.fac_charlie.id)})
        # No email leaked
        serialized = str(obs_f.to_dict())
        self.assertNotIn("alice@ddu.ac.in", serialized)
        self.assertNotIn("institutional_email", serialized)

        # SCAN Publication excludes PENDING, REJECTED, removed, inactive-faculty-only
        obs_p = execute_plan(compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="Publication")])))
        pids = {r["id"] for r in obs_p.final_result.rows}
        self.assertEqual(pids, {str(self.pub_public.id)})

        # SCAN PublicationAuthor keeps external listed author on public pub and NEVER leaks unclaimed_faculty_ids
        obs_a = execute_plan(compile_plan(_plan([_n("n1", "scan", [], "EntitySet", entity="PublicationAuthor")])))
        aids = {r["id"] for r in obs_a.final_result.rows}
        self.assertIn(str(self.ext_author.id), aids)
        self.assertNotIn("unclaimed_faculty_ids", str(obs_a.to_dict()))
        self.assertNotIn("approval_status", str(obs_a.to_dict()))

        # Inactive faculty cannot be resolved publicly
        self.assertEqual(resolve_entity("FacultyProfile", str(self.fac_inactive.id)).outcome, ResolutionOutcome.NOT_FOUND)
        self.assertEqual(resolve_entity("FacultyProfile", str(self.fac_user_off.id)).outcome, ResolutionOutcome.NOT_FOUND)
        self.assertEqual(resolve_entity("FacultyProfile", str(self.fac_dept_off.id)).outcome, ResolutionOutcome.NOT_FOUND)

    def test_get_details_on_unresolved_resolution_result(self):
        # AMBIGUOUS -> ObservationStatus.AMBIGUOUS, safe candidates, never selects #1
        obs_amb = execute_plan(compile_plan(_plan([
            _n("n1", "resolve_entity", [], "ResolutionResult", entity="FacultyProfile", query="Patel"),
            _n("n2", "get_details", ["n1"], "RecordSet", limit=5),
        ])))
        self.assertEqual(obs_amb.status, ObservationStatus.AMBIGUOUS)
        self.assertGreaterEqual(len(obs_amb.final_result.rows), 2)
        self.assertIn("never_auto_selected_candidate_1", obs_amb.final_result.provenance.notes)

        # NOT_FOUND -> EMPTY
        obs_nf = execute_plan(compile_plan(_plan([
            _n("n1", "resolve_entity", [], "ResolutionResult", entity="FacultyProfile", query="Nobody Here"),
            _n("n2", "get_details", ["n1"], "RecordSet"),
        ])))
        self.assertEqual(obs_nf.status, ObservationStatus.EMPTY)
        self.assertEqual(obs_nf.final_result.rows, [])
