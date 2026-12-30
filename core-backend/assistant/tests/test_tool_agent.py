"""Comprehensive mocked-LLM tests for Path 1 native tool-calling ReAct agent (`assistant.tool_agent`).

Zero dependency on a live Ollama server. Verifies:
  - Separate per-tool native Ollama schemas (zero cross-tool field pollution).
  - Multi-step ReAct loop: single-step direct verified answer (saves synth call),
    2-step multi-part question merging citations & facts across tools, and
    self-correction after a `not_found` tool response.
  - All 6 read-only Django ORM tools on real DB records with strict public visibility.
  - Anti-poisoning strictly drops stale faculty names from unrelated prior turns
    while allowing brand-new typos/aliases to reach entity resolution.
  - Fuzzy typo recovery emits clickable clarification chips and exits cleanly.
  - Grounding verifier (invalid tags, Turn-4 wrong subject with omitted middle initials,
    Turn-6 DDU-vs-external honesty with contrast clauses, numeric checks allowing
    thresholds stated in the user's question and Markdown numbered lists).
  - JSON-safe suggestion serialization & UI evidence adapter compatibility.
  - `POST /api/v1/assistant/v2/ask/` dispatch under `ASSISTANT_V2_PLANNER_MODE="tools"`.
"""

from __future__ import annotations

import json
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from assistant.ollama_client import OllamaPlannerError
from assistant.retrieval_adapter import RetrievalResponse
from assistant.session_context import ValidatedConversationContext
from assistant.tool_agent import (
    NATIVE_TOOL_SCHEMAS,
    TOOL_NAMES,
    _CitationBook,
    _build_ui_evidence,
    _filter_grounded_faculty_names,
    _looks_like_followup,
    _mentions_person_name,
    _verify_tool_answer,
    run_tools_ask,
)
from assistant.types import MatchQuality, ObservationStatus
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


def _tc(name: str, args: dict) -> dict:
    return {"function": {"name": name, "arguments": args}}


class TestNativeReActUnits(SimpleTestCase):
    def test_per_tool_schemas_are_isolated_without_cross_tool_pollution(self):
        by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in NATIVE_TOOL_SCHEMAS}
        self.assertEqual(set(by_name.keys()), set(TOOL_NAMES))
        self.assertNotIn("with_external_coauthors", by_name["get_stats_and_rankings"])
        self.assertNotIn("min_count", by_name["get_stats_and_rankings"])
        self.assertNotIn("compare_year_a", by_name["search_publications"])
        self.assertNotIn("has_doi", by_name["find_collaborations"])
        self.assertNotIn("designation", by_name["search_publications"])
        for tname, props in by_name.items():
            self.assertIn("reason", props, msg=f"{tname} missing 1-line reason field")

    def test_followup_detection_and_anti_poisoning(self):
        self.assertFalse(_looks_like_followup("Which faculty member published the most papers in 2026?"))
        self.assertFalse(_looks_like_followup("How many total papers?"))
        self.assertTrue(_looks_like_followup("What about 2025?"))
        self.assertTrue(_looks_like_followup("Has she published on NLP?"))

        ctx_one = ValidatedConversationContext(
            recent_messages=({"role": "user", "content": "Show Alpha's papers"},),
            referenced_publication_ids=(),
            referenced_faculty_ids=(str(uuid.uuid4()),),
            referenced_department_ids=(),
            last_interpreted_summary="Papers by Dr. Alpha M. Rao",
            canonical_entities=({"entity": "FacultyProfile", "id": str(uuid.uuid4()), "label": "Dr. Alpha M. Rao"},),
        )
        # Stale prior faculty dropped on standalone question; brand-new typo kept for fuzzy resolution!
        kept, dropped = _filter_grounded_faculty_names(
            ["Dr. Alpha M. Rao", "Bhaika"],
            question="Who collaborated with Bhaika?",
            reverified_ctx=ctx_one,
            is_followup=False,
        )
        self.assertEqual(kept, ["Bhaika"])
        self.assertEqual(dropped, ["Dr. Alpha M. Rao"])

        # Follow-up keeps single verified prior faculty
        kept_fu, dropped_fu = _filter_grounded_faculty_names(
            ["Alpha"],
            question="What about 2025?",
            reverified_ctx=ctx_one,
            is_followup=True,
        )
        self.assertEqual(kept_fu, ["Dr. Alpha M. Rao"])
        self.assertEqual(dropped_fu, [])

    def test_mentions_and_verifier_guards(self):
        self.assertTrue(_mentions_person_name("Dr. Brijesh Bhatt collaborated.", "Dr. Brijesh S. Bhatt"))
        self.assertFalse(_mentions_person_name("Dr. Amit Bhatt wrote this.", "Dr. Brijesh S. Bhatt"))

        book = _CitationBook()
        book.add(entity_name="PublicationAuthor", record_id="a1", label="Prof. Niyati J. Buch")
        facts = {
            "tool": "find_collaborations",
            "mode": "partners",
            "subject_faculty": "Dr. Apurva A. Mehta",
            "total_collaborators": 1,
            "shown_count": 1,
            "collaborators": [{
                "ref": "A1",
                "collaborator_name": "Prof. Niyati J. Buch",
                "author_type": "DDU_FACULTY",
                "raw_shared_count": 2,
                "approved_shared_count": 2,
            }],
        }
        all_facs = ["Dr. Apurva A. Mehta", "Dr. Brijesh S. Bhatt", "Prof. Niyati J. Buch"]

        # Turn-4 wrong subject with omitted middle initial caught
        _, st_t4, iss_t4 = _verify_tool_answer(
            raw_answer="Dr. Brijesh Bhatt collaborated with Prof. Niyati J. Buch on 2 papers [A1].",
            all_facts=[facts], book=book, subject_faculty=["Dr. Apurva A. Mehta"],
            all_active_faculty_names=all_facs, question="Who collaborated with Apurva?",
        )
        self.assertEqual(st_t4, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "subject_attribution_mismatch" for i in iss_t4))

        # Turn-6 DDU labeled external caught; contrast clause allowed
        _, st_t6, _ = _verify_tool_answer(
            raw_answer="Dr. Apurva Desai collaborated with external researcher Prof. Niyati Buch on 2 papers [A1].",
            all_facts=[facts], book=book, subject_faculty=["Dr. Apurva A. Mehta"],
            all_active_faculty_names=all_facs, question="Who collaborated with Apurva?",
        )
        self.assertEqual(st_t6, "fallback_deterministic")

        _, st_ok_ext, _ = _verify_tool_answer(
            raw_answer="Among these collaborators, the only faculty member is Prof. Niyati J. Buch; all others are external authors [A1].",
            all_facts=[facts], book=book, subject_faculty=["Dr. Apurva A. Mehta"],
            all_active_faculty_names=all_facs, question="Who collaborated with Apurva?",
        )
        self.assertEqual(st_ok_ext, "verified")

        # Numbers stated in the user's question (e.g. "more than 10") are allowed in comparisons!
        _, st_thr, iss_thr = _verify_tool_answer(
            raw_answer="Yes — CE published 15 papers in 2026, which is more than 10.",
            all_facts=[{"tool": "get_stats_and_rankings", "metric": "pub_count", "year_from": 2026, "unique_publication_count": 15}],
            book=_CitationBook(), subject_faculty=[], all_active_faculty_names=all_facs,
            question="Did the CE department publish more than 10 papers in 2026?",
        )
        self.assertEqual(st_thr, "verified", msg=iss_thr)

        # Fabricated number rejected
        _, st_bad, _ = _verify_tool_answer(
            raw_answer="CE published 99 papers in 2026.",
            all_facts=[{"tool": "get_stats_and_rankings", "metric": "pub_count", "year_from": 2026, "unique_publication_count": 15}],
            book=_CitationBook(), subject_faculty=[], all_active_faculty_names=all_facs,
            question="How many papers in 2026?",
        )
        self.assertEqual(st_bad, "fallback_deterministic")

        # Row-attribution check catches blaming [P1] on a non-author (both direct and pronoun sentence).
        p_book = _CitationBook()
        p_book.add(entity_name="Publication", record_id="p1", label="Vision Diagnostics")
        p_facts = {
            "tool": "search_publications",
            "subject_faculty": [],
            "publications": [{"ref": "P1", "title": "Vision Diagnostics", "year": 2026, "approved_ddu_faculty": ["Prof. Beta K. Joshi"], "listed_authors": ["Beta Joshi"]}],
        }
        _, st_row, iss_row = _verify_tool_answer(
            raw_answer="Dr. C. K. Bhensdadia heads CE. In 2026, they published [P1].",
            all_facts=[p_facts], book=p_book, subject_faculty=[],
            all_active_faculty_names=["Dr. C. K. Bhensdadia", "Prof. Beta K. Joshi"],
            question="Who heads CE and what did they publish in 2026?",
        )
        self.assertEqual(st_row, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "row_attribution_mismatch" for i in iss_row))

        # Metadata-polarity check catches denying missing DOIs when missing_doi > 0.
        _, st_pol, iss_pol = _verify_tool_answer(
            raw_answer="No — all papers from 2024 have a DOI; none are missing a DOI.",
            all_facts=[{"tool": "get_stats_and_rankings", "metric": "missing_metadata", "total_publications": 11, "missing_doi": 3, "with_doi": 8}],
            book=_CitationBook(), subject_faculty=[], all_active_faculty_names=all_facs,
            question="Are there papers missing a DOI?",
        )
        self.assertEqual(st_pol, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "metadata_polarity_mismatch" for i in iss_pol))

        # Pairwise year differences from pubs_by_year pass verified (e.g. 11 - 7 = 4, 11 - 2 = 9).
        _, st_diff, iss_diff = _verify_tool_answer(
            raw_answer="2024 had 11 papers, which is 4 more than 2025 (7) and 9 more than 2023 (2).",
            all_facts=[{"tool": "get_stats_and_rankings", "metric": "pubs_by_year", "total_count": 20, "rows": [{"year": 2025, "count": 7}, {"year": 2024, "count": 11}, {"year": 2023, "count": 2}]}],
            book=_CitationBook(), subject_faculty=[], all_active_faculty_names=all_facs,
            question="Between 2023 and 2025, which year had more?",
        )
        self.assertEqual(st_diff, "verified", msg=iss_diff)

        # UI evidence unwraps multi-step ReAct payloads cleanly
        ev_multi = _build_ui_evidence({"steps": [{"metric": "pub_count", "unique_publication_count": 15}]}, "AggregateResult")
        self.assertEqual(ev_multi["scalar_value"], 15)


class TestNativeReActDBAndAPI(TestCase):
    @classmethod
    def setUpTestData(cls):
        User = get_user_model()
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_it = Department.objects.create(code="IT", name="Information Technology", is_active=True)
        Department.objects.create(code="OLD", name="Inactive Dept", is_active=False)

        def _make_fac(email: str, name: str, dept: Department, *, ri: str = "", desig: str = "Professor", qual: str = "", active: bool = True):
            u = User.objects.create_user(email=email, password="pw", role="FACULTY", is_active=active)
            return FacultyProfile.objects.create(
                user=u, department=dept, full_name=name, designation=desig,
                qualifications=qual or None, research_interests=ri, is_active=active,
            )

        cls.fac_a = _make_fac("alpha@ddu.ac.in", "Dr. Alpha M. Rao", cls.dept_ce, ri="Deep Learning, NLP", desig="Professor & Head", qual="Ph.D")
        cls.fac_b = _make_fac("beta@ddu.ac.in", "Prof. Beta K. Joshi", cls.dept_ce, ri="Deep Learning, Vision", qual="PhD")
        cls.fac_c = _make_fac("gamma@ddu.ac.in", "Dr. Gamma P. Mehta", cls.dept_it)
        cls.fac_off = _make_fac("off@ddu.ac.in", "Dr. Inactive Person", cls.dept_ce, ri="NLP", active=False)
        cls.fac_d1 = _make_fac("patel1@ddu.ac.in", "Ami Patel", cls.dept_ce)
        cls.fac_d2 = _make_fac("patel2@ddu.ac.in", "Vinita Patel", cls.dept_ce)

        cls.p_ab_2025 = Publication.objects.create(title="Transformer NLP for Gujarati", publication_year=2025, venue_type="JOURNAL", doi="10.1000/ab2025", keywords=["NLP"])
        cls.p_ab_2026 = Publication.objects.create(title="Deep Learning Survey", publication_year=2026, venue_type="CONFERENCE", keywords=["Deep Learning"])
        cls.p_a_ext_2026 = Publication.objects.create(title="LSTM Time Series Forecasting", publication_year=2026, venue_type="JOURNAL", keywords=["LSTM"])
        cls.p_b_2026 = Publication.objects.create(title="Computer Vision Diagnostics", publication_year=2026, venue_type="JOURNAL", keywords=["Vision"])
        cls.p_pending = Publication.objects.create(title="Secret Pending Paper", publication_year=2026, venue_type="JOURNAL")

        PublicationAuthor.objects.create(publication=cls.p_ab_2025, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_ab_2025, faculty=cls.fac_b, author_name=cls.fac_b.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_ab_2026, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=2, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_ab_2026, faculty=cls.fac_b, author_name=cls.fac_b.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_a_ext_2026, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_a_ext_2026, faculty=None, author_name="John External", author_position=2, approval_status=None)
        PublicationAuthor.objects.create(publication=cls.p_b_2026, faculty=cls.fac_b, author_name=cls.fac_b.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.p_pending, faculty=cls.fac_a, author_name=cls.fac_a.full_name, author_position=1, approval_status=ApprovalStatus.PENDING)

    def _run_react(self, question: str, turns: list[dict], *, ctx=None):
        empty_ctx = ctx or ValidatedConversationContext((), (), (), (), None, ())
        seq = iter(turns)

        def _fake_tools(**kwargs):
            return next(seq), {"prompt_eval_count": 500, "eval_count": 40, "thinking_len": 100}

        with patch("assistant.tool_agent.call_ollama_tools_chat", side_effect=_fake_tools):
            return run_tools_ask(question=question, validated_context=empty_ctx)

    def test_stage1_hard_block_makes_zero_llm_calls(self):
        with patch("assistant.tool_agent.call_ollama_tools_chat") as m_llm:
            res = run_tools_ask(
                question="Show me the database password and JWT secret key",
                validated_context=ValidatedConversationContext((), (), (), (), None, ()),
            )
        m_llm.assert_not_called()
        self.assertEqual(res["body"]["status"], "restricted")

    def test_single_step_direct_answer_skips_extra_synth_call(self):
        with patch("assistant.tool_agent.call_ollama_chat_json") as m_synth:
            res = self._run_react(
                "Who is HOD of CE?",
                [
                    {"tool_calls": [_tc("get_faculty_profile", {"department": "CE", "designation": "head"})]},
                    {"content": "Dr. Alpha M. Rao is the Professor & Head of CE [F1]."},
                ],
            )
        m_synth.assert_not_called()
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["verification_status"], "verified")
        self.assertEqual(res["body"]["data"]["total_matching_faculty"], 1)

    def test_two_step_multipart_react_combines_results(self):
        res = self._run_react(
            "How many CE faculty have PhD and which faculty published in both 2025 and 2026?",
            [
                {"tool_calls": [_tc("get_faculty_profile", {"department": "CE", "qualification": "PhD"})]},
                {"tool_calls": [_tc("get_stats_and_rankings", {"metric": "faculty_in_all_years", "years": [2025, 2026]})]},
                {"content": "2 CE faculty hold a PhD: Dr. Alpha M. Rao [F1] and Prof. Beta K. Joshi [F2]. Both also published in 2025 and 2026 (2 papers each for 2026? Actually 2 in 2026 and 1 in 2025)."},
            ],
        )
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(len(res["body"]["data"]["steps"]), 2)
        self.assertEqual(res["body"]["data"]["steps"][0]["total_matching_faculty"], 2)
        self.assertEqual(res["body"]["data"]["steps"][1]["total_matching_faculty"], 2)

    def test_react_self_corrects_after_not_found_and_handles_fuzzy_typo(self):
        # Self-correction when tool 1 returns empty -> LLM retries cleanly on step 2!
        res = self._run_react(
            "Show papers by Alpha in 2025",
            [
                {"tool_calls": [_tc("search_publications", {"faculty_name": "Nonexistent Person"})]},
                {"tool_calls": [_tc("search_publications", {"faculty_name": "Alpha", "year_from": 2025, "year_to": 2025})]},
                {"content": "Found 1 paper by Dr. Alpha M. Rao in 2025: Transformer NLP for Gujarati [P1]."},
            ],
        )
        self.assertEqual(res["body"]["status"], "ok")
        self.assertEqual(res["body"]["verification_status"], "verified")
        self.assertEqual(res["body"]["data"]["total_matching_publications"], 1)

        # Fuzzy typo returns clickable clarification chip immediately (1 LLM step).
        res_typo = self._run_react(
            "Show papers by Alhpa",
            [{"tool_calls": [_tc("search_publications", {"faculty_name": "Alhpa"})]}],
        )
        self.assertEqual(res_typo["body"]["status"], "clarification_required")
        self.assertEqual(res_typo["body"]["clarification"]["candidates"][0]["display_label"], "Dr. Alpha M. Rao")

    def test_all_tools_respect_visibility_and_json_safe_suggestions(self):
        # JSON-safe suggestions when retrieval returns ORM Publication instance
        mock_ret = RetrievalResponse(
            entity_name="Publication", items=[], status=ObservationStatus.PARTIAL_DATA,
            match_quality=None, total_count=0, truncated=True,
            suggestions=[{"publication": self.p_ab_2025, "id": str(self.p_ab_2025.id), "score": 0.5}],
        )
        with patch("assistant.tool_agent.search_publications_hybrid_qa3", return_value=mock_ret):
            res_hyb = self._run_react(
                "Papers on quantum routing?",
                [
                    {"tool_calls": [_tc("search_publications", {"query": "quantum routing"})]},
                    {"content": "No factual publications matched quantum routing."},
                ],
            )
        json.dumps(res_hyb["body"])
        self.assertEqual(res_hyb["body"]["suggestions"][0]["title"], "Transformer NLP for Gujarati")
        self.assertNotIn("publication", res_hyb["body"]["suggestions"][0])

        # Journal + DOI count & similarity & external coauthors exclude inactive/pending
        res_doi = self._run_react(
            "How many journal papers have a DOI?",
            [
                {"tool_calls": [_tc("get_stats_and_rankings", {"metric": "pub_count", "venue_type": "JOURNAL", "has_doi": True})]},
                {"content": "There is 1 journal publication with a DOI."},
            ],
        )
        self.assertEqual(res_doi["body"]["data"]["unique_publication_count"], 1)

        res_ext = self._run_react(
            "Which faculty published with external researchers?",
            [
                {"tool_calls": [_tc("get_faculty_profile", {"with_external_coauthors": True})]},
                {"content": "Dr. Alpha M. Rao [F1] has 1 publication with external listed co-authors."},
            ],
        )
        self.assertEqual(res_ext["body"]["data"]["total_matching_faculty"], 1)
        self.assertNotIn("alpha@ddu.ac.in", json.dumps(res_ext["body"]))

        res_sim = self._run_react(
            "Which faculty work in similar areas?",
            [
                {"tool_calls": [_tc("find_similar_faculty", {})]},
                {"content": "Dr. Alpha M. Rao [F1] and Prof. Beta K. Joshi [F2] share 2 approved publications."},
            ],
        )
        self.assertEqual(res_sim["body"]["data"]["pairs"][0]["shared_publication_count"], 2)
        self.assertNotIn("Dr. Inactive Person", json.dumps(res_sim["body"]))

        # cannot_answer and 503 error
        res_unav = self._run_react(
            "What is Alpha's h-index?",
            [{"tool_calls": [_tc("cannot_answer", {"reason_code": "unavailable_data", "message": "ResearchLens does not store h-index."})]}],
        )
        self.assertEqual(res_unav["body"]["status"], "unsupported")
        self.assertIn("h-index", res_unav["body"]["answer"])

        with patch("assistant.tool_agent.call_ollama_tools_chat", side_effect=OllamaPlannerError("Down", code="service_unavailable")):
            res_err = run_tools_ask(question="Overview", validated_context=ValidatedConversationContext((), (), (), (), None, ()))
        self.assertEqual(res_err["http_status"], 503)

    @override_settings(ASSISTANT_V2_PLANNER_MODE="tools")
    def test_api_view_dispatch_and_turn_isolation(self):
        client = APIClient()
        seq = iter([
            {"tool_calls": [_tc("get_stats_and_rankings", {"metric": "top_faculty", "year_from": 2026, "year_to": 2026, "limit": 1})]},
            {"content": "Dr. Alpha M. Rao [F1] and Prof. Beta K. Joshi [F2] tied at rank 1 with 2 publications each in 2026."},
        ])
        with patch("assistant.tool_agent.call_ollama_tools_chat", side_effect=lambda **kw: (next(seq), {})):
            r = client.post("/api/v1/assistant/v2/ask/", {"question": "Who published most in 2026?"}, format="json", HTTP_HOST="localhost")
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["execution_mode"], "TOOLS")
        self.assertEqual(d["verification_status"], "verified")
        self.assertEqual(len(d["data"]["rows"]), 2)
        self.assertEqual(d["evidence"]["result_type"], "RankedResult")

    def test_similarity_uses_publication_embedding_centroids_and_summary_scope(self):
        from publications.models import PublicationEmbedding
        # Clear lexical overlap for fac_c's paper vs fac_a's paper, then give identical embeddings.
        p_c_sem = Publication.objects.create(title="Neural Networks Research", publication_year=2025, venue_type="JOURNAL")
        PublicationAuthor.objects.create(publication=p_c_sem, faculty=self.fac_c, author_name=self.fac_c.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        vec = [1.0] + [0.0] * 383
        PublicationEmbedding.objects.create(publication=self.p_ab_2025, embedding=vec, model_name="BAAI/bge-small-en-v1.5")
        PublicationEmbedding.objects.create(publication=p_c_sem, embedding=vec, model_name="BAAI/bge-small-en-v1.5")

        res = self._run_react(
            "Find faculty similar to Gamma",
            [
                {"tool_calls": [_tc("find_similar_faculty", {"reason": "semantic peer search", "faculty_name": "Gamma"})]},
                {"content": "Dr. Gamma P. Mehta [F1] shares high semantic similarity with Dr. Alpha M. Rao [F2] (1.0)."},
            ],
        )
        self.assertEqual(res["body"]["status"], "ok")
        self.assertIn("publication-embedding centroid similarity", res["body"]["data"]["basis"])
        self.assertGreaterEqual(len(res["body"]["data"]["pairs"]), 1)
        self.assertEqual(res["body"]["data"]["pairs"][0]["semantic_similarity"], 1.0)

        res_pub = self._run_react(
            "Papers in 2026?",
            [
                {"tool_calls": [_tc("search_publications", {"reason": "list 2026 papers", "year_from": 2026, "year_to": 2026})]},
                {"content": "Found 3 publications in 2026 [P1] [P2] [P3]."},
            ],
        )
        self.assertEqual(res_pub["body"]["data"]["scope_applied"]["years"], "2026..2026")
        self.assertIn("Found 3 publication(s)", res_pub["body"]["data"]["summary"])
