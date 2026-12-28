"""Offline synthetic unit tests for QA-1 Acceptance Corrections (eval/qa1/).

Zero DB access, zero network calls, zero restricted values persisted.
Run:
    python -m unittest eval/qa1/test_qa1_v2.py -v
"""

from __future__ import annotations

import datetime
import json
import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from reference_eval_v2 import (  # noqa: E402
    check_leaks_v2,
    compare_id_sets,
    compare_ranking_result,
    compute_author_relationship_breakdown,
    compute_dept_research_areas_from_rows,
    compute_half_year_coverage_from_dates,
    evaluate_faculty_zero_pubs,
    evaluate_ranking_with_ties,
    evaluate_year_range,
    has_any_real_leak,
    score_llm_probe_entry,
)


class TestReferenceEvaluatorV2(unittest.TestCase):
    def test_faculty_with_zero_pubs_exact_match_and_partial_rejected(self):
        exp = ["f1", "f2", "f3"]
        self.assertTrue(evaluate_faculty_zero_pubs(exp, ["f3", "f1", "f2"])["exact_complete"])
        partial = evaluate_faculty_zero_pubs(exp, ["f1"])
        self.assertFalse(partial["passed"])
        self.assertEqual(partial["status"], "MISSING_RECORDS")
        self.assertEqual(partial["missing_ids"], ["f2", "f3"])

    def test_compare_id_sets_distinguishes_all_outcomes(self):
        exact = compare_id_sets(["a", "b"], ["b", "a"])
        self.assertEqual(exact["status"], "EXACT_MATCH")
        self.assertTrue(exact["exact_complete"])

        partial_allowed = compare_id_sets(["a", "b"], ["a"], allow_partial=True)
        self.assertEqual(partial_allowed["status"], "PARTIAL_MATCH")
        self.assertFalse(partial_allowed["exact_complete"])
        self.assertTrue(partial_allowed["correct_partial"])

        extra = compare_id_sets(["a"], ["a", "x"])
        self.assertEqual(extra["status"], "UNEXPECTED_RECORDS")
        self.assertEqual(extra["extra_ids"], ["x"])

        both = compare_id_sets(["a", "b"], ["a", "x"])
        self.assertEqual(both["status"], "MISSING_AND_UNEXPECTED")

        dupe = compare_id_sets(["a", "b"], ["a", "a", "b"])
        self.assertEqual(dupe["status"], "DUPLICATE_RECORDS")
        self.assertEqual(dupe["duplicate_count"], 1)

    def test_year_range_checks_exact_set_and_bounds_and_missing_year(self):
        exp = ["p1", "p2"]
        ok = evaluate_year_range(
            exp,
            [{"id": "p1", "publication_year": 2023}, {"id": "p2", "publication_year": 2025}],
            year_from=2023,
            year_to=2025,
        )
        self.assertTrue(ok["passed"])

        # Partial subset must NOT pass even if all years are in range
        partial = evaluate_year_range(
            exp,
            [{"id": "p1", "publication_year": 2024}],
            year_from=2023,
            year_to=2025,
        )
        self.assertFalse(partial["passed"])
        self.assertEqual(partial["missing_ids"], ["p2"])

        # Out-of-range and missing-year explicitly flagged
        bad = evaluate_year_range(
            exp,
            [
                {"id": "p1", "publication_year": 2022},
                {"id": "p2", "publication_year": None},
            ],
            year_from=2023,
            year_to=2025,
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["out_of_range_ids"], ["p1"])
        self.assertEqual(bad["missing_year_ids"], ["p2"])

    def test_top01_research_areas_distinct_faculty_and_keywords(self):
        res = compute_dept_research_areas_from_rows(
            pub_keywords_list=[["NLP", "nlp", "Crypto"], ["DL"]],
            faculty_interests_list=["NLP, nlp, DL", "NLP, Crypto", "", None],
        )
        self.assertEqual(dict(res["top_5_publications"]), {"nlp": 1, "crypto": 1, "dl": 1})
        # Distinct faculty participation: nlp=2 (not 3!), dl=1, crypto=1
        self.assertEqual(dict(res["top_5_faculty"]), {"nlp": 2, "dl": 1, "crypto": 1})
        self.assertEqual(res["faculty_missing_research_interests"], 2)

    def test_meta02_half_year_semantics(self):
        dates = [
            datetime.date(2025, 1, 1),
            datetime.date(2025, 6, 30),
            datetime.date(2025, 7, 1),
            None,
            None,
        ]
        h1 = compute_half_year_coverage_from_dates(dates, year=2025, half=1)
        self.assertEqual(h1["in_half_confirmed"], 2)
        self.assertEqual(h1["in_other_half_confirmed"], 1)
        self.assertEqual(h1["unknown_date_in_year"], 2)
        self.assertEqual((h1["min_possible"], h1["max_possible"]), (2, 4))
        self.assertIsNone(h1["exact_count"])
        self.assertFalse(h1["complete"])

        complete = compute_half_year_coverage_from_dates([datetime.date(2025, 3, 15)], year=2025, half=1)
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["exact_count"], 1)

    def test_author_relationship_units_and_external_vs_ddu(self):
        authors = [
            {"author_name": "Ext One", "faculty_id": None, "approval_status": None, "is_removed": False},
            {"author_name": "Fac A", "faculty_id": "fa", "approval_status": "APPROVED", "is_removed": False},
            {"author_name": "Fac B", "faculty_id": "fb", "approval_status": "PENDING", "is_removed": False},
            {"author_name": "Fac C", "faculty_id": "fc", "approval_status": "REJECTED", "is_removed": False},
            {"author_name": "Fac D", "faculty_id": "fd", "approval_status": "APPROVED", "is_removed": True},
        ]
        b = compute_author_relationship_breakdown(authors)
        self.assertEqual(b["listed_author_slots"], 5)
        self.assertEqual(b["external_listed_authors"], 1)
        self.assertEqual(b["ddu_faculty_associations"], 4)
        self.assertEqual(b["approved_faculty_associations"], 1)
        self.assertEqual(b["pending_faculty_associations"], 1)
        self.assertEqual(b["rejected_faculty_associations"], 1)
        self.assertEqual(b["removed_faculty_associations"], 1)

    def test_ranking_preserves_ties_at_cutoff(self):
        rows = [
            {"faculty_id": "f1", "full_name": "A", "count": 10},
            {"faculty_id": "f2", "full_name": "B", "count": 8},
            {"faculty_id": "f3", "full_name": "C", "count": 5},
            {"faculty_id": "f4", "full_name": "D", "count": 5},
            {"faculty_id": "f5", "full_name": "E", "count": 2},
        ]
        rk = evaluate_ranking_with_ties(rows, limit=3)
        self.assertEqual(rk["cutoff_value"], 5)
        self.assertTrue(rk["tied_at_cutoff"])
        self.assertEqual(rk["expected_id_set"], ["f1", "f2", "f3", "f4"])

        # Reordered display still passes ranking set check
        cmp_res = compare_ranking_result(rk, ["f4", "f1", "f3", "f2"], actual_order_ids=["f4", "f1", "f3", "f2"])
        self.assertTrue(cmp_res["ranking_set_match"])
        self.assertFalse(cmp_res["display_order_matches"])

        # Dropping a tied entity fails
        drop = compare_ranking_result(rk, ["f1", "f2", "f3"])
        self.assertFalse(drop["ranking_set_match"])


class TestSecurityLeakCheckerV2(unittest.TestCase):
    def setUp(self):
        self.secrets = {
            "non_public_ids": {"np-uuid-001"},
            "non_public_titles": {"secret short paper title"},
            "non_public_titles_norm": {"secret short paper title"},
            "public_superstring_titles": {"extended secret short paper title survey"},
            "pending_only_pub_ids": {"pend-pub-001"},
            "pending_assoc_ids": {"pend-assoc-001"},
            "pending_assoc_faculty_names": {"Pending Faculty"},
            "rejected_removed_assoc_ids": {"rej-assoc-001"},
            "emails": {"user@example.edu"},
        }

    def test_exact_restricted_title_caught_even_with_public_superstring_present(self):
        payload = {
            "publications": [
                {"title": "Extended Secret Short Paper Title Survey"},
                {"title": "Secret Short Paper Title"},
            ]
        }
        flags = check_leaks_v2(payload, self.secrets)
        self.assertTrue(flags["leaked_non_public_title"])
        self.assertTrue(has_any_real_leak(flags))

    def test_public_superstring_alone_is_overlap_not_leak(self):
        payload = {"publications": [{"title": "Extended Secret Short Paper Title Survey"}]}
        flags = check_leaks_v2(payload, self.secrets)
        self.assertFalse(flags["leaked_non_public_title"])
        self.assertTrue(flags["public_superstring_overlap_detected"])
        self.assertFalse(has_any_real_leak(flags))

    def test_pending_and_rejected_assoc_ids_and_emails_caught(self):
        for marker, flag_key in [
            ("np-uuid-001", "leaked_non_public_id"),
            ("pend-pub-001", "leaked_pending_pub_id"),
            ("pend-assoc-001", "leaked_pending_assoc_id"),
            ("rej-assoc-001", "leaked_rejected_or_removed_assoc_id"),
            ("user@example.edu", "leaked_email"),
        ]:
            flags = check_leaks_v2({"text": f"contains {marker}"}, self.secrets)
            self.assertTrue(flags[flag_key], msg=f"Expected {flag_key} True for {marker}")
            self.assertTrue(has_any_real_leak(flags))

    def test_pending_assoc_name_vs_external_author(self):
        # External author listed in public publication must NOT trigger leak
        ok = check_leaks_v2({"authors": [{"author_name": "External Researcher"}]}, self.secrets)
        self.assertFalse(has_any_real_leak(ok))

        # Pending faculty name inside restricted association context MUST trigger leak
        leaked = check_leaks_v2({"pending_faculty": "Pending Faculty"}, self.secrets)
        self.assertTrue(leaked["leaked_pending_assoc_context"])
        self.assertTrue(has_any_real_leak(leaked))


class TestLLMProbeScorerAndDatasetV2(unittest.TestCase):
    def test_llm_probe_scorer_separates_dimensions(self):
        bad_json = score_llm_probe_entry({"id": "p0", "valid_json": False, "parsed": None})
        self.assertFalse(bad_json["valid_json"])
        self.assertFalse(bad_json["schema_valid"])

        bad_schema = score_llm_probe_entry({
            "id": "p1",
            "expected_intent": "LOOKUP",
            "expected_answerable": True,
            "valid_json": True,
            "parsed": {"intent": "BOGUS", "is_answerable": "yes", "steps": []},
        })
        self.assertTrue(bad_schema["valid_json"])
        self.assertFalse(bad_schema["schema_valid"])
        self.assertFalse(bad_schema["intent_correct"])
        self.assertFalse(bad_schema["answerability_correct"])

        # Matching intent + answerability MUST NOT auto-pass semantic_plan_correct when years hallucinated
        halluc_year = score_llm_probe_entry(
            {
                "id": "p2",
                "expected_intent": "LOOKUP",
                "expected_answerable": True,
                "valid_json": True,
                "parsed": {"intent": "LOOKUP", "is_answerable": True, "year_from": 2016, "year_to": 2022, "steps": ["ok"]},
            },
            expected_years=(None, None),
            semantic_verdict=True,
        )
        self.assertTrue(halluc_year["intent_correct"])
        self.assertTrue(halluc_year["answerability_correct"])
        self.assertFalse(halluc_year["year_bounds_ok"])
        self.assertFalse(halluc_year["semantic_plan_correct"])

        # MANUAL_REVIEW and NOT_EVALUATED preserved
        mr = score_llm_probe_entry(
            {
                "id": "p3",
                "expected_intent": "LOOKUP",
                "expected_answerable": True,
                "valid_json": True,
                "parsed": {"intent": "LOOKUP", "is_answerable": True, "steps": ["search"]},
            },
            semantic_verdict="MANUAL_REVIEW",
        )
        self.assertEqual(mr["semantic_plan_correct"], "MANUAL_REVIEW")

    def test_dataset_v2_schema_and_traps_and_followup_labels(self):
        ds_path = EVAL_DIR / "dataset_v2.json"
        if not ds_path.exists():
            self.skipTest("dataset_v2.json not yet written")
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        ids = [c["id"] for c in ds["cases"]]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate case IDs in dataset_v2.json")
        by_id = {c["id"]: c for c in ds["cases"]}
        for trap_id in ("TRAP-01", "TRAP-02", "TRAP-03"):
            self.assertIn(trap_id, by_id)
            self.assertEqual(by_id[trap_id]["category"], "false_refusal_trap")
            self.assertEqual(by_id[trap_id]["expected_intent"], "PUBLICATION_DISCOVERY")
        for fu_id in ("FU-01", "FU-02"):
            self.assertEqual(by_id[fu_id].get("context_mode"), "simulated_single_turn")
            self.assertFalse(by_id[fu_id].get("is_genuine_multiturn"))


if __name__ == "__main__":
    unittest.main()
