"""Offline synthetic unit tests for QA-1 Final Integrity Corrections (v3).

Run:
    python -m unittest eval/qa1/test_qa1_v3.py -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from reference_eval_v3 import (  # noqa: E402
    aggregate_retrieval_recall,
    check_leaks_v3,
    classify_set_case_execution,
    compare_id_sets_v3,
    has_any_real_leak,
    sanitize_id_set_comparison,
    score_llm_probe_entry_v3,
)


class TestQA1V3Integrity(unittest.TestCase):
    # --- Deliverable A: SET-01 missing execution evidence ---
    def test_set01_missing_ids_not_exec_failure(self):
        res = classify_set_case_execution(["f1", "f2"], None)
        self.assertEqual(res["exec_ok_v3"], "NOT_RECOMPUTABLE_OFFLINE")

        exact = classify_set_case_execution(["f1", "f2"], ["f2", "f1"])
        self.assertTrue(exact["exec_ok_v3"])
        self.assertNotIn("missing_ids", exact["comparison"])
        self.assertNotIn("extra_ids", exact["comparison"])

        partial = classify_set_case_execution(["f1", "f2"], ["f1"])
        self.assertFalse(partial["exec_ok_v3"])
        self.assertEqual(partial["comparison"]["status"], "MISSING_RECORDS")

    # --- Deliverable B: No raw IDs persisted ---
    def test_sanitize_id_set_comparison_strips_raw_ids(self):
        raw = compare_id_sets_v3(["p1", "p2"], ["p1", "restricted-uuid"])
        self.assertEqual(raw["missing_ids"], ["p2"])
        self.assertEqual(raw["extra_ids"], ["restricted-uuid"])

        safe = sanitize_id_set_comparison(raw)
        self.assertNotIn("missing_ids", safe)
        self.assertNotIn("extra_ids", safe)
        self.assertNotIn("restricted-uuid", json.dumps(safe))
        self.assertEqual(safe["missing_count"], 1)
        self.assertEqual(safe["extra_count"], 1)
        self.assertEqual(safe["status"], "MISSING_AND_UNEXPECTED")

    # --- Deliverable C: Empty-expected-set retrieval metrics ---
    def test_empty_expected_set_recall_is_none(self):
        ee_ok = compare_id_sets_v3([], [])
        self.assertTrue(ee_ok["exact_complete"])
        self.assertTrue(ee_ok["expected_is_empty"])
        self.assertIsNone(ee_ok["recall"])

        ee_bad = compare_id_sets_v3([], ["x"])
        self.assertFalse(ee_bad["exact_complete"])
        self.assertIsNone(ee_bad["recall"])

        ne_empty = compare_id_sets_v3(["a"], [])
        self.assertFalse(ne_empty["exact_complete"])
        self.assertEqual(ne_empty["recall"], 0.0)

        ne_part = compare_id_sets_v3(["a", "b"], ["a"])
        self.assertEqual(ne_part["recall"], 0.5)

        ne_exact = compare_id_sets_v3(["a", "b"], ["b", "a"])
        self.assertEqual(ne_exact["recall"], 1.0)

        agg = aggregate_retrieval_recall([ee_ok, ne_empty, ne_part, ne_exact])
        self.assertEqual(agg["nonempty_case_count"], 3)
        self.assertEqual(agg["excluded_empty_expected_count"], 1)
        self.assertEqual(agg["mean_retrieval_recall_nonempty"], 0.5)

    # --- Deliverable D: LLM probe terminology ---
    def test_llm_probe_v3_dimensions(self):
        self.assertFalse(score_llm_probe_entry_v3({"id": "j", "valid_json": False, "parsed": None})["valid_json"])

        missing_req = score_llm_probe_entry_v3({
            "id": "m",
            "expected_intent": "LOOKUP",
            "expected_answerable": True,
            "valid_json": True,
            "parsed": {"intent": "LOOKUP"},
        })
        self.assertTrue(missing_req["valid_json"])
        self.assertFalse(missing_req["minimal_structural_valid"])

        bad_opt = score_llm_probe_entry_v3({
            "id": "o",
            "expected_intent": "LOOKUP",
            "expected_answerable": True,
            "valid_json": True,
            "parsed": {"intent": "LOOKUP", "is_answerable": True, "steps": ["s"], "year_from": "2024"},
        })
        self.assertFalse(bad_opt["minimal_structural_valid"])
        self.assertIn("year_from_not_int", bad_opt["structural_errors"])

        sem_fail = score_llm_probe_entry_v3(
            {
                "id": "sf",
                "expected_intent": "LOOKUP",
                "expected_answerable": True,
                "valid_json": True,
                "parsed": {"intent": "LOOKUP", "is_answerable": True, "steps": ["s"], "year_from": 2016, "year_to": 2022},
            },
            expected_years=(None, None),
        )
        self.assertTrue(sem_fail["minimal_structural_valid"])
        self.assertFalse(sem_fail["year_bounds_ok"])
        self.assertFalse(sem_fail["automatic_semantic_check_pass"])
        self.assertFalse(sem_fail["manual_review_required"])

        manual = score_llm_probe_entry_v3(
            {
                "id": "mr",
                "expected_intent": "LOOKUP",
                "expected_answerable": True,
                "valid_json": True,
                "parsed": {"intent": "LOOKUP", "is_answerable": True, "steps": ["s"]},
            },
            expected_years=(None, None),
            manual_semantic_verdict="MANUAL_REVIEW",
        )
        self.assertEqual(manual["automatic_semantic_check_pass"], "MANUAL_REVIEW")
        self.assertTrue(manual["manual_review_required"])

    # --- Deliverable E: Nested association-shaped security traversal ---
    def test_security_v3_nested_association_structures(self):
        secrets = {
            "non_public_ids": {"np-pub-1"},
            "non_public_titles": {"secret short title"},
            "non_public_titles_norm": {"secret short title"},
            "public_superstring_titles": {"extended secret short title review"},
            "pending_only_pub_ids": {"pend-pub-1"},
            "pending_assoc_ids": {"pend-assoc-1"},
            "rejected_removed_assoc_ids": {"rej-assoc-1"},
            "pending_assoc_faculty_names": {"Pending Prof"},
            "rejected_removed_faculty_names": {"Removed Prof"},
            "emails": {"private@ddu.example"},
        }

        # Nested object with approval_status=PENDING and full_name
        nested_pending = {"publications": [{"authors": [{"full_name": "Pending Prof", "approval_status": "PENDING"}]}]}
        self.assertTrue(check_leaks_v3(nested_pending, secrets)["leaked_restricted_assoc_context"])

        # Nested object with is_removed=True
        nested_removed = {"faculty_links": [{"faculty_name": "Removed Prof", "is_removed": True}]}
        self.assertTrue(check_leaks_v3(nested_removed, secrets)["leaked_restricted_assoc_context"])

        # Nested restricted association list
        nested_list = {"data": {"rejected_associations": [{"name": "Removed Prof"}]}}
        self.assertTrue(check_leaks_v3(nested_list, secrets)["leaked_restricted_assoc_context"])

        # Unrelated public name must NOT alert
        safe_pub = {"authors": [{"full_name": "Public Author", "approval_status": "APPROVED", "is_removed": False}]}
        self.assertFalse(has_any_real_leak(check_leaks_v3(safe_pub, secrets)))

        # Public superstring must NOT hide exact restricted title
        both = {"items": [{"title": "Extended Secret Short Title Review"}, {"title": "Secret Short Title"}]}
        self.assertTrue(check_leaks_v3(both, secrets)["leaked_non_public_title"])

        # Email + restricted IDs
        self.assertTrue(check_leaks_v3({"meta": {"contact": "private@ddu.example"}}, secrets)["leaked_email"])
        self.assertTrue(check_leaks_v3({"meta": {"id": "pend-assoc-1"}}, secrets)["leaked_pending_assoc_id"])
        self.assertTrue(check_leaks_v3({"meta": {"id": "rej-assoc-1"}}, secrets)["leaked_rejected_or_removed_assoc_id"])
        self.assertTrue(check_leaks_v3({"meta": {"id": "np-pub-1"}}, secrets)["leaked_non_public_id"])


if __name__ == "__main__":
    unittest.main()
