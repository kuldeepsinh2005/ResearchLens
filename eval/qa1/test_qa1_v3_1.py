"""Offline synthetic unit tests for QA-1 Final Verification Corrections (v3.1).

Run:
    python -m unittest eval/qa1/test_qa1_v3_1.py -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from reference_eval_v3_1 import (  # noqa: E402
    check_leaks_v3_1,
    has_any_real_leak,
    score_llm_probe_entry_v3_1,
)


class TestBoundaryAwareSecurityV31(unittest.TestCase):
    def setUp(self):
        self.secrets = {
            "non_public_ids": {"abc", "123e4567-e89b-12d3-a456-426614174000"},
            "non_public_titles": {"secret short title"},
            "non_public_titles_norm": {"secret short title"},
            "public_superstring_titles": {"extended secret short title review"},
            "pending_only_pub_ids": {"pend-pub-42"},
            "pending_assoc_ids": {"pend-assoc-99"},
            "rejected_removed_assoc_ids": {"rej-assoc-77"},
            "pending_assoc_faculty_names": {"Pending Prof"},
            "rejected_removed_faculty_names": {"Removed Prof"},
            "emails": {"user@ddu.example"},
        }

    def test_exact_restricted_ids_and_email_detected(self):
        self.assertTrue(check_leaks_v3_1({"id": "abc"}, self.secrets)["leaked_non_public_id"])
        self.assertTrue(check_leaks_v3_1({"id": "ABC"}, self.secrets)["leaked_non_public_id"])
        self.assertTrue(check_leaks_v3_1({"id": "123e4567-e89b-12d3-a456-426614174000"}, self.secrets)["leaked_non_public_id"])
        self.assertTrue(check_leaks_v3_1({"note": "ref pend-assoc-99 found"}, self.secrets)["leaked_pending_assoc_id"])
        self.assertTrue(check_leaks_v3_1({"note": "ref rej-assoc-77."}, self.secrets)["leaked_rejected_or_removed_assoc_id"])
        self.assertTrue(check_leaks_v3_1({"note": "contact user@ddu.example."}, self.secrets)["leaked_email"])
        self.assertTrue(check_leaks_v3_1({"email": "USER@DDU.EXAMPLE"}, self.secrets)["leaked_email"])

    def test_substring_ids_and_emails_do_not_false_positive(self):
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "abcdef"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "xabcx"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "prefix-abc"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "123e4567-e89b-12d3-a456-426614174000-extra"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "x123e4567-e89b-12d3-a456-426614174000y"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"email": "otheruser@ddu.example"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"email": "user@ddu.example.org"}, self.secrets)))
        self.assertFalse(has_any_real_leak(check_leaks_v3_1({"id": "public-id-123"}, self.secrets)))

    def test_nested_dicts_lists_and_association_context(self):
        payload = {"data": [{"nested": {"pending_assoc": "pend-assoc-99"}}]}
        self.assertTrue(check_leaks_v3_1(payload, self.secrets)["leaked_pending_assoc_id"])
        assoc = {"publications": [{"authors": [{"full_name": "Pending Prof", "approval_status": "PENDING"}]}]}
        self.assertTrue(check_leaks_v3_1(assoc, self.secrets)["leaked_restricted_assoc_context"])


class TestStructuralValidityGatingV31(unittest.TestCase):
    def test_valid_structure_and_auto_checks_reach_manual_review(self):
        res = score_llm_probe_entry_v3_1(
            {
                "id": "ok",
                "expected_intent": "LOOKUP",
                "expected_answerable": True,
                "valid_json": True,
                "parsed": {"intent": "LOOKUP", "is_answerable": True, "steps": ["search"]},
            },
            expected_years=(None, None),
            manual_semantic_verdict="MANUAL_REVIEW",
        )
        self.assertTrue(res["minimal_structural_valid"])
        self.assertEqual(res["automatic_semantic_check_pass"], "MANUAL_REVIEW")
        self.assertTrue(res["manual_review_required"])

    def test_structurally_invalid_entries_cannot_pass_or_enter_manual_review(self):
        cases = [
            ("missing_intent", {"is_answerable": True, "steps": ["s"]}),
            ("missing_answerable", {"intent": "LOOKUP", "steps": ["s"]}),
            ("missing_steps", {"intent": "LOOKUP", "is_answerable": True}),
            ("bad_steps_type", {"intent": "LOOKUP", "is_answerable": True, "steps": "not-a-list"}),
            ("bad_optional_type", {"intent": "LOOKUP", "is_answerable": True, "steps": ["s"], "year_from": "2024"}),
        ]
        for label, parsed in cases:
            res = score_llm_probe_entry_v3_1(
                {
                    "id": label,
                    "expected_intent": "LOOKUP",
                    "expected_answerable": True,
                    "valid_json": True,
                    "parsed": parsed,
                },
                expected_years=(None, None),
                manual_semantic_verdict="MANUAL_REVIEW",
            )
            self.assertFalse(res["minimal_structural_valid"], msg=label)
            self.assertFalse(res["automatic_semantic_check_pass"], msg=label)
            self.assertFalse(res["manual_review_required"], msg=label)
            self.assertTrue(bool(res["structural_errors"]), msg=label)


if __name__ == "__main__":
    unittest.main()
