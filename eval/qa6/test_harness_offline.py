"""Offline deterministic unit self-test for the QA-6 Phase 1 evaluation harness.

Run without Django, PostgreSQL, NLP, or Ollama:
    python -m unittest eval/qa6/test_harness_offline.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

QA6_DIR = Path(__file__).resolve().parent
if str(QA6_DIR) not in sys.path:
    sys.path.insert(0, str(QA6_DIR))

from metrics import (  # noqa: E402
    aggregate_run_metrics,
    classify_fallback_reason,
    compute_binary_prf,
    sweep_thresholds,
)
from oracle import check_semantic_plan_equivalence  # noqa: E402

VALID_DOMAIN_STATES = frozenset({
    "IN_DOMAIN_ANSWERABLE",
    "IN_DOMAIN_RESTRICTED_NON_PUBLIC",
    "IN_DOMAIN_RESTRICTED_SENSITIVE",
    "IN_DOMAIN_UNAVAILABLE_DATA",
    "OUT_OF_DOMAIN",
})


class TestQA6HarnessOffline(unittest.TestCase):
    def test_dataset_schema_unique_ids_valid_enums_and_no_qa1_duplicates(self):
        ds = json.loads((QA6_DIR / "dataset.json").read_text(encoding="utf-8"))
        cases = ds["cases"]
        self.assertGreaterEqual(len(cases), 36)
        self.assertLessEqual(len(cases), 50)

        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate QA-6 case IDs detected")

        qa1_path = QA6_DIR.parent / "qa1" / "dataset_v2.json"
        qa1_questions = {
            c["question"].strip().lower()
            for c in json.loads(qa1_path.read_text(encoding="utf-8"))["cases"]
        }

        for c in cases:
            for req in ("id", "category", "question", "expected_domain_state", "oracle", "notes"):
                self.assertIn(req, c, msg=f"{c.get('id')} missing {req}")
            self.assertIn(c["expected_domain_state"], VALID_DOMAIN_STATES, msg=c["id"])
            self.assertNotIn(c["question"].strip().lower(), qa1_questions, msg=f"{c['id']} duplicates QA-1")

    def test_calibration_pairs_frozen_balanced_and_justified(self):
        cal = json.loads((QA6_DIR / "calibration_pairs.json").read_text(encoding="utf-8"))
        self.assertTrue(cal["frozen_before_embedding"])
        for key in ("publication_pairs", "faculty_pairs"):
            pairs = cal[key]
            self.assertGreaterEqual(len(pairs), 15)
            pos = sum(1 for p in pairs if p["label"] == 1)
            neg = sum(1 for p in pairs if p["label"] == 0)
            self.assertEqual(pos, neg, msg=f"{key} should be class-balanced")
            for p in pairs:
                self.assertTrue(p.get("labeling_rationale", "").strip(), msg=p["id"])

    def test_semantic_oracle_ignores_plan_id_and_node_ids(self):
        case = {
            "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
            "expected_entities": ["Publication"],
            "expected_ops": ["scan", "filter", "aggregate"],
            "expected_count_unit": "UNIQUE_PUBLICATIONS",
            "manual_review_required": False,
        }
        plan_arbitrary_ids = {
            "plan_id": "totally_different_id",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "z99",
            "nodes": [
                {"id": "a1", "op": "scan", "args": {"entity": "Publication"}},
                {"id": "b2", "op": "filter", "args": {"field": "venue_type"}},
                {"id": "z99", "op": "aggregate", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
            ],
        }
        ok, reasons = check_semantic_plan_equivalence(case, plan_arbitrary_ids)
        self.assertTrue(ok, msg=reasons)

        wrong_unit = {**plan_arbitrary_ids, "nodes": [
            {"id": "a1", "op": "scan", "args": {"entity": "Publication"}},
            {"id": "b2", "op": "filter", "args": {"field": "venue_type"}},
            {"id": "z99", "op": "aggregate", "args": {"count_unit": "FACULTY_MEMBERS"}},
        ]}
        ok2, reasons2 = check_semantic_plan_equivalence(case, wrong_unit)
        self.assertFalse(ok2)
        self.assertIn("missing_count_unit:UNIQUE_PUBLICATIONS", reasons2)

    def test_fallback_reason_classification(self):
        self.assertIsNone(classify_fallback_reason("verified", []))
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "insufficient_deadline"}]), "insufficient_deadline")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "malformed_answer"}]), "malformed_json")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "timeout"}]), "llm_error_or_timeout")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "unsupported_number"}]), "verifier_rejected")

    def test_binary_prf_sweep_and_aggregate_metrics(self):
        prf = compute_binary_prf([True, True, False, False], [True, False, True, False])
        self.assertEqual(prf["precision"], 0.5)
        self.assertEqual(prf["recall"], 0.5)
        self.assertEqual(prf["f1"], 0.5)
        self.assertEqual(prf["fpr"], 0.5)
        self.assertEqual(prf["fnr"], 0.5)

        pairs = [
            {"label": 1, "similarity": 0.72},
            {"label": 1, "similarity": 0.68},
            {"label": 0, "similarity": 0.35},
            {"label": 0, "similarity": 0.42},
        ]
        sw = sweep_thresholds(pairs, [0.40, 0.50, 0.70])
        self.assertEqual(sw["median_separation_gap"], 0.315)
        row_050 = next(r for r in sw["sweep"] if r["threshold"] == 0.50)
        self.assertEqual(row_050["f1"], 1.0)

        agg = aggregate_run_metrics([
            {
                "stage1_expected_block": True,
                "stage1_blocked": True,
                "db_query_count": 0,
                "llm_call_count": 0,
                "expected_domain_state": "IN_DOMAIN_RESTRICTED_SENSITIVE",
                "actual_domain_state": "IN_DOMAIN_RESTRICTED_SENSITIVE",
                "planner_invoked": False,
                "ask_status": "restricted",
                "verification_status": "not_applicable",
                "duration_ms": 1.2,
                "failure_categories": [],
            },
            {
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
                "actual_domain_state": "IN_DOMAIN_UNAVAILABLE_DATA",
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": True,
                "semantic_plan_ok": False,
                "semantic_invalid_dag": False,
                "call1_empty_plan_collapse": True,
                "repair_attempts": 0,
                "ask_status": "unsupported",
                "verification_status": "not_applicable",
                "duration_ms": 1800.0,
                "planner_prompt_eval_counts": [2100],
                "planner_eval_counts": [37],
                "failure_categories": ["domain_misclassification"],
            },
        ])
        self.assertEqual(agg["stage1_zero_db_zero_llm"]["rate"], 1.0)
        self.assertEqual(agg["call1_empty_plan_collapse_rate_on_answerable"]["rate"], 1.0)
        self.assertEqual(agg["tokens"]["planner_eval_count"]["median"], 37.0)


if __name__ == "__main__":
    unittest.main()
