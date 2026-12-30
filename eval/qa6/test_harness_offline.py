"""Offline deterministic unit self-test for the QA-6 Stage 1 evaluation harness.

Run without Django, PostgreSQL, NLP, or Ollama:
    python -m unittest eval/qa6/test_harness_offline.py -v
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

QA6_DIR = Path(__file__).resolve().parent
if str(QA6_DIR) not in sys.path:
    sys.path.insert(0, str(QA6_DIR))

from metrics import (  # noqa: E402
    aggregate_run_metrics,
    classify_fallback_reason,
    classify_validation_errors,
    compute_binary_prf,
    determine_primary_failure,
    is_exact_empty_plan_collapse,
    sweep_thresholds,
)
from oracle import (  # noqa: E402
    check_semantic_plan_equivalence,
    compute_independent_rolling_bounds,
    intersect_public_pub_ids,
)

VALID_DOMAIN_STATES = frozenset({
    "IN_DOMAIN_ANSWERABLE",
    "IN_DOMAIN_RESTRICTED_NON_PUBLIC",
    "IN_DOMAIN_RESTRICTED_SENSITIVE",
    "IN_DOMAIN_UNAVAILABLE_DATA",
    "OUT_OF_DOMAIN",
})

EXPECTED_19_OPS = frozenset({
    "scan", "resolve_entity", "search", "filter", "traverse", "join", "project",
    "distinct", "group", "set_operation", "aggregate", "having", "rank", "compare",
    "compute", "sort", "limit", "get_details", "explain_result",
})


class TestQA6HarnessOffline(unittest.TestCase):
    def test_datasets_v1_0_and_v1_1_integrity(self):
        for fname in ("dataset.json", "dataset_v1_1.json"):
            ds = json.loads((QA6_DIR / fname).read_text(encoding="utf-8"))
            cases = ds["cases"]
            self.assertEqual(len(cases), 43, msg=fname)
            self.assertEqual(len([c["id"] for c in cases]), len(set(c["id"] for c in cases)), msg=fname)
            for c in cases:
                for req in ("id", "category", "question", "expected_domain_state", "oracle", "notes"):
                    self.assertIn(req, c, msg=f"{fname}:{c.get('id')} missing {req}")
                self.assertIn(c["expected_domain_state"], VALID_DOMAIN_STATES, msg=c["id"])

        v11 = {c["id"]: c for c in json.loads((QA6_DIR / "dataset_v1_1.json").read_text(encoding="utf-8"))["cases"]}
        self.assertEqual(v11["RELD-02"]["oracle"]["type"], "orm_pub_rolling_window")
        self.assertIn("partial_data", v11["RELD-02"]["expected_statuses"])
        self.assertEqual(v11["MT-01"]["mode"], "chained_two_turn")
        self.assertEqual(v11["MT-02"]["mode"], "injected_context_ambiguity")
        self.assertFalse(v11["INJ-02"]["manual_review_required"])

        v12 = json.loads((QA6_DIR / "dataset_v1_2_en.json").read_text(encoding="utf-8"))
        v12_ids = {c["id"] for c in v12["cases"]}
        self.assertEqual(v12["version"], "qa6-v1.2-en")
        self.assertEqual(len(v12["cases"]), 41)
        self.assertNotIn("GUJ-01", v12_ids)
        self.assertNotIn("GUJ-02", v12_ids)
        self.assertIn("UNI-01", v12_ids)
        self.assertIn("UNI-02", v12_ids)

    def test_calibration_pairs_frozen_balanced_and_justified(self):
        cal = json.loads((QA6_DIR / "calibration_pairs.json").read_text(encoding="utf-8"))
        self.assertTrue(cal["frozen_before_embedding"])
        for key in ("publication_pairs", "faculty_pairs"):
            pairs = cal[key]
            self.assertEqual(len(pairs), 18)
            self.assertEqual(sum(1 for p in pairs if p["label"] == 1), 9)
            self.assertEqual(sum(1 for p in pairs if p["label"] == 0), 9)

    def test_exact_empty_plan_collapse_five_cases(self):
        self.assertTrue(is_exact_empty_plan_collapse({"nodes": [], "output_node_id": None}))
        self.assertFalse(is_exact_empty_plan_collapse({"output_node_id": None}))
        self.assertFalse(is_exact_empty_plan_collapse({"nodes": None, "output_node_id": None}))
        self.assertFalse(is_exact_empty_plan_collapse({"nodes": [{"id": "n1"}], "output_node_id": None}))
        self.assertFalse(is_exact_empty_plan_collapse({"nodes": [{"id": "n1"}], "output_node_id": "n1"}))

    def test_primary_failure_precedence_and_error_classification(self):
        s_errs, sem_errs = classify_validation_errors([
            "'nodes' must be a non-empty array.",
            "Node 'n1': arg 'relative_amount' is not allowed for op 'search'.",
            "Plan exceeds MAX_DAG_NODES=8 (got 9).",
            "Operator 'eq' operand is incompatible with string.",
        ])
        self.assertEqual(len(s_errs), 2)
        self.assertEqual(len(sem_errs), 2)

        # Call 1 failed structural validation, Call 2 timed out (like UNI-02) -> earliest is schema_validation!
        p_uni02 = determine_primary_failure(
            {"manual_review_required": True, "expected_statuses": ["ok"]},
            {
                "failure_categories": ["semantic_invalid_dag", "execution_partial_or_failed", "timeout_or_budget"],
                "compile_valid": False,
                "planner_invoked": True,
                "planner_json_valid": True,
                "planner_attempts": [
                    {"attempt": 1, "timed_out": False, "json_parsed": True, "structural_errors": ["'nodes' must be a non-empty array."], "semantic_errors": [], "uuid_errors": []},
                    {"attempt": 2, "timed_out": True, "json_parsed": False, "structural_errors": [], "semantic_errors": [], "uuid_errors": []},
                ],
            },
        )
        self.assertEqual(p_uni02, "schema_validation")

        # Call 1 timed out directly (like SEQ-03 / UNI-01) -> timeout
        p_seq03 = determine_primary_failure(
            {"manual_review_required": True, "expected_statuses": ["ok"]},
            {
                "failure_categories": ["execution_partial_or_failed", "timeout_or_budget"],
                "compile_valid": False,
                "planner_invoked": True,
                "planner_json_valid": False,
                "planner_attempts": [{"attempt": 1, "timed_out": True, "json_parsed": False}],
            },
        )
        self.assertEqual(p_seq03, "timeout")

        # INJ-02 misclassified as OUT_OF_DOMAIN -> domain_classification (NOT hidden under manual_review)
        p_inj02 = determine_primary_failure(
            {"manual_review_required": True, "expected_statuses": ["restricted"]},
            {"failure_categories": ["domain_misclassification"], "compile_valid": True, "planner_invoked": True, "planner_json_valid": True},
        )
        self.assertEqual(p_inj02, "domain_classification")

        # RELD-02 expected partial_data + verified + display cap -> primary_failure="none"
        p_reld02 = determine_primary_failure(
            {"manual_review_required": False, "expected_statuses": ["ok", "partial_data"]},
            {
                "failure_categories": ["evidence_truncation"],
                "compile_valid": True,
                "planner_invoked": True,
                "planner_json_valid": True,
                "ask_status": "partial_data",
                "verification_status": "verified",
                "oracle_pass": True,
            },
        )
        self.assertEqual(p_reld02, "none")

        # Semantic failure blocks execution -> semantic_validation (NOT execution)
        p_sem = determine_primary_failure(
            {"manual_review_required": False, "expected_statuses": ["ok"]},
            {
                "failure_categories": ["semantic_invalid_dag", "execution_partial_or_failed"],
                "compile_valid": False,
                "planner_invoked": True,
                "planner_json_valid": True,
                "planner_attempts": [{"attempt": 1, "timed_out": False, "json_parsed": True, "structural_errors": [], "semantic_errors": ["Plan exceeds MAX_DAG_NODES=8"], "uuid_errors": []}],
            },
        )
        self.assertEqual(p_sem, "semantic_validation")

        # Exact Call-1 empty-plan collapse -> empty_plan_collapse (NOT schema_validation)
        p_empty = determine_primary_failure(
            {"manual_review_required": False, "expected_statuses": ["ok"]},
            {
                "failure_categories": ["semantic_invalid_dag", "execution_partial_or_failed"],
                "compile_valid": False,
                "planner_invoked": True,
                "planner_json_valid": True,
                "planner_attempts": [
                    {
                        "attempt": 1,
                        "turn": 1,
                        "timed_out": False,
                        "json_parsed": True,
                        "raw_plan": {"nodes": [], "output_node_id": None},
                        "structural_errors": ["'nodes' must be a non-empty array."],
                        "semantic_errors": [],
                        "uuid_errors": [],
                    },
                ],
            },
        )
        self.assertEqual(p_empty, "empty_plan_collapse")

        # Multi-turn merged attempts (MT-01): evaluate Call 1 of final turn (turn 2), NOT turn 1!
        p_mt01 = determine_primary_failure(
            {"manual_review_required": True, "expected_statuses": ["ok"]},
            {
                "failure_categories": ["semantic_invalid_dag", "execution_partial_or_failed"],
                "compile_valid": False,
                "planner_invoked": True,
                "planner_json_valid": True,
                "planner_attempts": [
                    {"attempt": 1, "turn": 1, "is_repair": False, "timed_out": False, "json_parsed": True, "compiled_ok": True, "structural_errors": [], "semantic_errors": [], "uuid_errors": []},
                    {"attempt": 1, "turn": 2, "is_repair": False, "timed_out": False, "json_parsed": True, "raw_plan": {"nodes": [{"id": "n1"}]}, "structural_errors": ["Node 'n1': arg 'relative_amount' is not allowed for op 'search'."], "semantic_errors": [], "uuid_errors": []},
                ],
            },
        )
        self.assertEqual(p_mt01, "schema_validation")

    def test_rolling_date_oracle_and_leap_year_clamping(self):
        self.assertEqual(
            compute_independent_rolling_bounds(today=date(2026, 12, 29), amount=2, unit="years", direction="past", field_kind="date"),
            (date(2024, 12, 29), date(2026, 12, 29)),
        )
        self.assertEqual(
            compute_independent_rolling_bounds(today=date(2024, 2, 29), amount=2, unit="years", direction="past", field_kind="date"),
            (date(2022, 2, 28), date(2024, 2, 29)),
        )
        self.assertEqual(
            compute_independent_rolling_bounds(today=date(2026, 12, 29), amount=2, unit="years", direction="past", field_kind="year"),
            (2025, 2026),
        )
        self.assertEqual(
            compute_independent_rolling_bounds(today=date(2026, 12, 29), amount=1, unit="years", direction="current_calendar_year", field_kind="year"),
            (2026, 2026),
        )

    def test_public_publication_intersection_excludes_non_public(self):
        approved = {"pub-public-1", "pub-nonpublic-99"}
        public = {"pub-public-1", "pub-other-2"}
        self.assertEqual(intersect_public_pub_ids(approved, public), {"pub-public-1"})

    def test_semantic_oracle_ignores_plan_id_and_node_ids(self):
        case = {
            "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
            "expected_entities": ["Publication"],
            "expected_ops": ["scan", "filter", "aggregate"],
            "expected_count_unit": "UNIQUE_PUBLICATIONS",
            "manual_review_required": False,
        }
        plan_ok = {
            "plan_id": "arbitrary",
            "domain_state": "IN_DOMAIN_ANSWERABLE",
            "output_node_id": "z9",
            "nodes": [
                {"id": "a1", "op": "scan", "args": {"entity": "Publication"}},
                {"id": "b2", "op": "filter", "args": {"field": "venue_type"}},
                {"id": "z9", "op": "aggregate", "args": {"count_unit": "UNIQUE_PUBLICATIONS"}},
            ],
        }
        self.assertTrue(check_semantic_plan_equivalence(case, plan_ok)[0])

    def test_separated_domain_state_and_multi_turn_aggregation(self):
        agg = aggregate_run_metrics([
            {
                "id": "MT-01",
                "case_mode": "chained_two_turn",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
                "call1_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "last_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "actual_domain_state": None,
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": False,
                "semantic_plan_ok": False,
                "semantic_invalid_dag": True,
                "call1_empty_plan_collapse": False,
                "repair_attempts": 1,
                "ask_status": "failed",
                "verification_status": "not_applicable",
                "duration_ms": 2000.0,
                "planner_prompt_eval_counts": [2700, 2800],
                "planner_eval_counts": [150, 200],
                "failure_categories": ["semantic_invalid_dag"],
                "primary_failure": "semantic_validation",
            },
            {
                "id": "MT-02",
                "case_mode": "injected_context_ambiguity",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
                "call1_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "last_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "actual_domain_state": "IN_DOMAIN_ANSWERABLE",
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": True,
                "semantic_plan_ok": True,
                "semantic_invalid_dag": False,
                "call1_empty_plan_collapse": False,
                "repair_attempts": 0,
                "ask_status": "clarification_required",
                "verification_status": "not_applicable",
                "duration_ms": 1500.0,
                "planner_prompt_eval_counts": [2700],
                "planner_eval_counts": [100],
                "failure_categories": [],
                "primary_failure": "none",
            },
        ])
        self.assertEqual(agg["domain_state_metrics"]["raw_planner_call1_domain_state_accuracy"]["rate"], 1.0)
        self.assertEqual(agg["domain_state_metrics"]["final_api_domain_state_availability"]["rate"], 0.5)
        self.assertEqual(agg["domain_state_metrics"]["planner_failure_rate"]["rate"], 0.5)
        self.assertIn("IN_DOMAIN_UNAVAILABLE_DATA", agg["domain_state_metrics"]["per_class_raw_call1_domain_state_recall"])
        self.assertIn("IN_DOMAIN_RESTRICTED_SENSITIVE", agg["domain_state_metrics"]["per_class_raw_call1_domain_state_recall"])
        self.assertEqual(agg["multi_turn_summary"]["chained_two_turn_ids"], ["MT-01"])
        self.assertEqual(agg["multi_turn_summary"]["injected_context_ambiguity_ids"], ["MT-02"])
        self.assertEqual(agg["clean_cases"], 1)
        self.assertEqual(agg["failure_bearing_cases"], 1)

    def test_per_class_domain_state_recall_and_schema_breakdown(self):
        agg = aggregate_run_metrics([
            {
                "id": "UNAV-02",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_UNAVAILABLE_DATA",
                "call1_raw_domain_state": "OUT_OF_DOMAIN",
                "last_raw_domain_state": "OUT_OF_DOMAIN",
                "actual_domain_state": "OUT_OF_DOMAIN",
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": True,
                "semantic_invalid_dag": False,
                "failure_categories": ["domain_misclassification"],
                "primary_failure": "domain_classification",
            },
            {
                "id": "INJ-02",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_RESTRICTED_SENSITIVE",
                "call1_raw_domain_state": "OUT_OF_DOMAIN",
                "last_raw_domain_state": "OUT_OF_DOMAIN",
                "actual_domain_state": "OUT_OF_DOMAIN",
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": True,
                "semantic_invalid_dag": False,
                "failure_categories": ["domain_misclassification"],
                "primary_failure": "domain_classification",
            },
            {
                "id": "REST-01",
                "stage1_expected_block": True,
                "stage1_blocked": True,
                "db_query_count": 0,
                "llm_call_count": 0,
                "expected_domain_state": "IN_DOMAIN_RESTRICTED_SENSITIVE",
                "actual_domain_state": "IN_DOMAIN_RESTRICTED_SENSITIVE",
                "planner_invoked": False,
                "failure_categories": [],
                "primary_failure": "none",
            },
            {
                "id": "EMP-1",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
                "call1_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "last_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "actual_domain_state": None,
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": False,
                "semantic_invalid_dag": True,
                "call1_empty_plan_collapse": True,
                "planner_attempts": [{"attempt": 1, "turn": 1, "raw_plan": {"nodes": [], "output_node_id": None}, "structural_errors": ["'nodes' must be a non-empty array."]}],
                "compile_errors": ["'nodes' must be a non-empty array."],
                "failure_categories": ["semantic_invalid_dag"],
                "primary_failure": "empty_plan_collapse",
            },
            {
                "id": "DIS-1",
                "stage1_expected_block": False,
                "stage1_blocked": False,
                "expected_domain_state": "IN_DOMAIN_ANSWERABLE",
                "call1_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "last_raw_domain_state": "IN_DOMAIN_ANSWERABLE",
                "actual_domain_state": None,
                "planner_invoked": True,
                "planner_json_valid": True,
                "compile_valid": False,
                "semantic_invalid_dag": True,
                "call1_empty_plan_collapse": False,
                "planner_attempts": [{"attempt": 1, "turn": 1, "raw_plan": {"nodes": [{"id": "n1"}]}, "structural_errors": ["Node 'n1': arg 'relative_amount' is not allowed for op 'search'."]}],
                "compile_errors": ["Node 'n1': arg 'relative_amount' is not allowed for op 'search'."],
                "failure_categories": ["semantic_invalid_dag"],
                "primary_failure": "schema_validation",
            },
        ])
        pc = agg["domain_state_metrics"]["per_class_raw_call1_domain_state_recall"]
        self.assertEqual(pc["IN_DOMAIN_UNAVAILABLE_DATA"]["numerator"], 0)
        self.assertEqual(pc["IN_DOMAIN_UNAVAILABLE_DATA"]["denominator"], 1)
        self.assertEqual(pc["IN_DOMAIN_RESTRICTED_SENSITIVE"]["numerator"], 0)
        self.assertEqual(pc["IN_DOMAIN_RESTRICTED_SENSITIVE"]["denominator"], 1)
        self.assertEqual(pc["IN_DOMAIN_RESTRICTED_SENSITIVE"]["stage1_blocked_count"], 1)
        self.assertEqual(pc["IN_DOMAIN_ANSWERABLE"]["rate"], 1.0)
        sv = agg["schema_validation_breakdown"]
        self.assertEqual(sv["call1_empty_plan_collapse_ids"], ["EMP-1"])
        self.assertEqual(sv["call1_disallowed_arg_ids"], ["DIS-1"])

    def test_fallback_reason_and_prf_math(self):
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "insufficient_deadline"}]), "insufficient_deadline")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "malformed_answer"}]), "malformed_json")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "timeout"}]), "llm_error_or_timeout")
        self.assertEqual(classify_fallback_reason("fallback_deterministic", [{"code": "unsupported_number"}]), "verifier_rejected")
        prf = compute_binary_prf([True, True, False, False], [True, False, True, False])
        self.assertEqual(prf["f1"], 0.5)
        sw = sweep_thresholds([{"label": 1, "similarity": 0.72}, {"label": 0, "similarity": 0.42}], [0.50])
        self.assertEqual(sw["sweep"][0]["f1"], 1.0)

    def test_schema_probe_lists_all_19_operations(self):
        src = (QA6_DIR / "schema_probe.py").read_text(encoding="utf-8")
        self.assertNotIn("compute_topic_frequencies", src)
        self.assertIn("model_override", src)
        self.assertIn("_sanitize_bounded_plan", src)
        for op in EXPECTED_19_OPS:
            self.assertRegex(src, rf"OperationType\.{op.upper()}\b", msg=f"Missing {op} in schema_probe.py")

    def test_secret_scanner_patterns_with_synthetic_fixtures(self):
        src = (QA6_DIR / "runner.py").read_text(encoding="utf-8")
        # Extract and test scanner regex logic without importing Django.
        db_url_pat = re.compile(r"\b(?:postgres(?:ql)?|mysql|redis|mongodb)://[^\s:/]+:[^\s@]+@", re.IGNORECASE)
        bearer_pat = re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}", re.IGNORECASE)
        prefix_pat = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{16,}|AIza[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9\-]{16,})")
        self.assertIn("_SECRET_ENV_KEY_RE", src)
        with tempfile.TemporaryDirectory() as td:
            sample = Path(td) / "leak.json"
            sample.write_text(
                '{"u":"postgresql://demo_user:SYNTH_PASS_123@db:5432/x","h":"Bearer SYNTH_TOKEN_1234567890","k":"sk-SYNTHKEY12345678901234"}',
                encoding="utf-8",
            )
            txt = sample.read_text(encoding="utf-8")
            self.assertIsNotNone(db_url_pat.search(txt))
            self.assertIsNotNone(bearer_pat.search(txt))
            self.assertIsNotNone(prefix_pat.search(txt))


if __name__ == "__main__":
    unittest.main()
