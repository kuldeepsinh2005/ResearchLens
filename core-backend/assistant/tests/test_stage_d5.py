"""Focused regression tests for Stage D-5 (LLM understanding, answer generation & verification).

Uses strictly mocked LLM responses — zero dependency on a live Ollama server.
"""

from __future__ import annotations

import time
from unittest.mock import patch
import uuid

from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from assistant.agent import run_agent_ask
from assistant.answer_generator import synthesize_and_verify_answer
from assistant.answer_verifier import build_deterministic_answer, verify_generated_answer
from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.evidence_builder import build_evidence_bundle
from assistant.intent_summary import PlanExecutionSummary
from assistant.query_spec import (
    _empty_spec,
    _query_spec_few_shot_examples,
    build_query_spec_prompt,
    compile_query_spec_to_plan,
    plan_with_query_spec,
)
from assistant.session_context import ValidatedConversationContext
from assistant.types import CallerScope, OperationType


class TestStageD5QuerySpecAndPlanner(SimpleTestCase):
    def test_issue_a_compare_rejects_conflicting_filters_and_allows_shared_filters(self):
        scope = CallerScope(mode="PUBLIC")

        # Literal redundant year filter conflicts with compare on publication_year
        bad_lit = _empty_spec(
            intent="compare",
            target_entity="Publication",
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025}],
            compare={
                "mode": "side_by_side",
                "left": {"field": "publication_year", "value": 2025},
                "right": {"field": "publication_year", "value": 2024},
            },
        )
        with self.assertRaises(QueryPlanValidationError) as ctx:
            compile_query_spec_to_plan(bad_lit, caller_scope=scope)
        self.assertIn("filters[0]", str(ctx.exception))

        # Relative temporal filter on publication_year / publication_date also conflicts
        bad_rel = _empty_spec(
            intent="compare",
            target_entity="Publication",
            filters=[{
                "kind": "relative_date",
                "field": "publication_date",
                "op": "gte",
                "amount": 1,
                "unit": "years",
                "direction": "past",
            }],
            compare={
                "mode": "side_by_side",
                "left": {"field": "publication_year", "value": 2025},
                "right": {"field": "publication_year", "value": 2024},
            },
        )
        with self.assertRaises(QueryPlanValidationError):
            compile_query_spec_to_plan(bad_rel, caller_scope=scope)

        # Non-compared shared filter (venue_type=JOURNAL) still compiles cleanly!
        good_shared = _empty_spec(
            intent="compare",
            target_entity="Publication",
            filters=[{"kind": "literal", "field": "venue_type", "op": "eq", "value": "JOURNAL"}],
            compare={
                "mode": "side_by_side",
                "left": {"field": "publication_year", "value": 2025},
                "right": {"field": "publication_year", "value": 2024},
            },
        )
        compiled = compile_plan(compile_query_spec_to_plan(good_shared, caller_scope=scope), caller_scope=scope)
        self.assertIn(OperationType.COMPARE, [n.op_type for n in compiled.nodes])
        self.assertEqual(
            [n.args["field"] for n in compiled.nodes if n.op_type == OperationType.FILTER],
            ["venue_type", "publication_year", "publication_year"],
        )

    def test_issue_b_c_d_prompt_examples_and_general_rules(self):
        examples = _query_spec_few_shot_examples()
        yn_examples = [ex for ex in examples if ex["spec"].get("expected_answer_shape") == "yes_no"]
        self.assertGreaterEqual(len(yn_examples), 1)
        yn_raw = compile_query_spec_to_plan(yn_examples[0]["spec"], caller_scope=CallerScope(mode="PUBLIC"))
        compile_plan(yn_raw, caller_scope=CallerScope(mode="PUBLIC"))

        prompt = build_query_spec_prompt()
        self.assertIn("unusual", prompt.lower())
        self.assertIn("Follow-ups", prompt)
        self.assertIn("NEVER duplicate it in filters[]", prompt)
        self.assertIn("never emit query=''", prompt)

    @override_settings(ASSISTANT_V2_PLANNER_MODE="query_spec")
    def test_issue_e_repeated_blank_subject_returns_missing_entity_reference_and_clarifies(self):
        blank_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": ""}],
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025}],
        )
        # Repeated blank entity stops with error_code='missing_entity_reference'
        with patch("assistant.query_spec.call_ollama_query_spec", side_effect=[blank_spec, blank_spec]) as m_qs:
            out = plan_with_query_spec(
                question="Show publications for that person.",
                context=ValidatedConversationContext(),
                caller_scope=CallerScope(mode="PUBLIC"),
                trusted_uuids=frozenset(),
                deadline_monotonic=time.monotonic() + 30.0,
            )
        self.assertEqual(m_qs.call_count, 2)
        self.assertEqual(out.error_code, "missing_entity_reference")

        # Full agent returns safe clarification_required (not HTTP 500 or failed loop)
        with patch("assistant.query_spec.call_ollama_query_spec", side_effect=[blank_spec, blank_spec]):
            res = run_agent_ask(question="Show publications for that person.", validated_context=ValidatedConversationContext())
        self.assertEqual(res["http_status"], 200)
        self.assertEqual(res["body"]["status"], "clarification_required")
        self.assertEqual(res["body"]["error_code"], "missing_entity_reference")
        self.assertIsNotNone(res["body"]["clarification"]["message"])

        # Recovering on repair by dropping blank subject succeeds cleanly
        good_spec = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[],
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025}],
            include_related_faculty=True,
        )
        with patch("assistant.query_spec.call_ollama_query_spec", side_effect=[blank_spec, good_spec]):
            ok_out = plan_with_query_spec(
                question="List 2025 publications and name faculty.",
                context=ValidatedConversationContext(),
                caller_scope=CallerScope(mode="PUBLIC"),
                trusted_uuids=frozenset(),
                deadline_monotonic=time.monotonic() + 30.0,
            )
        self.assertEqual(ok_out.status, "ok")
        self.assertTrue(ok_out.include_related_faculty)


class TestStageD5AnswerGeneratorAndVerifier(SimpleTestCase):
    def test_answer_generator_passes_recent_context_and_partial_error_code(self):
        ask_body = {
            "status": "partial_data",
            "error_code": "scan_incomplete",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 12, "rows": [{"count": 12}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "notes": ["scan_incomplete", "total_count_is_lower_bound"]},
            "warnings": ["scan_incomplete", "total_count_is_lower_bound"],
        }
        bundle = build_evidence_bundle(ask_body)
        captured: dict = {}

        def _fake(**kwargs):
            captured.update(kwargs)
            return {"segments": [{"text": "There are at least 12 publications (incomplete scan).", "citations": []}], "limitations_note": None}, {}

        with patch("assistant.answer_generator.call_ollama_chat_json", side_effect=_fake):
            ver, _ = synthesize_and_verify_answer(
                question="What about 2025?",
                ask_body=ask_body,
                bundle=bundle,
                remaining_deadline_s=20.0,
                recent_context={
                    "last_user_question": "How many papers did Dr. Sample publish?",
                    "last_verified_summary": "Result: 20 (unique publications).",
                },
            )
        self.assertEqual(ver.verification_status, "verified")
        self.assertEqual(captured["user_payload"]["error_code"], "scan_incomplete")
        self.assertEqual(captured["user_payload"]["recent_context"]["last_user_question"], "How many papers did Dr. Sample publish?")
        self.assertIn("Arabic digits", captured["system_prompt"])

    def test_v1_aggregate_approved_and_raw_count_cue_verification(self):
        agg_app = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 20, "rows": [{"count": 20}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "association_scope": "APPROVED_FACULTY"},
        }
        b_app = build_evidence_bundle(agg_app)
        # Truthful "20 approved publications" passes!
        ok_app = verify_generated_answer(
            raw_output={"segments": [{"text": "There are 20 approved publications.", "citations": []}]},
            bundle=b_app,
            ask_body=agg_app,
        )
        self.assertEqual(ok_app.verification_status, "verified", msg=ok_app.issues)
        # Wrong count "19 approved publications" still rejected!
        bad_num = verify_generated_answer(
            raw_output={"segments": [{"text": "There are 19 approved publications.", "citations": []}]},
            bundle=b_app,
            ask_body=agg_app,
        )
        self.assertEqual(bad_num.verification_status, "fallback_deterministic")
        # Claiming "20 raw publications" on APPROVED_FACULTY scope still rejected!
        bad_scope = verify_generated_answer(
            raw_output={"segments": [{"text": "There are 20 raw publications.", "citations": []}]},
            bundle=b_app,
            ask_body=agg_app,
        )
        self.assertEqual(bad_scope.verification_status, "fallback_deterministic")

        # Raw scope allows "20 raw publications" and rejects "20 approved publications"
        agg_raw = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 20, "rows": [{"count": 20}]},
            "provenance": {"count_unit": "LISTED_AUTHOR_SLOTS", "association_scope": "RAW_WITH_APPROVED"},
        }
        b_raw = build_evidence_bundle(agg_raw)
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "There are 20 raw publications.", "citations": []}]},
                bundle=b_raw,
                ask_body=agg_raw,
            ).verification_status,
            "verified",
        )
        self.assertEqual(
            verify_generated_answer(
                raw_output={"segments": [{"text": "There are 20 approved publications.", "citations": []}]},
                bundle=b_raw,
                ask_body=agg_raw,
            ).verification_status,
            "fallback_deterministic",
        )

    def test_v2_grouped_result_by_id_matches_enriched_labels_strictly(self):
        grp_ask = {
            "status": "ok",
            "result_type": "GroupedResult",
            "data": {
                "entity_name": "FacultyProfile",
                "group_by_fields": ["id"],
                "rows": [
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Alice One", "count": 5},
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Bob Two", "count": 1},
                ],
                "total_count": 2,
            },
            "provenance": {"actual_count": 2},
        }
        b_grp = build_evidence_bundle(grp_ask)
        # Matching row label -> row count passes
        ok_grp = verify_generated_answer(
            raw_output={"segments": [{"text": "Alice One has 5 publications.\nBob Two has 1 publication.", "citations": []}]},
            bundle=b_grp,
            ask_body=grp_ask,
        )
        self.assertEqual(ok_grp.verification_status, "verified", msg=ok_grp.issues)
        # Swapped count (claiming Alice One has 1, which belongs only to Bob Two) MUST fail!
        bad_grp = verify_generated_answer(
            raw_output={"segments": [{"text": "Alice One has 1 publication.", "citations": []}]},
            bundle=b_grp,
            ask_body=grp_ask,
        )
        self.assertEqual(bad_grp.verification_status, "fallback_deterministic")

    def test_v3_comparison_operands_labeled_fallback_and_tie_disclosure(self):
        cmp_ask = {
            "status": "ok",
            "result_type": "ComparisonResult",
            "data": {
                "comparison": {"mode": "side_by_side", "left": 10, "right": 7, "value": {"left": 10, "right": 7}},
                "total_count": 1,
            },
            "provenance": {"applied_filter_years": [2024, 2025]},
        }
        b_cmp = build_evidence_bundle(cmp_ask)
        s_cmp = PlanExecutionSummary(
            intent="compare",
            compare_mode="side_by_side",
            compare_left="publication_year=2025",
            compare_right="publication_year=2024",
            expected_answer_shape="comparison",
        )
        # Missing right operand (7) fails fulfilment check
        bad_cmp = verify_generated_answer(
            raw_output={"segments": [{"text": "In 2025 there were 10 publications.", "citations": []}]},
            bundle=b_cmp,
            ask_body=cmp_ask,
            plan_summary=s_cmp,
        )
        self.assertEqual(bad_cmp.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_comparison_operand" for i in bad_cmp.issues))
        # Deterministic fallback prints explicit labels + difference
        self.assertIn("publication_year=2025 = 10", bad_cmp.answer)
        self.assertIn("publication_year=2024 = 7", bad_cmp.answer)
        self.assertIn("+3", bad_cmp.answer)

        # Both operands pass
        good_cmp = verify_generated_answer(
            raw_output={"segments": [{"text": "There were 10 publications in 2025 compared to 7 in 2024.", "citations": []}]},
            bundle=b_cmp,
            ask_body=cmp_ask,
            plan_summary=s_cmp,
        )
        self.assertEqual(good_cmp.verification_status, "verified", msg=good_cmp.issues)

        # Rank-1 tie omitting one tied entity fails
        tie_ask = {
            "status": "ok",
            "result_type": "RankedResult",
            "data": {
                "entity_name": "FacultyProfile",
                "group_by_fields": ["id"],
                "rows": [
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Dr. Alpha Rao", "count": 4, "rank": 1},
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Prof. Beta Joshi", "count": 4, "rank": 1},
                ],
                "total_count": 2,
            },
            "provenance": {"actual_count": 2, "requested_count": 1},
        }
        b_tie = build_evidence_bundle(tie_ask)
        s_tie = PlanExecutionSummary(intent="rank", requested_k=1, include_ties=True)
        bad_tie = verify_generated_answer(
            raw_output={"segments": [{"text": "Dr. Alpha Rao is ranked 1 with 4 publications [F1].", "citations": ["F1"]}]},
            bundle=b_tie,
            ask_body=tie_ask,
            plan_summary=s_tie,
        )
        self.assertEqual(bad_tie.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_tied_rank_entity" for i in bad_tie.issues))
        good_tie = verify_generated_answer(
            raw_output={"segments": [{"text": "Dr. Alpha Rao [F1] and Prof. Beta Joshi [F2] are tied at rank 1 with 4 publications each.", "citations": ["F1", "F2"]}]},
            bundle=b_tie,
            ask_body=tie_ask,
            plan_summary=s_tie,
        )
        self.assertEqual(good_tie.verification_status, "verified", msg=good_tie.issues)

    def test_relationship_summary_there_are_total_count(self):
        rel_ask = {
            "status": "ok",
            "result_type": "RelationshipSet",
            "data": {
                "entity_name": "FacultyProfile",
                "rows": [
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Partner One", "hop_distance": 1, "raw_count": 4, "approved_count": 1},
                ],
                "total_count": 24,
            },
            "provenance": {"actual_count": 1, "truncated": True},
        }
        b_rel = build_evidence_bundle(rel_ask)
        ver = verify_generated_answer(
            raw_output={"segments": [{"text": "There are 24 matching collaborators in total (truncated sample shown).", "citations": []}]},
            bundle=b_rel,
            ask_body=rel_ask,
        )
        self.assertEqual(ver.verification_status, "verified", msg=ver.issues)


class TestStageD5SecurityAndInternalFields(TestCase):
    @override_settings(ASSISTANT_V2_PLANNER_MODE="query_spec")
    def test_internal_recent_context_not_exposed_in_api_response(self):
        client = APIClient()
        spec = _empty_spec(intent="count", target_entity="Publication", count_unit="UNIQUE_PUBLICATIONS")
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec), \
             patch("assistant.answer_generator.call_ollama_chat_json", return_value=({"segments": [{"text": "There are 0 publications.", "citations": []}], "limitations_note": None}, {})):
            resp = client.post("/api/v1/assistant/v2/ask/", {"question": "How many papers?"}, format="json")
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("_recent_context", resp.data)
        self.assertNotIn("_plan_execution_summary", resp.data)
        self.assertNotIn("_context_entities", resp.data)
