"""Focused regression tests for Stage D (D-1 through D-4).

Covers:
  - D-1: PlanExecutionSummary hand-off, expected_answer_shape validation, generator
    payload propagation, task-fulfillment verifier checks, trace redaction.
  - D-2: Server-reverified canonical entity labels, rejection of fake client keys,
    non-public UUID exclusion, single vs. multiple pronoun hints, bounded verified
    answer summary (including lower-bound/incomplete disclosures).
  - D-3: New group_count few-shot example, registry capability/unsupported contract
    clarity, prompt compaction checks.
  - D-4: Bounded SQL publication entity resolution (FTS/icontains/token/typo anchor),
    exact DOI/title precedence, unique >=3-token partial phrase, ambiguous multi-hit,
    short generic fragment safety, truncation safety, non-public invisibility.
"""

from __future__ import annotations

import json
import time
from unittest.mock import patch
import uuid

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from assistant.answer_generator import synthesize_and_verify_answer
from assistant.answer_verifier import build_deterministic_answer, verify_generated_answer
from assistant.compiler import QueryPlanValidationError, compile_plan
from assistant.entity_resolver import PUBLICATION_CANDIDATE_BUDGET, resolve_entity
from assistant.evidence_builder import build_evidence_bundle
from assistant.intent_summary import (
    EXPECTED_ANSWER_SHAPES,
    MAX_VERIFIED_SUMMARY_CHARS,
    PlanExecutionSummary,
    build_plan_summary_from_plan,
    build_verified_context_summary,
    enrich_plan_summary_with_execution,
)
from assistant.query_spec import (
    QUERY_SPEC_JSON_SCHEMA,
    _empty_spec,
    _query_spec_few_shot_examples,
    build_query_spec_prompt,
    compile_query_spec_to_plan,
)
from assistant.runtime_types import TrustedResolutionBinding
from assistant.session_context import (
    MAX_MESSAGE_CHARS,
    MAX_SUMMARY_CHARS,
    ContextValidationError,
    ValidatedConversationContext,
    build_next_conversation_context,
    build_untrusted_context_payload,
    enrich_next_conversation_context,
    reverify_context_uuids,
    validate_conversation_context,
)
from assistant.types import CallerScope, DomainState, OperationType, ResolutionOutcome
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import ApprovalStatus, Publication, PublicationAuthor


class TestStageD1IntentHandOff(SimpleTestCase):
    def test_expected_answer_shape_schema_and_validation(self):
        self.assertIn("expected_answer_shape", QUERY_SPEC_JSON_SCHEMA["properties"])
        # Remains optional for backward compatibility with older payloads.
        self.assertNotIn("expected_answer_shape", QUERY_SPEC_JSON_SCHEMA["required"])
        self.assertEqual(
            set(EXPECTED_ANSWER_SHAPES),
            {"list", "count", "yes_no", "table", "comparison", "explanation"},
        )
        scope = CallerScope(mode="PUBLIC")
        for shape in EXPECTED_ANSWER_SHAPES:
            spec = _empty_spec(intent="list", target_entity="Publication", expected_answer_shape=shape)
            raw = compile_query_spec_to_plan(spec, caller_scope=scope)
            compile_plan(raw, caller_scope=scope)

        bad = _empty_spec(intent="list", target_entity="Publication", expected_answer_shape="chart_png")
        with self.assertRaises(QueryPlanValidationError):
            compile_query_spec_to_plan(bad, caller_scope=scope)

    def test_plan_summary_preserves_literals_role_units_thresholds_without_raw_uuids(self):
        scope = CallerScope(mode="PUBLIC")
        fac_id = str(uuid.uuid4())
        fac_b = TrustedResolutionBinding("FacultyProfile", fac_id, ResolutionOutcome.EXACT, scope, "Dr. Sample Faculty")

        # 1. Faculty + topic + year + expected_answer_shape='yes_no'
        spec_topic = _empty_spec(
            intent="list",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": "Sample Faculty"}],
            topic_query="graph neural networks",
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025}],
            expected_answer_shape="yes_no",
            include_related_faculty=True,
        )
        cp_topic = compile_plan(compile_query_spec_to_plan(spec_topic, trusted_bindings=(fac_b,), caller_scope=scope), caller_scope=scope)
        s_topic = build_plan_summary_from_plan(cp_topic, raw_spec=spec_topic, trusted_bindings=(fac_b,))
        llm_dict = s_topic.to_llm_dict()
        self.assertEqual(llm_dict["topic_query"], "graph neural networks")
        self.assertEqual(llm_dict["filters"], [{"field": "publication_year", "op": "eq", "value": 2025}])
        self.assertEqual(llm_dict["expected_answer_shape"], "yes_no")
        self.assertTrue(llm_dict["include_related_faculty"])
        self.assertEqual(llm_dict["subjects"], ["FacultyProfile: Dr. Sample Faculty"])
        self.assertNotIn(fac_id, json.dumps(llm_dict))

        # 2. Author role + count_unit
        spec_role = _empty_spec(
            intent="count",
            target_entity="Publication",
            subject_entities=[{"entity": "FacultyProfile", "query": "Sample Faculty"}],
            relationship="approved_faculty",
            author_role="FIRST",
            count_unit="UNIQUE_PUBLICATIONS",
            expected_answer_shape="count",
        )
        cp_role = compile_plan(compile_query_spec_to_plan(spec_role, trusted_bindings=(fac_b,), caller_scope=scope), caller_scope=scope)
        s_role = build_plan_summary_from_plan(cp_role, raw_spec=spec_role, trusted_bindings=(fac_b,))
        self.assertEqual(s_role.author_role, "FIRST")
        self.assertEqual(s_role.count_unit, "UNIQUE_PUBLICATIONS")
        self.assertEqual(s_role.expected_answer_shape, "count")

        # 3. Co-author min_count/max_count (and safe compiled direction overwrites invalid request)
        spec_co = _empty_spec(
            intent="relationship",
            target_entity="FacultyProfile",
            subject_entities=[{"entity": "FacultyProfile", "query": "Sample Faculty"}],
            relationship="coauthored_with",
            relationship_direction="forward",
            min_count=2,
            max_count=5,
        )
        cp_co = compile_plan(compile_query_spec_to_plan(spec_co, trusted_bindings=(fac_b,), caller_scope=scope), caller_scope=scope)
        s_co = build_plan_summary_from_plan(cp_co, raw_spec=spec_co, trusted_bindings=(fac_b,))
        self.assertEqual(s_co.relationship_direction, "symmetric")
        self.assertEqual(s_co.min_count, 2)
        self.assertEqual(s_co.max_count, 5)

        # 4. Group/rank metadata
        spec_grp = _empty_spec(
            intent="rank",
            target_entity="Publication",
            filters=[{"kind": "literal", "field": "publication_year", "op": "eq", "value": 2025}],
            relationship="approved_faculty",
            group_by=["id"],
            requested_k=3,
            descending=True,
            include_ties=True,
            expected_answer_shape="table",
        )
        cp_grp = compile_plan(compile_query_spec_to_plan(spec_grp, caller_scope=scope), caller_scope=scope)
        s_grp = build_plan_summary_from_plan(cp_grp, raw_spec=spec_grp)
        self.assertEqual(s_grp.group_by, ("id",))
        self.assertEqual(s_grp.requested_k, 3)
        self.assertTrue(s_grp.include_ties)
        self.assertEqual(s_grp.expected_answer_shape, "table")

    def test_answer_generator_receives_plan_summary_and_context_entities(self):
        ask_body = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 4, "rows": [{"count": 4}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "applied_filter_years": [2025]},
        }
        bundle = build_evidence_bundle(ask_body)
        summary = enrich_plan_summary_with_execution(
            PlanExecutionSummary(
                intent="count",
                target_entity="Publication",
                topic_query="federated learning",
                filters=({"field": "publication_year", "op": "eq", "value": 2025},),
                author_role="FIRST",
                count_unit="UNIQUE_PUBLICATIONS",
                expected_answer_shape="yes_no",
            ),
            ask_body=ask_body,
            bundle=bundle,
        )
        captured: dict = {}

        def _fake_chat(**kwargs):
            captured.update(kwargs)
            return {"segments": [{"text": "Yes, there are 4 matching publications in 2025.", "citations": []}], "limitations_note": None}, {}

        with patch("assistant.answer_generator.call_ollama_chat_json", side_effect=_fake_chat):
            ver, _ = synthesize_and_verify_answer(
                question="Did they publish on federated learning in 2025?",
                ask_body=ask_body,
                bundle=bundle,
                remaining_deadline_s=20.0,
                plan_summary=summary,
                context_entities=({"id": str(uuid.uuid4()), "entity": "FacultyProfile", "label": "Dr. Sample Faculty"},),
            )
        self.assertEqual(ver.verification_status, "verified")
        ps = captured["user_payload"]["plan_summary"]
        self.assertEqual(ps["topic_query"], "federated learning")
        self.assertEqual(ps["expected_answer_shape"], "yes_no")
        self.assertEqual(ps["author_role"], "FIRST")
        self.assertEqual(ps["applied_filter_years"], [2025])
        # context_entities omits raw UUIDs
        ctx_ents = captured["user_payload"]["context_entities"]
        self.assertEqual(ctx_ents, [{"entity": "FacultyProfile", "label": "Dr. Sample Faculty"}])

    def test_verifier_task_fulfillment_checks(self):
        # A. yes_no polarity checks (positive match must not open with 'No')
        pos_ask = {
            "status": "ok",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 2, "rows": [{"count": 2}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS"},
        }
        b_pos = build_evidence_bundle(pos_ask)
        s_yn = PlanExecutionSummary(intent="count", expected_answer_shape="yes_no")

        bad_yn = verify_generated_answer(
            raw_output={"segments": [{"text": "No, there are 2 publications.", "citations": []}]},
            bundle=b_pos,
            ask_body=pos_ask,
            plan_summary=s_yn,
        )
        self.assertEqual(bad_yn.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "yes_no_polarity_contradiction" for i in bad_yn.issues))
        self.assertTrue(bad_yn.answer.startswith("Yes —"))

        # Empty complete query under yes_no returns explicit "No —"
        empty_ask = {"status": "empty", "error_code": None, "result_type": "RecordSet", "data": None}
        empty_det = build_deterministic_answer(empty_ask, build_evidence_bundle(empty_ask), plan_summary=s_yn)
        self.assertTrue(empty_det.startswith("No —"))

        # Incomplete empty query under yes_no returns "Inconclusive —"
        nf_ask = {"status": "empty", "error_code": "not_found", "result_type": "ResolutionResult", "data": None}
        nf_det = build_deterministic_answer(nf_ask, build_evidence_bundle(nf_ask), plan_summary=s_yn)
        self.assertTrue(nf_det.startswith("Inconclusive —"))

        # B. table shape rejects 3+ grouped rows collapsed into one line of prose
        #    (RankedResult carries [F1]/[F2]/[F3] entity citations; GroupedResult intentionally has none)
        grp_ask = {
            "status": "ok",
            "result_type": "RankedResult",
            "data": {
                "entity_name": "FacultyProfile",
                "group_by_fields": ["id"],
                "rows": [
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Alice One", "count": 5, "rank": 1},
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Bob Two", "count": 3, "rank": 2},
                    {"FacultyProfile.id": str(uuid.uuid4()), "FacultyProfile.full_name": "Carol Three", "count": 1, "rank": 3},
                ],
                "total_count": 3,
            },
            "provenance": {"actual_count": 3},
        }
        b_grp = build_evidence_bundle(grp_ask)
        s_tbl = PlanExecutionSummary(intent="group_count", group_by=("id",), expected_answer_shape="table")
        bad_tbl = verify_generated_answer(
            raw_output={"segments": [{"text": "Alice One has 5 [F1]. Bob Two has 3 [F2]. Carol Three has 1 [F3].", "citations": ["F1", "F2", "F3"]}]},
            bundle=b_grp,
            ask_body=grp_ask,
            plan_summary=s_tbl,
        )
        self.assertEqual(bad_tbl.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_table_format" for i in bad_tbl.issues), msg=bad_tbl.issues)

        good_tbl = verify_generated_answer(
            raw_output={"segments": [{"text": "Publication counts:\n- Alice One: 5 [F1]\n- Bob Two: 3 [F2]\n- Carol Three: 1 [F3]", "citations": ["F1", "F2", "F3"]}]},
            bundle=b_grp,
            ask_body=grp_ask,
            plan_summary=s_tbl,
        )
        self.assertEqual(good_tbl.verification_status, "verified", msg=good_tbl.issues)

        # C. include_related_faculty rejects omitting faculty names when present in evidence
        attr_ask = {
            "status": "ok",
            "result_type": "RecordSet",
            "data": {
                "entity_name": "Publication",
                "rows": [
                    {"Publication.id": str(uuid.uuid4()), "Publication.title": "Sample Paper", "Publication.publication_year": 2025, "approved_faculty_names": ["Dr. Sample Faculty"]},
                ],
                "total_count": 1,
            },
            "provenance": {"actual_count": 1},
        }
        b_attr = build_evidence_bundle(attr_ask)
        s_attr = PlanExecutionSummary(intent="list", include_related_faculty=True)
        bad_attr = verify_generated_answer(
            raw_output={"segments": [{"text": "Sample Paper was published in 2025 [P1].", "citations": ["P1"]}]},
            bundle=b_attr,
            ask_body=attr_ask,
            plan_summary=s_attr,
        )
        self.assertEqual(bad_attr.verification_status, "fallback_deterministic")
        self.assertTrue(any(i["code"] == "missing_requested_attribution" for i in bad_attr.issues))


class TestStageD3QuerySpecPrompt(SimpleTestCase):
    def test_group_count_example_and_registry_capabilities(self):
        examples = _query_spec_few_shot_examples()
        gc_examples = [ex for ex in examples if ex["spec"].get("intent") == "group_count"]
        self.assertGreaterEqual(len(gc_examples), 1)
        gc_spec = gc_examples[0]["spec"]
        raw = compile_query_spec_to_plan(gc_spec, caller_scope=CallerScope(mode="PUBLIC"))
        cp = compile_plan(raw, caller_scope=CallerScope(mode="PUBLIC"))
        self.assertIn(OperationType.GROUP, [n.op_type for n in cp.nodes])
        self.assertIn(OperationType.TRAVERSE, [n.op_type for n in cp.nodes])

        prompt = build_query_spec_prompt()
        self.assertIn("UNSUPPORTED", prompt)
        self.assertIn("UNIQUE_PUBLICATIONS", prompt)
        self.assertIn("FACULTY_ASSOCIATIONS", prompt)
        self.assertIn("expected_answer_shape", prompt)
        # No individual-specific hardcoded names or target year in prompt
        for forbidden in ("Brijesh", "Bhavika", "Hariom", "Apurva", "LSTM", "2026"):
            self.assertNotIn(forbidden, prompt)


class TestStageD2AndD4DB(TestCase):
    @classmethod
    def setUpTestData(cls):
        User = get_user_model()
        cls.dept_ce = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        cls.dept_off = Department.objects.create(code="OLD", name="Inactive Department", is_active=False)

        u1 = User.objects.create_user(email="alice.d@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u2 = User.objects.create_user(email="bob.d@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u3 = User.objects.create_user(email="hidden.d@ddu.ac.in", password="pw", role="FACULTY", is_active=False)

        cls.fac1 = FacultyProfile.objects.create(user=u1, department=cls.dept_ce, full_name="Dr. Alice Verma", designation="Professor", is_active=True)
        cls.fac2 = FacultyProfile.objects.create(user=u2, department=cls.dept_ce, full_name="Prof. Bob Desai", designation="Associate Professor", is_active=True)
        cls.fac_off = FacultyProfile.objects.create(user=u3, department=cls.dept_ce, full_name="Inactive Faculty", designation="Professor", is_active=False)

        cls.pub1 = Publication.objects.create(
            title="Adaptive Graph Neural Networks for Anomaly Detection in Sensor Systems",
            doi="10.1000/gnn.2025",
            publication_year=2025,
            venue_name="IEEE Sensors Journal",
            venue_type="JOURNAL",
        )
        cls.pub2 = Publication.objects.create(
            title="Scalable Federated Optimization for Edge Robotics",
            publication_year=2024,
            venue_name="ACM Robotics Conf",
            venue_type="CONFERENCE",
        )
        cls.pub3 = Publication.objects.create(
            title="Robust Anomaly Detection in Sensor Networks Using Transformers",
            publication_year=2025,
            venue_name="Springer AI",
            venue_type="JOURNAL",
        )
        cls.pub_hidden = Publication.objects.create(
            title="Unapproved Private Quantum Scheduling Framework",
            publication_year=2025,
            venue_type="JOURNAL",
        )

        PublicationAuthor.objects.create(publication=cls.pub1, faculty=cls.fac1, author_name=cls.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.pub2, faculty=cls.fac1, author_name=cls.fac1.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.pub3, faculty=cls.fac2, author_name=cls.fac2.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationAuthor.objects.create(publication=cls.pub_hidden, faculty=cls.fac1, author_name=cls.fac1.full_name, author_position=1, approval_status=ApprovalStatus.PENDING)

    def test_d2_canonical_labels_fake_keys_rejected_pronouns_and_bounded_summary(self):
        # Client cannot inject fake canonical labels
        with self.assertRaises(ContextValidationError):
            validate_conversation_context({
                "referenced_faculty_ids": [str(self.fac1.id)],
                "referenced_entities": [{"id": str(self.fac1.id), "entity": "FacultyProfile", "label": "Spoofed Name"}],
            })

        # Single active faculty + dropped non-public pub -> canonical label built from live DB + single-pronoun hint
        ctx_one = validate_conversation_context({
            "referenced_faculty_ids": [str(self.fac1.id), str(self.fac_off.id)],
            "referenced_publication_ids": [str(self.pub1.id), str(self.pub_hidden.id)],
            "referenced_department_ids": [str(self.dept_ce.id), str(self.dept_off.id)],
        })
        rev_one = reverify_context_uuids(ctx_one)
        self.assertEqual(rev_one.referenced_faculty_ids, (str(self.fac1.id),))
        self.assertEqual(rev_one.referenced_publication_ids, (str(self.pub1.id),))
        self.assertEqual(rev_one.referenced_department_ids, (str(self.dept_ce.id),))

        labels = {e["entity"]: e["label"] for e in rev_one.canonical_entities}
        self.assertEqual(labels["FacultyProfile"], "Dr. Alice Verma")
        self.assertEqual(labels["Publication"], self.pub1.title)
        self.assertEqual(labels["Department"], "CE — Computer Engineering")

        p_one = build_untrusted_context_payload(rev_one)
        self.assertTrue(any("Single faculty in context" in h and "Dr. Alice Verma" in h for h in p_one["reference_notes"]))
        self.assertTrue(any("Single publication in context" in h for h in p_one["reference_notes"]))

        # Multiple active faculty -> ambiguity hint (must clarify, never guess)
        ctx_two = validate_conversation_context({
            "referenced_faculty_ids": [str(self.fac1.id), str(self.fac2.id)],
        })
        p_two = build_untrusted_context_payload(reverify_context_uuids(ctx_two))
        self.assertTrue(any("Multiple faculty IDs" in h for h in p_two["reference_notes"]))

        # Verified answer summary preserves lower-bound qualifiers and strips UUIDs/emails/size overflow
        lb_ask = {
            "status": "partial_data",
            "result_type": "AggregateResult",
            "data": {"scalar_value": 120, "rows": [{"count": 120}]},
            "provenance": {"count_unit": "UNIQUE_PUBLICATIONS", "notes": ["scan_incomplete", "total_count_is_lower_bound"]},
            "warnings": ["scan_incomplete", "total_count_is_lower_bound"],
        }
        lb_bundle = build_evidence_bundle(lb_ask)
        ver_sum = build_verified_context_summary(ask_body=lb_ask, bundle=lb_bundle)
        self.assertIn("at least 120", ver_sum)
        self.assertIn("incomplete", ver_sum.lower())
        self.assertLessEqual(len(ver_sum), MAX_VERIFIED_SUMMARY_CHARS)

        # enrich_next_conversation_context preserves exact 5 keys and bounds
        base_ctx = build_next_conversation_context(
            final_result=None,
            interpreted_as="x" * 600,
            prior_context=ValidatedConversationContext(),
            question="How many papers?",
        )
        enriched = enrich_next_conversation_context(base_ctx, verified_summary=ver_sum + f" {self.fac1.id} secret@ddu.ac.in")
        self.assertEqual(set(enriched.keys()), {
            "recent_messages",
            "referenced_publication_ids",
            "referenced_faculty_ids",
            "referenced_department_ids",
            "last_interpreted_summary",
        })
        self.assertLessEqual(len(enriched["recent_messages"][-1]["content"]), MAX_MESSAGE_CHARS)
        self.assertLessEqual(len(enriched["last_interpreted_summary"]), MAX_SUMMARY_CHARS)
        self.assertNotIn("secret@ddu.ac.in", enriched["recent_messages"][-1]["content"])

    @override_settings(ASSISTANT_V2_PLANNER_MODE="query_spec")
    def test_d2_api_end_to_end_populates_verified_summary_in_context(self):
        client = APIClient()
        spec = _empty_spec(intent="count", target_entity="Publication", count_unit="UNIQUE_PUBLICATIONS")
        with patch("assistant.query_spec.call_ollama_query_spec", return_value=spec), \
             patch("assistant.answer_generator.call_ollama_chat_json", return_value=({"segments": [{"text": "There are 3 publications.", "citations": []}], "limitations_note": None}, {})):
            resp = client.post("/api/v1/assistant/v2/ask/", {"question": "How many papers exist?"}, format="json")
        self.assertEqual(resp.status_code, 200)
        nctx = resp.data["next_conversation_context"]
        self.assertIn("Result: 3", nctx["recent_messages"][-1]["content"])
        self.assertIn("3", nctx["last_interpreted_summary"])
        # Internal _plan_execution_summary never leaks into public response
        self.assertNotIn("_plan_execution_summary", resp.data)
        self.assertNotIn("_context_entities", resp.data)

    def test_d4_publication_entity_resolution(self):
        # 1. Exact DOI takes precedence
        r_doi = resolve_entity("Publication", "https://doi.org/10.1000/gnn.2025")
        self.assertEqual(r_doi.outcome, ResolutionOutcome.EXACT)
        self.assertEqual(r_doi.resolved_id, str(self.pub1.id))

        # 2. Exact title
        r_exact = resolve_entity("Publication", self.pub2.title)
        self.assertEqual(r_exact.outcome, ResolutionOutcome.EXACT)
        self.assertEqual(r_exact.resolved_id, str(self.pub2.id))

        # 3. Partial title (>=3 tokens) with strictly 1 matching public publication -> HIGH_CONFIDENCE
        r_uniq = resolve_entity("Publication", "federated optimization for edge robotics")
        self.assertEqual(r_uniq.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertEqual(r_uniq.resolved_id, str(self.pub2.id))
        self.assertEqual(r_uniq.candidates[0].extra.get("venue_name"), "ACM Robotics Conf")

        # 4. Partial title matching 2+ public publications -> strictly AMBIGUOUS
        r_amb = resolve_entity("Publication", "anomaly detection in sensor")
        self.assertEqual(r_amb.outcome, ResolutionOutcome.AMBIGUOUS)
        self.assertIsNone(r_amb.resolved_id)
        self.assertEqual({c.record_id for c in r_amb.candidates}, {str(self.pub1.id), str(self.pub3.id)})

        # 5. Short generic 1-2 token fragment -> NEVER auto-selected
        r_short = resolve_entity("Publication", "graph neural")
        self.assertNotEqual(r_short.outcome, ResolutionOutcome.HIGH_CONFIDENCE)
        self.assertIsNone(r_short.resolved_id)

        # 6. Misspelled title -> SUGGESTED (never silently auto-selected)
        r_typo = resolve_entity("Publication", "Scalable Federatd Optimiztion for Edge Robotcs")
        self.assertEqual(r_typo.outcome, ResolutionOutcome.SUGGESTED)
        self.assertIsNone(r_typo.resolved_id)
        self.assertEqual(r_typo.candidates[0].record_id, str(self.pub2.id))

        # 7. Non-matching title -> NOT_FOUND
        r_nf = resolve_entity("Publication", "Zzz Completely Unrelated Quantum Gastronomy")
        self.assertEqual(r_nf.outcome, ResolutionOutcome.NOT_FOUND)
        self.assertIsNone(r_nf.resolved_id)

        # 8. Non-public (PENDING only) publication remains completely invisible
        r_priv = resolve_entity("Publication", "Unapproved Private Quantum Scheduling Framework")
        self.assertEqual(r_priv.outcome, ResolutionOutcome.NOT_FOUND)
        self.assertIsNone(r_priv.resolved_id)

        # 9. Generic fragment exceeding candidate budget -> safe truncated AMBIGUOUS/SUGGESTED, never auto-selected
        bulk = [
            Publication(title=f"Generic Benchmark Study Number {i}", publication_year=2025)
            for i in range(PUBLICATION_CANDIDATE_BUDGET + 5)
        ]
        Publication.objects.bulk_create(bulk)
        for p in bulk:
            PublicationAuthor.objects.create(
                publication=p,
                faculty=self.fac1,
                author_name=self.fac1.full_name,
                author_position=1,
                approval_status=ApprovalStatus.APPROVED,
            )
        r_over = resolve_entity("Publication", "generic benchmark study")
        self.assertIsNone(r_over.resolved_id)
        self.assertIn(r_over.outcome, {ResolutionOutcome.AMBIGUOUS, ResolutionOutcome.SUGGESTED})
        self.assertTrue(any("budget" in m.lower() for m in r_over.match_evidence))

        # 10. Existing faculty resolution still intact
        r_fac = resolve_entity("FacultyProfile", "Alice Verma Sir")
        self.assertEqual(r_fac.outcome, ResolutionOutcome.NORMALIZED)
        self.assertEqual(r_fac.resolved_id, str(self.fac1.id))
