"""PostgreSQL integration tests for QA-3 retrieval, fallback, limits, and SET LOCAL timeout safety."""

from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.db import connection
from django.test import TestCase

from assistant.compiler import compile_plan
from assistant.db_safety import read_only_timeout_block
from assistant.executor import execute_plan
from assistant.retrieval_adapter import (
    expand_cs_query_variants,
    search_faculty_topic_lexical,
    search_publications_hybrid_qa3,
    search_publications_lexical,
    search_publications_vector_qa3,
)
from assistant.runtime_types import ExecutionContext, QueryTimeoutError
from assistant.types import MatchQuality, ObservationStatus, TopicMatchBasis
from departments.models import Department
from faculty.models import FacultyProfile
from publications.embedding_client import EmbeddingClientError
from publications.models import (
    ApprovalStatus,
    FacultyEmbedding,
    Publication,
    PublicationAuthor,
    PublicationEmbedding,
)

User = get_user_model()


def _plan(nodes, output_node_id=None):
    return {
        "plan_id": "qa3_ret",
        "domain_state": "IN_DOMAIN_ANSWERABLE",
        "output_node_id": output_node_id or nodes[-1]["id"],
        "nodes": nodes,
    }


def _n(nid, op, inputs, out_type, **args):
    return {"id": nid, "op": op, "inputs": inputs, "output_type": out_type, "args": args}


def _unit_vec(idx: int) -> list[float]:
    v = [0.0] * 384
    v[idx] = 1.0
    return v


class TestQA3RetrievalAndSafety(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.dept = Department.objects.create(code="CE", name="Computer Engineering", is_active=True)
        u1 = User.objects.create_user(email="r1@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        u2 = User.objects.create_user(email="r2@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        cls.fac1 = FacultyProfile.objects.create(
            user=u1, department=cls.dept, full_name="Dr. Meera Joshi",
            designation="Professor", research_interests="machine learning, natural language processing",
            is_active=True,
        )
        cls.fac2 = FacultyProfile.objects.create(
            user=u2, department=cls.dept, full_name="Prof. Karan Verma",
            designation="Assistant Professor", research_interests=None,
            is_active=True,
        )
        FacultyEmbedding.objects.create(faculty=cls.fac1, model_name="BAAI/bge-small-en-v1.5", content_hash="h1", embedding=_unit_vec(0))
        FacultyEmbedding.objects.create(faculty=cls.fac2, model_name="BAAI/bge-small-en-v1.5", content_hash="h2", embedding=_unit_vec(0))

        cls.p1 = Publication.objects.create(title="Deep Learning for Speech", publication_year=2025)
        cls.p2 = Publication.objects.create(title="Survey on Quantum Algorithms", publication_year=2023)
        for p in (cls.p1, cls.p2):
            PublicationAuthor.objects.create(publication=p, faculty=cls.fac1, author_name="Meera Joshi", author_position=1, approval_status=ApprovalStatus.APPROVED)
            PublicationAuthor.objects.create(publication=p, faculty=None, author_name="Vikram ExternalAuthor", author_position=2)
        # Identical unit vector -> tie broken deterministically by id
        PublicationEmbedding.objects.create(publication=cls.p1, model_name="BAAI/bge-small-en-v1.5", content_hash="p1", embedding=_unit_vec(0))
        PublicationEmbedding.objects.create(publication=cls.p2, model_name="BAAI/bge-small-en-v1.5", content_hash="p2", embedding=_unit_vec(0))

    def test_author_name_fts_acronym_expansion_prefilter_and_relaxed_fallback(self):
        # Author-name search via Exists() returns each matching publication ONCE (no duplication)
        resp_auth = search_publications_lexical("Vikram ExternalAuthor")
        self.assertEqual(resp_auth.status, ObservationStatus.OK)
        self.assertEqual(resp_auth.total_count, 2)
        self.assertTrue(all(it["author_match"] for it in resp_auth.items))

        # Bidirectional CS acronym expansion
        variants = expand_cs_query_variants("ML")
        self.assertIn("machine learning", variants)
        self.assertIn("NLP", expand_cs_query_variants("natural language processing"))

        # Generic pre-filter via upstream FILTER -> SEARCH
        obs_pre = execute_plan(compile_plan(_plan([
            _n("n1", "scan", [], "EntitySet", entity="Publication"),
            _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", value=2025),
            _n("n3", "search", ["n2"], "EntitySet", entity="Publication", query="Vikram ExternalAuthor", search_mode="FACTUAL"),
        ])))
        self.assertEqual(obs_pre.final_result.total_count, 1)
        self.assertEqual(obs_pre.final_result.rows[0]["id"], str(self.p1.id))

        # Relaxed OR fallback runs ONLY when strict returns 0 factual results
        resp_rel = search_publications_lexical("Speech NonexistentToken")
        self.assertEqual(resp_rel.status, ObservationStatus.OK)
        self.assertEqual(resp_rel.match_quality, MatchQuality.PARTIAL_LEXICAL)
        self.assertIn("relaxed_or_fallback_used", resp_rel.notes)

    def test_vector_threshold_tiebreak_outside_tx_and_embedding_fallback(self):
        def _fake_embed(*args, **kwargs):
            # Must NEVER execute inside transaction.atomic() owned by read_only_timeout_block!
            return {"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}

        # Uncalibrated threshold=None -> no TypeError, includes threshold_uncalibrated note, deterministic id tie-break
        with patch("assistant.retrieval_adapter.generate_embeddings", side_effect=_fake_embed):
            ctx_uncal = ExecutionContext(publication_vector_min_similarity=None)
            vec_resp = search_publications_vector_qa3("anything", context=ctx_uncal, limit=5)
            self.assertEqual(vec_resp.status, ObservationStatus.OK)
            self.assertIn("threshold_uncalibrated", vec_resp.notes)
            ids = [it["id"] for it in vec_resp.items]
            self.assertEqual(ids, sorted(ids))  # deterministic tie-break by id!

        # Strict float threshold in [0, 1] filters out orthogonal vectors
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value={"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(99)]}):
            ctx_strict = ExecutionContext(publication_vector_min_similarity=0.5)
            vec_empty = search_publications_vector_qa3("unrelated", context=ctx_strict, limit=5)
            self.assertEqual(vec_empty.status, ObservationStatus.EMPTY)
            self.assertEqual(vec_empty.total_count, 0)

        # EmbeddingClientError in hybrid -> preserves lexical results + PARTIAL_DATA + warning
        with patch("assistant.retrieval_adapter.generate_embeddings", side_effect=EmbeddingClientError("down", code="connection_error")):
            hyb = search_publications_hybrid_qa3("Speech", context=ExecutionContext())
            self.assertEqual(hyb.status, ObservationStatus.PARTIAL_DATA)
            self.assertEqual(len(hyb.items), 1)
            self.assertTrue(hyb.warnings)

        # Verify embedding generation is called strictly OUTSIDE read_only_timeout_block()
        entered_timeout = {"flag": False}
        orig_ctx = __import__("assistant.retrieval_adapter", fromlist=["read_only_timeout_block"]).read_only_timeout_block

        from contextlib import contextmanager

        @contextmanager
        def _tracking_block(timeout_ms=3000):
            entered_timeout["flag"] = True
            try:
                with orig_ctx(timeout_ms):
                    yield
            finally:
                entered_timeout["flag"] = False

        def _assert_outside_tx(*args, **kwargs):
            self.assertFalse(entered_timeout["flag"], "Embedding call must happen OUTSIDE read_only_timeout_block!")
            return {"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}

        with patch("assistant.retrieval_adapter.read_only_timeout_block", side_effect=_tracking_block), \
             patch("assistant.retrieval_adapter.generate_embeddings", side_effect=_assert_outside_tx):
            obs = execute_plan(compile_plan(_plan([
                _n("n1", "search", [], "SuggestionSet", entity="Publication", query="speech", search_mode="SEMANTIC_SUGGESTION"),
            ])))
            self.assertEqual(obs.status, ObservationStatus.OK)
            self.assertEqual(obs.final_result.provenance.match_quality, MatchQuality.SEMANTIC_SUGGESTION)

    def test_faculty_topic_match_basis_and_missing_interests_completeness(self):
        resp_prof = search_faculty_topic_lexical("ML", basis=TopicMatchBasis.PROFILE_INTERESTS)
        self.assertEqual(resp_prof.status, ObservationStatus.PARTIAL_DATA)
        self.assertEqual(resp_prof.completeness["missing_research_interests"], 1)
        self.assertEqual({it["id"] for it in resp_prof.items}, {str(self.fac1.id)})

        resp_pub = search_faculty_topic_lexical("Quantum", basis=TopicMatchBasis.PUBLICATION_CONTENT)
        self.assertEqual({it["id"] for it in resp_pub.items}, {str(self.fac1.id)})
        self.assertEqual(resp_pub.items[0]["matched_basis"], ["PUBLICATION_CONTENT"])

    def test_intermediate_cap_exact_sql_count_and_output_cap(self):
        ctx = ExecutionContext(max_intermediate_records=1, max_output_publications=1)
        # AGGREGATE still counts exact SQL total (2), NOT sliced intermediate (1)!
        obs = execute_plan(
            compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "aggregate", ["n1"], "AggregateResult", count_unit="UNIQUE_PUBLICATIONS"),
            ])),
            context=ctx,
        )
        self.assertEqual(obs.final_result.scalar_value, 2)
        self.assertTrue(obs.node_provenance["n1"].truncated)

    def test_postgresql_statement_timeout_savepoint_and_no_leak(self):
        with connection.cursor() as cur:
            cur.execute("SHOW statement_timeout")
            before_timeout = cur.fetchone()[0]

        with self.assertRaises(QueryTimeoutError):
            with read_only_timeout_block(timeout_ms=100):
                with connection.cursor() as cur:
                    cur.execute("SELECT pg_sleep(1.5)")

        # Outer TestCase transaction must remain healthy AND timeout must NOT leak!
        with connection.cursor() as cur:
            cur.execute("SHOW statement_timeout")
            after_timeout = cur.fetchone()[0]
        self.assertEqual(before_timeout, after_timeout)
        self.assertEqual(Publication.objects.count(), 2)

    def test_p1b_hybrid_factual_publication_search_and_agent_separation(self):
        from assistant.agent import run_agent_ask
        from assistant.evidence_builder import build_evidence_bundle
        from assistant.planner import PlannerOutcome
        from assistant.session_context import ValidatedConversationContext
        from assistant.types import CallerScope, DomainState
        from assistant.domain_gate import DomainGateDecision

        emb_ok = {"model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "embeddings": [_unit_vec(0)]}

        # 1. Lexical + vector overlap: p1 in factual rows with RRF/sources; vector-only p2 isolated in suggestions
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            obs = execute_plan(compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", entity="Publication", query="Speech", search_mode="FACTUAL"),
            ])))
        self.assertEqual(obs.status, ObservationStatus.OK)
        self.assertEqual([r["id"] for r in obs.final_result.rows], [str(self.p1.id)])
        self.assertEqual(obs.final_result.rows[0]["sources"], ["fts", "vector"])
        self.assertIsNotNone(obs.final_result.rows[0]["rrf_score"])
        self.assertEqual([s["id"] for s in obs.final_result.suggestions], [str(self.p2.id)])
        self.assertEqual(obs.final_result.suggestions[0]["match_quality"], MatchQuality.SEMANTIC_SUGGESTION.value)

        # 2. Empty lexical result keeps factual rows=[] and total_count=0 while returning vector-only suggestions
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            obs_empty = execute_plan(compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", entity="Publication", query="nonexistenttokenxyz", search_mode="FACTUAL"),
            ])))
        self.assertEqual(obs_empty.status, ObservationStatus.EMPTY)
        self.assertEqual(obs_empty.final_result.rows, [])
        self.assertEqual(obs_empty.final_result.total_count, 0)
        self.assertEqual({s["id"] for s in obs_empty.final_result.suggestions}, {str(self.p1.id), str(self.p2.id)})

        # 3. Upstream scope (year=2025) restricts BOTH lexical and vector suggestions before retrieval
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            obs_scoped = execute_plan(compile_plan(_plan([
                _n("n1", "scan", [], "EntitySet", entity="Publication"),
                _n("n2", "filter", ["n1"], "RecordSet", field="publication_year", predicate_op="eq", value=2025),
                _n("n3", "search", ["n2"], "EntitySet", entity="Publication", query="nonexistenttokenxyz", search_mode="FACTUAL"),
            ])))
        self.assertEqual(obs_scoped.status, ObservationStatus.EMPTY)
        self.assertEqual([s["id"] for s in obs_scoped.final_result.suggestions], [str(self.p1.id)])

        # 4. Faculty-scoped JOIN after global SEARCH never leaks unscoped suggestions from other faculty
        u_other = User.objects.create_user(email="p1b_other@ddu.ac.in", password="pw", role="FACULTY", is_active=True)
        fac_other = FacultyProfile.objects.create(user=u_other, department=self.dept, full_name="Dr. Other Faculty", designation="Professor", is_active=True)
        p_other = Publication.objects.create(title="Unrelated Other Paper", publication_year=2026)
        PublicationAuthor.objects.create(publication=p_other, faculty=fac_other, author_name=fac_other.full_name, author_position=1, approval_status=ApprovalStatus.APPROVED)
        PublicationEmbedding.objects.create(publication=p_other, model_name="BAAI/bge-small-en-v1.5", content_hash="po", embedding=_unit_vec(0))
        with patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            obs_fac_join = execute_plan(compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", entity="Publication", query="Speech", search_mode="FACTUAL"),
                _n("n2", "scan", [], "EntitySet", entity="FacultyProfile"),
                _n("n3", "filter", ["n2"], "RecordSet", field="id", predicate_op="eq", value=str(self.fac1.id)),
                _n("n4", "join", ["n1", "n3"], "RecordSet", relationship="approved_faculty", direction="forward", join_mode="semi"),
            ])))
        self.assertEqual([r["id"] for r in obs_fac_join.final_result.rows], [str(self.p1.id)])
        self.assertEqual(obs_fac_join.final_result.suggestions, [])

        # 5. Embedding failure degrades gracefully to usable lexical results with PARTIAL_DATA & warning
        with patch("assistant.retrieval_adapter.generate_embeddings", side_effect=EmbeddingClientError("down", code="connection_error")):
            obs_down = execute_plan(compile_plan(_plan([
                _n("n1", "search", [], "EntitySet", entity="Publication", query="Speech", search_mode="FACTUAL"),
            ])))
        self.assertEqual(obs_down.status, ObservationStatus.PARTIAL_DATA)
        self.assertEqual([r["id"] for r in obs_down.final_result.rows], [str(self.p1.id)])
        self.assertEqual(obs_down.final_result.suggestions, [])
        self.assertTrue(any("unavailable" in w.lower() for w in obs_down.warnings))

        # 6. Agent propagates suggestions separately without extra Step-2 LLM call and excludes them from citations
        cp_empty = compile_plan(
            _plan([_n("n1", "search", [], "EntitySet", entity="Publication", query="nonexistenttokenxyz", search_mode="FACTUAL")]),
            caller_scope=CallerScope(mode="PUBLIC"),
        )
        fake_outcome = PlannerOutcome(
            status="ok",
            domain_decision=DomainGateDecision(DomainState.IN_DOMAIN_ANSWERABLE, True, "answerable", "ok"),
            raw_plan={},
            compiled_plan=cp_empty,
            interpreted_as="search Publication",
            llm_calls_used=1,
        )
        with patch("assistant.agent.plan_with_llm", return_value=fake_outcome) as mock_plan, \
             patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            agent_res = run_agent_ask(question="nonexistenttokenxyz", validated_context=ValidatedConversationContext())
        self.assertEqual(mock_plan.call_count, 1)  # Zero redundant Step-2 LLM call!
        body = agent_res["body"]
        self.assertEqual(body["status"], "empty")
        self.assertEqual(body["data"]["rows"], [])
        self.assertTrue(len(body["suggestions"]) >= 2)
        bundle = build_evidence_bundle(body)
        self.assertEqual(bundle.items, [])
        self.assertEqual(bundle.citations, [])
        self.assertEqual(bundle.suggestions_count, len(body["suggestions"]))

        # Same separation when lexical hits exist alongside vector-only suggestions
        cp_hit = compile_plan(
            _plan([_n("n1", "search", [], "EntitySet", entity="Publication", query="Speech", search_mode="FACTUAL")]),
            caller_scope=CallerScope(mode="PUBLIC"),
        )
        fake_hit_outcome = PlannerOutcome(
            status="ok",
            domain_decision=DomainGateDecision(DomainState.IN_DOMAIN_ANSWERABLE, True, "answerable", "ok"),
            raw_plan={},
            compiled_plan=cp_hit,
            interpreted_as="search Publication",
            llm_calls_used=1,
        )
        with patch("assistant.agent.plan_with_llm", return_value=fake_hit_outcome), \
             patch("assistant.retrieval_adapter.generate_embeddings", return_value=emb_ok):
            hit_res = run_agent_ask(question="Speech", validated_context=ValidatedConversationContext())
        hit_body = hit_res["body"]
        self.assertEqual([r["id"] for r in hit_body["data"]["rows"]], [str(self.p1.id)])
        sug_ids = {s["id"] for s in hit_body["suggestions"]}
        self.assertIn(str(self.p2.id), sug_ids)
        self.assertNotIn(str(self.p1.id), sug_ids)
        hit_bundle = build_evidence_bundle(hit_body)
        self.assertEqual({c["record_id"] for c in hit_bundle.citations}, {str(self.p1.id)})
        self.assertTrue(sug_ids.issubset(hit_bundle.excluded_suggestion_ids))
