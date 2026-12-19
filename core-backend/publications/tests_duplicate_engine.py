"""Phase 4A.2 tests: Centralized duplicate engine, pairwise FTS retrieval, and Examples A-E."""

from django.test import TestCase

from publications.duplicate_engine import (
    MAX_CANDIDATES,
    build_candidate_retrieval_queryset,
    build_pairwise_token_tsquery_string,
    classify_candidate,
    extract_significant_tokens,
    retrieve_duplicate_candidates,
)
from publications.models import MetadataSource, Publication, PublicationAuthor


def _create_pub(*, title: str, year: int, doi: str | None = None, venue: str | None = None, authors=None):
    pub = Publication.objects.create(
        title=title,
        publication_year=year,
        doi=doi,
        venue_name=venue,
        metadata_source=MetadataSource.OPENALEX,
    )
    for pos, name in enumerate(authors or [], start=1):
        PublicationAuthor.objects.create(
            publication=pub,
            faculty=None,
            author_name=name,
            author_position=pos,
        )
    return pub


class DuplicateEngineRetrievalAndQueryTests(TestCase):
    """Verify pairwise AND token tsquery, DB-level LIMIT, and missing-year retrieval."""

    def test_pairwise_token_tsquery_uses_and_pairs_joined_by_or(self):
        tokens = ["keystroke", "dynamics", "trajectories"]
        tsq = build_pairwise_token_tsquery_string(tokens)
        self.assertEqual(
            tsq,
            "(keystroke & dynamics) | (keystroke & trajectories) | (dynamics & trajectories)",
        )
        # Single token remains single term
        self.assertEqual(build_pairwise_token_tsquery_string(["cryptography"]), "cryptography")
        self.assertIsNone(build_pairwise_token_tsquery_string([]))

    def test_extract_significant_tokens_filters_stopwords_and_caps(self):
        tokens = extract_significant_tokens(
            "a comparison of keystroke dynamics and mouse trajectories for bot detection",
            max_tokens=5,
        )
        self.assertLessEqual(len(tokens), 5)
        self.assertNotIn("and", tokens)
        self.assertNotIn("for", tokens)
        self.assertNotIn("bot", tokens)  # len < 4

    def test_retrieval_excludes_same_year_unrelated_and_substring_noise(self):
        relevant = _create_pub(
            title="Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            year=2025,
            authors=["Disha Modi", "Bhavika Gambhava"],
        )
        unrelated_same_year = _create_pub(
            title="Thermal Conductivity in Ceramic Nanocomposites",
            year=2025,
            authors=["Other Author"],
        )
        substring_noise = _create_pub(
            title="Autonomous Robotics Path Planning Under Uncertainty",
            year=2025,
            authors=["Robot Author"],
        )

        qs = build_candidate_retrieval_queryset(
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": 2025,
                "authors": ["Disha Modi"],
            }
        )
        sql, _params = qs.query.sql_with_params()
        self.assertIn(f"LIMIT {MAX_CANDIDATES}", sql)

        ids = {p.id for p in retrieve_duplicate_candidates(
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": 2025,
            }
        )}
        self.assertIn(relevant.id, ids)
        self.assertNotIn(unrelated_same_year.id, ids)
        self.assertNotIn(substring_noise.id, ids)

    def test_retrieval_supports_missing_year_candidate_and_db_limit(self):
        for i in range(12):
            _create_pub(
                title=f"Distributed Consensus Protocol Variant {i}",
                year=2020 + (i % 4),
                authors=["Alice Patel"],
            )
        # Missing year candidate still retrieves matching token candidates capped at SQL LIMIT
        qs = build_candidate_retrieval_queryset(
            {"title": "Distributed Consensus Protocol Evaluation", "publication_year": None},
            max_candidates=5,
        )
        sql, _params = qs.query.sql_with_params()
        self.assertIn("LIMIT 5", sql)
        results = list(qs)
        self.assertEqual(len(results), 5)

    def test_relevance_ranking_with_over_100_candidates(self):
        # Create 110 older publications matching 2 of the top-5 longest tokens (trajectories, detection)
        for i in range(110):
            _create_pub(
                title=f"Unrelated Trajectories Detection Experiment Number {i}",
                year=2025,
                authors=["Other Author"],
            )
        # Create a newer publication matching ALL 5 significant tokens
        best_match = _create_pub(
            title="Behavioral Biometrics: Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            year=2025,
            authors=["Disha Modi", "Bhavika Gambhava"],
        )

        candidates = retrieve_duplicate_candidates(
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": 2025,
                "authors": ["Disha Modi", "Bhavika Gambhava"],
            },
            max_candidates=MAX_CANDIDATES,
        )
        self.assertEqual(len(candidates), MAX_CANDIDATES)
        # More relevant newer candidate must outrank the 110 older 2-token matches
        self.assertEqual(candidates[0].id, best_match.id)


class DuplicateEngineRegressionExamplesTests(TestCase):
    """Regression dataset covering Examples A-E, DOI discrepancies, and calibration boundaries."""

    def test_example_a_short_generic_subset_is_not_false_positive(self):
        _create_pub(
            title="Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            year=2025,
            venue="COMS2",
            authors=["Disha Modi", "Brijesh Bhatt", "Bhavika Gambhava", "Jatayu Baxi"],
        )
        res = classify_candidate(
            {
                "title": "Trajectories for Bot Detection",
                "publication_year": 2026,
                "venue_name": "COMS2 2025 Proceedings",
                "authors": ["Disha Modi", "Brijesh Bhatt", "Bhavika Gambhava", "Jatayu Baxi"],
            }
        )
        self.assertEqual(res["classification"], "NEW")
        self.assertFalse(res["safe_to_reuse"])

    def test_example_b_reordered_title_flagged_for_review(self):
        pub = _create_pub(
            title="Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
            year=2025,
            authors=["Disha Modi", "Bhavika Gambhava"],
        )
        res = classify_candidate(
            {
                "title": "Keystroke Dynamics vs Mouse Trajectories for Bot Detection: A Behavioral Biometrics Comparison",
                "publication_year": 2025,
                "authors": ["Disha Modi", "Bhavika Gambhava"],
            }
        )
        self.assertEqual(res["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res["safe_to_reuse"])
        self.assertTrue(res["requires_review"])
        self.assertIn(str(pub.id), res["candidate_publication_ids"])
        self.assertIn("TOKEN_JACCARD_REORDER", res["evidence"]["matched_rules"])
        self.assertGreaterEqual(res["evidence"]["title_token_jaccard"], 0.65)

    def test_example_c_typo_variation_flagged_for_review(self):
        pub = _create_pub(
            title="Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot spoting",
            year=2025,
            authors=["Disha Modi"],
        )
        res = classify_candidate(
            {
                "title": "Behavioral Biometrics: A Comparison of Keystroke Dynamics and Mouse Trajectories for Bot Detection",
                "publication_year": 2025,
                "authors": ["Disha Modi"],
            }
        )
        self.assertEqual(res["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertTrue(res["requires_review"])
        self.assertIn(str(pub.id), res["candidate_publication_ids"])
        self.assertIn("TITLE_SEQ_RATIO", res["evidence"]["matched_rules"])

    def test_example_d_computational_morphology_and_gujarati_arxiv(self):
        morph = _create_pub(
            title="Recent Advancements in Computational Morphology: A Comprehensive Survey",
            year=2024,
            doi="10.48550/arxiv.2406.05424",
            authors=["Jatayu Baxi", "Brijesh Bhatt"],
        )
        # Without DOI + initial variant + missing venue -> FUZZY_DUPLICATE_CANDIDATE (review)
        res_no_doi = classify_candidate(
            {
                "title": "Recent advancements in computational morphology: A comprehensive survey",
                "publication_year": 2024,
                "authors": ["J. Baxi", "B. Bhatt"],
            }
        )
        self.assertEqual(res_no_doi["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertIn(str(morph.id), res_no_doi["candidate_publication_ids"])
        self.assertTrue(res_no_doi["evidence"]["title_exact"])

        # With exact matching DOI and consistent metadata -> EXACT_DOI_MATCH, safe_to_reuse=True
        res_doi = classify_candidate(
            {
                "title": "Recent advancements in computational morphology: A comprehensive survey",
                "publication_year": 2024,
                "doi": "https://doi.org/10.48550/ARXIV.2406.05424",
                "authors": ["Jatayu Baxi", "Brijesh Bhatt"],
            }
        )
        self.assertEqual(res_doi["classification"], "EXACT_DOI_MATCH")
        self.assertTrue(res_doi["safe_to_reuse"])
        self.assertFalse(res_doi["requires_review"])

        # Gujarati arXiv record with conflicting metadata on same DOI -> visible discrepancy & review
        _create_pub(
            title="Morpheme Boundary Detection & Grammatical Feature Prediction for Gujarati: Dataset & Model",
            year=2021,
            doi="10.48550/arxiv.2112.09860",
            venue="arXiv",
            authors=["Jatayu Baxi", "Brijesh Bhatt"],
        )
        res_discrep = classify_candidate(
            {
                "title": "Completely Unrelated Survey Title",
                "publication_year": 2025,
                "doi": "10.48550/arxiv.2112.09860",
                "venue_name": "Different Venue",
                "authors": ["Other Person"],
            }
        )
        self.assertEqual(res_discrep["classification"], "EXACT_DOI_MATCH")
        self.assertFalse(res_discrep["safe_to_reuse"])
        self.assertTrue(res_discrep["requires_review"])
        self.assertIn("TITLE_MISMATCH", res_discrep["evidence"]["metadata_discrepancies"])
        self.assertIn("YEAR_MISMATCH", res_discrep["evidence"]["metadata_discrepancies"])
        self.assertIn("VENUE_CONFLICT", res_discrep["evidence"]["metadata_discrepancies"])
        self.assertIn("LOW_AUTHOR_OVERLAP", res_discrep["evidence"]["metadata_discrepancies"])

    def test_example_e_truncated_subtitle_with_shared_author_flagged_for_review(self):
        pub = _create_pub(
            title="Cyber Frauds and the Human Mind: Behavioral Vulnerabilities and Adaptive Defense Mechanisms",
            year=2025,
            authors=["Digvijaysinh Mahida", "Brijesh Bhatt", "Bhavika Gambhava"],
        )
        res = classify_candidate(
            {
                "title": "Cyber Frauds and the Human Mind: Behavioral Vulnerabilities",
                "publication_year": 2025,
                "authors": ["Digvijaysinh Mahida", "Bhavika Gambhava"],
            }
        )
        self.assertEqual(res["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res["safe_to_reuse"])
        self.assertTrue(res["requires_review"])
        self.assertIn(str(pub.id), res["candidate_publication_ids"])
        self.assertIn("TOKEN_CONTAINMENT", res["evidence"]["matched_rules"])

    def test_strong_bibliographic_match_calibration(self):
        pub = _create_pub(
            title="Exact Title Calibration Paper",
            year=2024,
            venue="IEEE ICACT",
            authors=["Alice Patel", "Bob Mehta"],
        )
        # Only 1 of 2 authors matches (50%) -> no longer STRONG_BIBLIOGRAPHIC_MATCH; routes to review
        res_half = classify_candidate(
            {
                "title": "Exact Title Calibration Paper",
                "publication_year": 2024,
                "venue_name": "IEEE ICACT",
                "authors": ["Alice Patel", "Different Author"],
            }
        )
        self.assertEqual(res_half["classification"], "FUZZY_DUPLICATE_CANDIDATE")
        self.assertFalse(res_half["safe_to_reuse"])

        # Both authors match exact full name + matching venue -> STRONG_BIBLIOGRAPHIC_MATCH
        res_full = classify_candidate(
            {
                "title": "Exact Title Calibration Paper",
                "publication_year": 2024,
                "venue_name": "IEEE ICACT",
                "authors": ["Alice Patel", "Bob Mehta"],
            }
        )
        self.assertEqual(res_full["classification"], "STRONG_BIBLIOGRAPHIC_MATCH")
        self.assertEqual(res_full["matching_publication_id"], str(pub.id))
        self.assertTrue(res_full["safe_to_reuse"])
