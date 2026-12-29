"""Experiment I — Separate Publication & Faculty vector threshold calibration.

Reads frozen `eval/qa6/calibration_pairs.json` (labeled BEFORE embedding scores were computed),
generates query embeddings via the active NLP helper service (`generate_embeddings`), computes
exact PostgreSQL pgvector CosineDistance similarities read-only, and sweeps 0.30..0.80 (step 0.05).

Never updates production thresholds or promotes vector hits out of SEMANTIC_SUGGESTION.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from django.conf import settings
from pgvector.django import CosineDistance

from publications.embedding_client import EmbeddingClientError, generate_embeddings
from publications.retrieval import get_active_public_faculty_queryset
from publications.services import get_public_publications_queryset

from metrics import sweep_thresholds


def _score_publication_pairs(pairs: list[dict[str, Any]], model_name: str, dims: int) -> list[dict[str, Any]]:
    pub_qs = get_public_publications_queryset().filter(embedding__isnull=False, embedding__model_name=model_name)
    scored: list[dict[str, Any]] = []
    q_cache: dict[str, list[float]] = {}

    for p in pairs:
        q = p["query"]
        if q not in q_cache:
            q_cache[q] = generate_embeddings([q], expected_dimensions=dims, expected_model=model_name, is_query=True)["embeddings"][0]
        target = pub_qs.filter(title__istartswith=p["target_title_prefix"]).annotate(
            dist=CosineDistance("embedding__embedding", q_cache[q])
        ).first()
        sim = round(max(0.0, min(1.0, 1.0 - float(target.dist))), 4) if target is not None else None
        scored.append({
            "id": p["id"],
            "query": q,
            "target_title_prefix": p["target_title_prefix"],
            "label": p["label"],
            "labeling_rationale": p["labeling_rationale"],
            "similarity": sim,
            "matched_record": target is not None,
        })
    return scored


def _score_faculty_pairs(pairs: list[dict[str, Any]], model_name: str, dims: int) -> list[dict[str, Any]]:
    fac_qs = get_active_public_faculty_queryset().filter(embedding__isnull=False, embedding__model_name=model_name)
    scored: list[dict[str, Any]] = []
    q_cache: dict[str, list[float]] = {}

    for p in pairs:
        q = p["query"]
        if q not in q_cache:
            q_cache[q] = generate_embeddings([q], expected_dimensions=dims, expected_model=model_name, is_query=True)["embeddings"][0]
        target = fac_qs.filter(full_name=p["target_faculty_name"]).annotate(
            dist=CosineDistance("embedding__embedding", q_cache[q])
        ).first()
        sim = round(max(0.0, min(1.0, 1.0 - float(target.dist))), 4) if target is not None else None
        scored.append({
            "id": p["id"],
            "query": q,
            "target_faculty_name": p["target_faculty_name"],
            "label": p["label"],
            "labeling_rationale": p["labeling_rationale"],
            "similarity": sim,
            "matched_record": target is not None,
        })
    return scored


def run_vector_calibration(calibration_path: Path) -> dict[str, Any]:
    raw = json.loads(calibration_path.read_text(encoding="utf-8"))
    model_name = settings.EMBEDDING_MODEL
    dims = settings.EMBEDDING_DIMENSIONS
    try:
        pub_scored = _score_publication_pairs(raw["publication_pairs"], model_name, dims)
        fac_scored = _score_faculty_pairs(raw["faculty_pairs"], model_name, dims)
    except EmbeddingClientError as exc:
        return {
            "status": "unavailable",
            "error": f"{exc.code}: {exc}",
            "model": model_name,
            "dimensions": dims,
        }

    thresholds = [round(0.30 + 0.05 * i, 2) for i in range(11)]
    pub_cal = sweep_thresholds(pub_scored, thresholds)
    fac_cal = sweep_thresholds(fac_scored, thresholds)
    return {
        "status": "ok",
        "calibration_version": raw.get("version"),
        "frozen_before_embedding": bool(raw.get("frozen_before_embedding")),
        "model": model_name,
        "dimensions": dims,
        "distance_metric": "CosineDistance (similarity = clamp(1 - distance, 0, 1))",
        "isolation_policy": "SEMANTIC_SUGGESTION only; production thresholds remain None (uncalibrated) in Phase 1.",
        "publications": {
            **pub_cal,
            "scored_pairs": pub_scored,
        },
        "faculty": {
            **fac_cal,
            "scored_pairs": fac_scored,
        },
    }
