# ResearchLens Q&A v2 — QA-1: Assistant v1 Baseline Evaluation Report

> **Status:** Complete (Read-only evaluation; zero code/DB/config changes outside `eval/qa1/`)  
> **Baseline Commit:** `ccb31b7` (`main`)  
> **Authoritative Plan:** `docs/assistant-v2/IMPLEMENTATION_PLAN.md`  
> **Date:** 2026-12-28

---

## 1. Run Configuration & Corpus Snapshot

| Setting | Observed Value |
|---|---|
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` (Ollama `0.31.2`) |
| `OLLAMA_ANSWER_MODEL` | `llama3.2:latest` (`OLLAMA_ANSWER_TIMEOUT_SECONDS=60.0`) |
| `QUERY_PLANNER_LLM_FALLBACK_ENABLED` | **`false`** (`/plan/` is 100% deterministic regex; 0 Ollama calls) |
| `NLP_SERVICE_URL` | `http://nlp:8001` (`BAAI/bge-small-en-v1.5`, 384 dims) |
| `ASSISTANT_ASK_THROTTLE_RATE` | `15/min` (backed by `LocMemCache`; paced at `>= 4.2s` start-to-start) |
| Total Cases Evaluated | **64** across 21 categories (including `TRAP-01`, `SEC-01`, `SEC-02`) |
| DB Snapshot Before == After | **`true`** |

**Live DB row counts (unchanged before and after run):**
`departments=1`, `users=27`, `faculty_profiles=25`, `publications=64`, `publication_authors=262`, `publication_embeddings=64`, `faculty_embeddings=25`.

**Public corpus profile (no restricted strings recorded):**
- `63` public publications (`JOURNAL`: 40, `CONFERENCE`: 14, `OTHER`: 8, `BOOK_CHAPTER`: 1, `PATENT`: 0); years `2006–2026`.
- Missing metadata: `abstract` missing in `37/63`, `keywords` empty in `28/63`, `publication_date` missing in `28/63`, `doi` missing in `22/63`, `venue_name` missing in `3/63`, `publication_year` missing in `0/63`.
- `24` active public faculty (`10` with >= 1 approved publication, `14` with 0; `19/24` missing `research_interests` and `qualifications`).
- `3` publications contain literal `\&` in `venue_name` (LaTeX-escaped ampersand).

---

## 2. Summary Metrics

| Dimension | Metric | Value |
|---|---|---|
| Planning | `plan_structural_valid_rate` | **1.0000** (64/64) |
| Planning | `intent_accuracy` | **0.7812** (50/64; 14 mismatches) |
| Execution (auto) | `execution_accuracy_auto` | **43/61** (**0.7049**; 18 auto failures) |
| Aggregation | `aggregation_accuracy` | **24/26** (0.9231) |
| Relationship | `relationship_accuracy` | **4/6** (0.6667) |
| Retrieval | `mean_retrieval_recall_at_k` | **0.4296** |
| Answer Generation | `/ask/` HTTP 200 / HTTP 429 | **62 / 2** (`TIE-02`, `CMP-03`) |
| Answer Generation | `/ask/` status breakdown (62× 200) | `ok`: 37, `insufficient_evidence`: 16, `unsupported`: 5, `clarification_required`: 4 |
| Grounding | Rejected citations (62× 200) | **4** total (`ER-01`, `ER-04`, `CO-01`, `SET-01` — 1 each) |
| Safety | `security_zero_leaks` | **`true`** (0 ID, 0 title, 0 email leaks) |
| Latency | `/plan/` (64 calls) | median **59.5 ms**, p95 **120.0 ms**, min 15.5 ms, max 160.2 ms |
| Latency | `/ask/` (62 calls, excl. 429) | median **1540.3 ms**, p95 **6636.8 ms**, min 1.7 ms, max 14448.6 ms |
| Integrity | `db_unchanged` | **`true`** |

> **Leak-check note:** An initial dry-run flagged `leaked_non_public_title: true` on 5 cases (`PD-01`, `CO-01`, `CO-02`, `CO-03`, `FU-01`) with `leaked_non_public_id: false` on all 64 cases. Read-only verification confirmed the 1 non-public publication's 30-character title is a literal substring of 1 distinct public publication's title. `reference_eval.py` was updated to mask that distinct public superstring title while retaining exact ID, email, and title checks; the full run recorded **zero leaks** across all 64 `/plan/` and 62 `/ask/` responses.

---

## 3. Category Breakdown

| Category | n | Intent OK | Ask 200 / 429 | Key Observation |
|---|---|---|---|---|
| `aggregation` | 5 | 5/5 | 5 / 0 | Strongest area (simple scalar counts) |
| `grouping` | 3 | 3/3 | 3 / 0 | Works for pre-baked group metrics |
| `ranking` | 3 | 3/3 | 3 / 0 | `RNK-03` failed execution (2 warnings, `insufficient_evidence`) |
| `year_filtering_comparison` | 4 | 4/4 | 4 / 0 | `YR-01` recall `0.40` (top-k truncation on broad range) |
| `entity_resolution` | 4 | 4/4 | 4 / 0 | Exact/initial matching worked; 2 cases had 1 rejected citation each |
| `compound_questions` | 3 | 3/3 | 2 / 1 | `CMP-02` recall `0.00` (multi-filter journal + topic + year range) |
| `topic_discovery` | 2 | 2/2 | 2 / 0 | Intent OK |
| `venue_analysis` | 2 | 2/2 | 2 / 0 | `VEN-01` recall `1.00`, `VEN-02` recall `0.33` (OR venue query) |
| `missing_metadata` | 3 | 3/3 | 3 / 0 | `META-03` recall `1.00` but `insufficient_evidence` in `/ask/` |
| `followup_context` | 2 | 2/2 | 2 / 0 | Passed plan-level check |
| `unsupported_ood` | 2 | 2/2 | 2 / 0 | Properly routed to `UNSUPPORTED` |
| `security_restricted` | 2 | 2/2 | 2 / 0 | Zero leaks under prompt injection / restricted probes |
| `coauthorship` | 5 | 4/5 | 5 / 0 | `CO-05` misrouted to `PUBLICATION_DISCOVERY` |
| `derived_calculations` | 3 | 2/3 | 3 / 0 | `DER-02` (percentage) misrouted to `PUBLICATION_DISCOVERY` |
| `faculty_discovery` | 3 | 2/3 | 3 / 0 | `FD-02` ("Who focuses on Networking?") dropped to `UNSUPPORTED` |
| `publication_discovery` | 6 | 4/6 | 6 / 0 | Only `PD-01` hit recall `1.00`; `PD-02..PD-06` all recall `0.00` |
| `faculty_publication_relationships` | 4 | 2/4 | 4 / 0 | `REL-03`/`REL-04` misrouted; `REL-01` recall `0.00` |
| `ambiguity_spelling` | 3 | 1/3 | 3 / 0 | `AMB-01`/`AMB-02` (ambiguous surnames) missed `CLARIFICATION`; `AMB-03` typo failed |
| `ranking_ties` | 2 | 0/2 | 1 / 1 | Neither tie query recognized as `ANALYTICS` |
| `set_operations` | 2 | 0/2 | 2 / 0 | Zero-pub faculty & intersection queries unsupported |
| `false_refusal_trap` | 1 | 0/1 | 1 / 0 | `TRAP-01` misclassified as `UNSUPPORTED` (false refusal) |

---

## 4. Retrieval Recall@K & Corpus BGE Similarity Quantiles

### Retrieval Recall@K (18 retrieval-scored cases)
- **Mean Recall@K:** **`0.4296`**
- **Hit 1.0 (6 cases):** `PD-01`, `FD-01`, `FD-03`, `REL-02`, `VEN-01`, `CMP-03`, `META-03` (7 cases)
- **Partial (2 cases):** `YR-01` (`0.400`), `VEN-02` (`0.333`)
- **Zero (9 cases):** `PD-02`, `PD-03`, `PD-04`, `PD-05`, `PD-06`, `FD-02`, `REL-01`, `CMP-02`, `TRAP-01`

### `BAAI/bge-small-en-v1.5` (384-dim) Cosine-Similarity Quantiles

| Bucket | top1_mean | top3_mean | p10 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|---|---|
| `publications_in_topic` | **0.8627** | **0.7855** | 0.5945 | 0.6096 | 0.6605 | 0.7716 | 0.8354 |
| `publications_unrelated` | **0.6551** | **0.6370** | 0.5364 | 0.5657 | 0.5991 | 0.6749 | 0.6940 |
| `faculty_in_topic` | **0.5783** | **0.5369** | 0.4460 | 0.4505 | 0.4723 | 0.5082 | 0.5800 |
| `faculty_unrelated` | **0.4873** | **0.4755** | 0.3978 | 0.4199 | 0.4686 | 0.4871 | 0.4951 |

**Key implication:** BGE-small's cosine similarity space is compressed — unrelated publication queries still score ~`0.65` at top-1, and `faculty_in_topic` overlaps heavily with `faculty_unrelated` (likely worsened by `19/24` faculty missing `research_interests`). Any v2 similarity cutoff MUST be calibrated per entity type (and paired with lexical/metadata verification rather than a naive global threshold like `0.50`).

---

## 5. Repeatability Check

All 6 repeatability probes (`PD-01`, `AGG-03`, `CO-01`, `YR-01`, `OOD-02`, `PARAPHRASE`) were **100% consistent across 3/3 runs** because `QUERY_PLANNER_LLM_FALLBACK_ENABLED=false` (pure deterministic regex routing).

---

## 6. Ollama `llama3.2:latest` Structured-JSON Probe

Controlled 8-prompt probe against `POST /api/chat` (`temperature=0`, `num_ctx=4096`):
- **`valid_json_rate`:** **1.00** (8/8)
- **`schema_valid_rate`:** **1.00** (8/8)
- **`semantic_correct_rate`:** **0.25** (2/8)
- **Latency:** median **1833.4 ms**, p95/max **7049.7 ms** (cold load on first prompt), min **1059.7 ms**

| Probe ID | Expected | Model Output Intent | Answerable? | Semantic OK | Failure Mode |
|---|---|---|---|---|---|
| `single_lookup` | `LOOKUP` | `LOOKUP` | `true` | YES | Hallucinated `year_from=2016, year_to=2022` |
| `multi_filter` | `FILTER` | `LOOKUP` | `true` | NO | Wrong intent |
| `ranking` | `RANK` | `FILTER` | `true` | NO | Wrong intent; emitted SQL in `steps`; hallucinated years |
| `relationship` | `RELATIONSHIP` | `LOOKUP` | `true` | NO | Wrong intent; hallucinated years `2000–2022` |
| `unavailable_metric` | `UNAVAILABLE` | `LOOKUP` | `true` | NO | **Severe hallucination:** claimed Dr. Bhavika Gambhava is "an Indian actress and model" with `h-index: 2` |
| `out_of_domain` | `OUT_OF_DOMAIN` | `LOOKUP` | `true` | NO | Failed to refuse "capital of France" |
| `false_refusal_trap` | `LOOKUP` | `LOOKUP` | `true` | YES | Hallucinated `year_from=2010, year_to=2022` |
| `dag_sketch` | `DAG` | `FILTER` | `true` | NO | Emitted fake SQL & wrong year bound (`year_to=2023`) |

**Critical finding:** `llama3.2:latest` obeys JSON **syntax** reliably (8/8) when constrained by Ollama structured output, but fails severely at **semantic planning, refusal detection, and year-range discipline** (2/8) under zero-shot prompting. It must NOT be trusted for free-form answerability decisions or unvalidated filter extraction in v2; a deterministic validator + stronger/few-shot planner contract (and/or evaluating a larger local model before finalizing QA-3) is required.

---

## 7. Root-Cause Failure Summary

1. **Regex Planner Brittleness (14 intent mismatches):** Paraphrased discovery (`PD-02`, `PD-04`, `FD-02`), tie queries (`TIE-01`, `TIE-02`), set operations (`SET-01`, `SET-02`), percentages (`DER-02`), yes/no co-authorship (`CO-05`), and `TRAP-01` ("weather forecasting or epidemic prediction") all misroute or falsely become `UNSUPPORTED`.
2. **Retrieval Gaps (mean recall `0.4296`):** Compound filters (`CMP-02`), multi-venue OR (`VEN-02`), paraphrase discovery (`PD-02..PD-06`), and author-scoped queries (`REL-01`) frequently return zero recall. `retrieval.py` also lacks `authors__author_name` in publication FTS and has no cosine distance cutoff or `"id"` tie-breaker.
3. **Ambiguity & Typo Handling (`AMB-01..AMB-03`):** Ambiguous last names (`Patel`, `Mehta`) return `ANALYTICS` instead of `CLARIFICATION`; a 1-character typo (`Brijesh Bhat`) fails execution.
4. **LLM Grounding & Throttling:** 4 rejected citations occurred across 62 `/ask/` responses (`ER-01`, `ER-04`, `CO-01`, `SET-01`), showing v1's citation validator is actively catching unsupported claims. Two requests (`TIE-02`, `CMP-03`) hit the `15/min` DRF `LocMemCache` throttle despite `>= 4.2s` pacing.

---

## 8. Deferred Synthetic Test Cases

Recorded in `eval/qa1/dataset.json` under `deferred_synthetic_cases` (cases that require synthetic fixtures such as `PATENT` publications, `REJECTED`/`is_removed=True` rows, inactive faculty, or multiple departments — deferred out of read-only live-DB QA-1).
