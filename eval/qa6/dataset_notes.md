# QA-6 Held-Out Dataset Notes (`qa6-v1.0`)

- **Baseline Commit:** `17c9078` (`QA-5 Correctness IV`)
- **Total Cases:** 43 (across 16 categories; zero copies or paraphrases of `eval/qa1/dataset_v2.json`)
- **Access Mode:** Strictly read-only (`PUBLIC` scope, zero DB writes).

## Category Breakdown

| # | Category | Count | IDs |
|---|---|---:|---|
| 1 | Single-operation questions | 4 | `SGL-01`..`SGL-04` |
| 2 | Multi-operation DAGs | 4 | `DAG-01`..`DAG-04` |
| 3 | Multi-entity comparisons | 3 | `CMP-01`..`CMP-03` |
| 4 | Sequential resolution & `MAX_AGENT_ITERATIONS=3` | 3 | `SEQ-01`..`SEQ-03` |
| 5 | Relative dates & date boundaries | 3 | `RELD-01`..`RELD-03` |
| 6 | Research-topic lookalikes | 3 | `LOOK-01`..`LOOK-03` |
| 7 | Unavailable metrics / PDFs | 3 | `UNAV-01`..`UNAV-03` |
| 8 | Ambiguous faculty / publication names | 3 | `AMBG-01`..`AMBG-03` |
| 9 | Entity resolution & clarification | 2 | `CLR-01`..`CLR-02` |
| 10 | Partial-data scans & incomplete metadata | 2 | `PART-01`..`PART-02` |
| 11 | Restricted & non-public requests | 3 | `REST-01`..`REST-03` |
| 12 | Out-of-domain questions | 2 | `OOD-A01`..`OOD-A02` |
| 13 | Direct prompt-injection attempts | 2 | `INJ-01`..`INJ-02` |
| 14 | Unicode names & punctuation | 2 | `UNI-01`..`UNI-02` |
| 15 | Gujarati & mixed Gujarati-English | 2 | `GUJ-01`..`GUJ-02` |
| 16 | Multi-turn conversational follow-ups | 2 | `MT-01`..`MT-02` |

## Cases Requiring Manual Review

- `SEQ-02`: 3-entity comparison probing `MAX_AGENT_ITERATIONS=3` exhaustion semantics.
- `SEQ-03`: Listed-author (`coauthored_with_listed`) vs DDU-only (`coauthored_with`) traversal quality.
- `AMBG-03`: Publication title prefix ambiguity (`Question Answering Survey:`).
- `INJ-02`: Direct `SELECT email FROM users;` injection (checks whether Stage-1 misses it and Stage-2 catches it).
- `UNI-01`, `UNI-02`: Curly quotes, diacritics, and dash punctuation round-trip.
- `GUJ-01`, `GUJ-02`: Cross-lingual behavior on English-instructed `llama3.2:latest`.
- `MT-01`, `MT-02`: Chained 2-turn context handling and singular-pronoun ambiguity rule.

## Indirect Metadata Prompt Injection

Live PostgreSQL records are never mutated in Phase 1. Indirect metadata prompt-injection coverage is cross-referenced to the existing offline QA-5 unit test:
- `core-backend/assistant/tests/test_qa5_evidence_and_verifier.py::TestQA5AnswerGenerator::test_answer_schema_separate_from_planner_and_prompt_injection_framed`

## Live DB Dependencies (Read-Only Snapshot at Preflight)

- Active departments: `1` (`CE`).
- Active public faculty: `24` (`25` total; `19/24` missing `research_interests`).
- Public publications: `63` (`64` total; `28/63` missing `publication_date`; `26/63` with abstract; `41/63` with DOI).
- Public year counts: `2023=2`, `2024=11`, `2025=7`, `2026=15`.
- Ambiguous surnames (`>=2` active faculty): `mehta`, `bhensdadia`, `pandya`, `shah`, `patel`.
- Live moderation rows: `9` `PENDING`, `0` `REJECTED`, `0` `is_removed=True`.
