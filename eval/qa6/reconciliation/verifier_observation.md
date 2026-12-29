# QA-5 Answer Verifier Observation (`RELD-01`)

- **Case:** `RELD-01` (`"How many publications have a publication year equal to the current calendar year?"`)
- **Result type:** `AggregateResult` (`scalar_value=15`, `valid_citations=[]`)
- **Verification status:** `partially_verified`
- **Verification issue logged (`raw_results.jsonl`):**
  ```json
  {
    "code": "invalid_citation_stripped",
    "severity": "peripheral",
    "message": "Removed unverified citation tag(s): P1, A1.",
    "segment_index": 0
  }
  ```
- **Final verified answer:** `"There are 15 publications with a publication year equal to the current calendar year."`

## Root Cause Found in `core-backend/assistant/answer_generator.py`

- In `_SYSTEM_PROMPT` (lines 59–61), the instruction includes literal example citation tags:
  `"opaque citation tags copied strictly from evidence.valid_citations (e.g. 'P1', 'F1', 'D1', 'A1')"`
- When `evidence.valid_citations` is empty (`AggregateResult` scalar), `llama3.2:latest` still copied the example tags `[P1]` and `[A1]` from `_SYSTEM_PROMPT`.
- **Verifier assessment:** QA-5's `answer_verifier.py` behaved **correctly and safely** — it detected both unsupported tags as `invalid_citation_stripped`, removed them, preserved the factually correct scalar answer (`15`), and downgraded status to `partially_verified`.
- **Production change status:** **None made** in Stage 0/1 (QA-5 remains untouched per rules). A later approved Stage 3 / Phase 2 fix could omit literal example tags when `valid_citations` is empty (or instruct `"valid_citations is empty; output citations=[] and no bracketed tags"`).
