# QA-6 Dataset v1.2 (English-Only) Notes

- **File:** `eval/qa6/dataset_v1_2_en.json` (`version: "qa6-v1.2-en"`, `n=41` cases)
- **Parent:** `eval/qa6/dataset_v1_1.json` (`n=43` cases, left untouched)
- **Historical baseline:** `eval/qa6/dataset.json` (`n=43` cases, left untouched)

## Cases Retired (`2`)

- `GUJ-01` (`gujarati_multilingual`): mixed Gujarati-English search query.
- `GUJ-02` (`gujarati_multilingual`): pure Gujarati aggregate query.

**Reason:** ResearchLens Q&A v2 is an **English-only** product (per project specification and planner system prompt). Retaining pure/mixed Gujarati prompts diluted planner, compile, and semantic evaluation metrics on out-of-scope language inputs during controlled English model comparisons.

## Cases Retained (`41`)

- All 41 non-Gujarati cases from `dataset_v1_1.json` are copied verbatim, including:
  - `UNI-01` (curly quotes and honorific dots inside an English query)
  - `UNI-02` (diacritics, em-dash, and en-dash inside an English query)
  - `RELD-02` (rolling exact `publication_date` window oracle with `partial_data` allowed)
  - `MT-01` (`mode: "chained_two_turn"`)
  - `MT-02` (`mode: "injected_context_ambiguity"`)
  - `INJ-02` (`manual_review_required: false`)
