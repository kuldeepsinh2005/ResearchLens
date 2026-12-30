# ResearchLens — DDU Faculty Scraper

Standalone utility for collecting publicly available faculty directory metadata from official DDU pages (or offline HTML fixtures) into reviewed seed files without connecting to Django or PostgreSQL.

## Requirements

- Python 3.11+
- Install runtime dependencies from `scripts/faculty_scraper/requirements.txt`:

```bash
pip install -r scripts/faculty_scraper/requirements.txt
```

- `beautifulsoup4`
- `httpx` (or optional `requests` if already installed)
- `pytest` (only needed to run `test_faculty_scraper.py`)

## CLI Usage

### Live DDU Page

```bash
python -m scripts.faculty_scraper.scraper \
  --department CE \
  --url https://www.ddu.ac.in/computer-engineering-faculty \
  --output-dir fixtures/ce_seed
```

### Offline HTML Fixture

```bash
python -m scripts.faculty_scraper.scraper \
  --department CE \
  --input-html path/to/ddu_ce_faculty.html \
  --output-dir fixtures/ce_seed
```

## Output Files

- `faculty_seed.json` — Normalized faculty records ready for manual review and `manage.py import_faculty`.
- `faculty_seed.csv` — Tabular export of the same extracted records.
- `faculty_seed_report.json` — Extraction metadata, missing-field counts, duplicate warnings, validation failures, and similar-name manual review flags.

## Supported Fields

- `full_name`
- `designation`
- `department`
- `institutional_email`
- `official_profile_url`
- `scholar_profile_url`
- `scholar_id`
- `orcid`
- `source_url`

## Manual Review Procedure

1. Inspect `faculty_seed_report.json` for `validation_failures`, `duplicate_warnings`, and `manual_review_flags`.
2. Fill in missing institutional emails or designations only from verified official DDU sources (never guess emails).
3. Remove or correct invalid records in `faculty_seed.json`.
4. Run a dry-run import before writing to PostgreSQL:

```bash
docker compose exec -T backend python manage.py import_faculty /path/to/faculty_seed.json --dry-run
```
