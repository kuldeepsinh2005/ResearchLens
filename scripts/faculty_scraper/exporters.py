"""Export scraped faculty records and audit reports to JSON and CSV."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CSV_FIELDNAMES = (
    "full_name",
    "designation",
    "department",
    "institutional_email",
    "official_profile_url",
    "scholar_profile_url",
    "scholar_id",
    "orcid",
    "source_url",
)


def export_faculty_seed(
    *,
    records: list[dict[str, Any]],
    validation_summary: dict[str, Any],
    department: str,
    source_urls: list[str],
    output_dir: str | Path,
    input_file: str | None = None,
) -> dict[str, Path]:
    """Write faculty_seed.json, faculty_seed.csv, and faculty_seed_report.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "faculty_seed.json"
    csv_path = out_path / "faculty_seed.csv"
    report_path = out_path / "faculty_seed_report.json"

    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for rec in records:
            writer.writerow({field: rec.get(field) or "" for field in CSV_FIELDNAMES})

    report = {
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "source_urls": source_urls,
        "input_file": input_file,
        "department": department,
        "extracted_count": len(records),
        "valid_count": len(validation_summary["valid_records"]),
        "records_with_missing_fields": validation_summary["records_with_missing_fields"],
        "duplicate_warnings": validation_summary["duplicate_warnings"],
        "validation_failures": validation_summary["validation_failures"],
        "manual_review_flags": validation_summary["manual_review_flags"],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "json": json_path,
        "csv": csv_path,
        "report": report_path,
    }
