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
    "qualifications",
    "experience",
    "aicte_id",
    "faculty_type",
    "institutional_email",
    "official_profile_url",
    "photo_url",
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


def filter_teaching_staff_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter faculty records to exact 'Teaching Staff' matches (preserving original dicts)."""
    included: list[dict[str, Any]] = []
    non_teaching_excluded = 0
    unknown_or_missing_excluded = 0

    for rec in records:
        raw_type = rec.get("faculty_type")
        trimmed = raw_type.strip() if isinstance(raw_type, str) else ""
        if trimmed == "Teaching Staff":
            included.append(rec)
        elif trimmed == "Non Teaching Staff":
            non_teaching_excluded += 1
        else:
            unknown_or_missing_excluded += 1

    summary = {
        "total_input_records": len(records),
        "teaching_staff_included": len(included),
        "non_teaching_staff_excluded": non_teaching_excluded,
        "unknown_or_missing_excluded": unknown_or_missing_excluded,
    }
    return included, summary


def export_teaching_staff_seed(
    *,
    input_json: str | Path,
    output_json: str | Path,
) -> dict[str, int]:
    """Read a scraped seed JSON and write a filtered Teaching Staff JSON without altering inputs."""
    in_path = Path(input_json)
    out_path = Path(output_json)
    records = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {in_path}")

    included, summary = filter_teaching_staff_records(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(included, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
