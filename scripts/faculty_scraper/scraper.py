"""CLI entry point for the standalone DDU faculty directory scraper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .exporters import export_faculty_seed
from .extractors import ScraperFetchError, extract_faculty_from_html, fetch_html
from .normalizers import normalize_department
from .validators import validate_and_flag_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect publicly available DDU faculty directory metadata into JSON/CSV seed files."
    )
    parser.add_argument(
        "--department",
        required=True,
        help="Target department code or name (e.g. CE, 'Computer Engineering').",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--url", help="Live official DDU faculty directory URL.")
    source_group.add_argument("--input-html", help="Path to an offline HTML fixture file.")
    parser.add_argument(
        "--output-dir",
        default="fixtures/faculty_seed",
        help="Output directory for faculty_seed.json, faculty_seed.csv, and faculty_seed_report.json.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional base URL to resolve relative profile links when using --input-html.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dept_code = normalize_department(args.department)
    if not dept_code:
        print("Error: --department cannot be blank.", file=sys.stderr)
        return 2

    if args.url:
        try:
            html = fetch_html(args.url)
        except ScraperFetchError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        source_url = args.url
        source_urls = [args.url]
        input_file = None
    else:
        html_path = Path(args.input_html)
        if not html_path.is_file():
            print(f"Error: HTML file not found: {html_path}", file=sys.stderr)
            return 2
        html = html_path.read_text(encoding="utf-8")
        source_url = args.base_url
        source_urls = [args.base_url] if args.base_url else []
        input_file = str(html_path)

    records = extract_faculty_from_html(
        html,
        department=dept_code,
        source_url=source_url,
    )
    if not records:
        print("Error: No faculty records could be extracted from source.", file=sys.stderr)
        return 1

    validation_summary = validate_and_flag_records(
        records,
        expected_department=dept_code,
    )
    paths = export_faculty_seed(
        records=records,
        validation_summary=validation_summary,
        department=dept_code,
        source_urls=source_urls,
        output_dir=args.output_dir,
        input_file=input_file,
    )
    print(
        f"Extracted {len(records)} records ({len(validation_summary['valid_records'])} valid) -> {paths['json']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
