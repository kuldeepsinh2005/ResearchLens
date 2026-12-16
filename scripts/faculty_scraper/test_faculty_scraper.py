"""Offline unit and CLI tests for scripts.faculty_scraper."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.faculty_scraper.exporters import filter_teaching_staff_records
from scripts.faculty_scraper.extractors import (
    ScraperFetchError,
    extract_faculty_from_html,
    fetch_html,
)
from scripts.faculty_scraper.normalizers import (
    normalize_department,
    normalize_email,
    normalize_name,
    normalize_url,
)
from scripts.faculty_scraper.scraper import main
from scripts.faculty_scraper.validators import validate_and_flag_records

SAMPLE_HTML = """
<html>
  <body>
    <div class="faculty-card">
      <h3 class="faculty-name">  Dr.   Alice   Sharma  </h3>
      <span class="designation"> Professor &amp; Head </span>
      <a href="mailto:Alice.Sharma@DDU.AC.IN">alice.sharma@ddu.ac.in</a>
      <a class="profile-link" href="/faculty/alice-sharma">Profile</a>
      <a href="https://scholar.google.com/citations?user=AbCdEf123456&hl=en">Scholar</a>
      <a href="https://orcid.org/0000-0002-1825-0097">ORCID</a>
    </div>
    <div class="faculty-card">
      <h3 class="faculty-name">Dr. Alice  Sharmaa</h3>
      <span class="designation">Assistant Professor</span>
      <a href="mailto:alice.sharma@ddu.ac.in">duplicate email</a>
      <a class="profile-link" href="/faculty/alice-sharma">Profile</a>
    </div>
    <div class="faculty-card">
      <h3 class="faculty-name">Prof. Missing Email</h3>
    </div>
  </body>
</html>
"""


def test_normalizers():
    assert normalize_name("  Dr.   Alice   Sharma ") == "Dr. Alice Sharma"
    assert normalize_email("  MAILTO:Alice@DDU.AC.IN ") == "alice@ddu.ac.in"
    assert normalize_url("HTTPS://Scholar.Google.com/citations?user=XYZ") == (
        "https://scholar.google.com/citations?user=XYZ"
    )
    assert normalize_department("Computer Engineering") == "CE"
    assert normalize_department("it") == "IT"


def test_extract_faculty_and_missing_elements():
    records = extract_faculty_from_html(
        SAMPLE_HTML,
        department="Computer Engineering",
        source_url="https://www.ddu.ac.in/ce-faculty",
    )
    assert len(records) == 3

    first = records[0]
    assert first["full_name"] == "Dr. Alice Sharma"
    assert first["designation"] == "Professor & Head"
    assert first["department"] == "CE"
    assert first["institutional_email"] == "alice.sharma@ddu.ac.in"
    assert first["official_profile_url"] == "https://www.ddu.ac.in/faculty/alice-sharma"
    assert first["scholar_id"] == "AbCdEf123456"
    assert first["orcid"] == "0000-0002-1825-0097"
    assert first["source_url"] == "https://www.ddu.ac.in/ce-faculty"

    missing = records[2]
    assert missing["full_name"] == "Prof. Missing Email"
    assert missing["designation"] is None
    assert missing["institutional_email"] is None


def test_validation_duplicates_and_similar_names():
    records = extract_faculty_from_html(
        SAMPLE_HTML,
        department="CE",
        source_url="https://www.ddu.ac.in/ce-faculty",
    )
    summary = validate_and_flag_records(records, expected_department="CE")

    assert len(summary["valid_records"]) == 2
    assert summary["records_with_missing_fields"] == 1
    assert len(summary["validation_failures"]) == 1
    assert any(d["type"] == "DUPLICATE_EMAIL" for d in summary["duplicate_warnings"])
    assert any(d["type"] == "DUPLICATE_PROFILE_URL" for d in summary["duplicate_warnings"])
    assert any(f["type"] == "SIMILAR_NAME" for f in summary["manual_review_flags"])


def test_validation_invalid_email_url_and_department_mismatch():
    bad_records = [
        {
            "full_name": "Dr. Bad",
            "designation": "Professor",
            "department": "IT",
            "institutional_email": "not-an-email",
            "official_profile_url": "ftp://invalid.example",
        }
    ]
    summary = validate_and_flag_records(bad_records, expected_department="CE")
    assert summary["valid_records"] == []
    assert len(summary["validation_failures"]) == 1
    errs = " ".join(summary["validation_failures"][0]["errors"])
    assert "Invalid email format" in errs
    assert "Invalid URL" in errs
    assert "Inconsistent department" in errs


def test_cli_offline_fixture_and_exports(tmp_path: Path):
    fixture = tmp_path / "ce.html"
    fixture.write_text(SAMPLE_HTML, encoding="utf-8")
    out_dir = tmp_path / "out"

    exit_code = main(
        [
            "--department",
            "CE",
            "--input-html",
            str(fixture),
            "--base-url",
            "https://www.ddu.ac.in/ce-faculty",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    json_file = out_dir / "faculty_seed.json"
    csv_file = out_dir / "faculty_seed.csv"
    report_file = out_dir / "faculty_seed_report.json"
    assert json_file.is_file()
    assert csv_file.is_file()
    assert report_file.is_file()

    exported = json.loads(json_file.read_text(encoding="utf-8"))
    assert len(exported) == 3

    with csv_file.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        assert len(rows) == 3
        assert rows[0]["institutional_email"] == "alice.sharma@ddu.ac.in"
        for col in ("qualifications", "experience", "aicte_id", "faculty_type", "photo_url"):
            assert col in reader.fieldnames

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["extracted_count"] == 3
    assert report["valid_count"] == 2
    assert report["records_with_missing_fields"] == 1
    assert report["source_urls"] == ["https://www.ddu.ac.in/ce-faculty"]
    assert report["input_file"] == str(fixture)


def test_cli_offline_without_base_url_traceability(tmp_path: Path):
    html = """
    <div class="faculty-card">
      <h3 class="faculty-name">Dr. Offline Only</h3>
      <span class="designation">Professor</span>
      <a href="mailto:offline@ddu.ac.in">offline@ddu.ac.in</a>
      <a class="profile-link" href="https://www.ddu.ac.in/faculty/offline">Profile</a>
    </div>
    """
    fixture = tmp_path / "offline.html"
    fixture.write_text(html, encoding="utf-8")
    out_dir = tmp_path / "out_no_base"

    assert main(["--department", "CE", "--input-html", str(fixture), "--output-dir", str(out_dir)]) == 0
    report = json.loads((out_dir / "faculty_seed_report.json").read_text(encoding="utf-8"))
    assert report["source_urls"] == []
    assert report["input_file"] == str(fixture)


def test_profile_url_classification_email_boundaries_and_orcid_checksum():
    tricky_html = """
    <html><body>
      <div class="faculty-card">
        <h3 class="faculty-name">Dr. Boundary Test</h3>
        <span class="designation">Associate Professor</span>
        <a href="#bio">Bio Anchor</a>
        <a href="javascript:void(0)">JS Link</a>
        <a href="/downloads/cv.pdf">Download CV</a>
        <a href="/departments/ce">CE Breadcrumb</a>
        <a href="/faculty/boundary-test">Faculty Page</a>
        <a href="https://scholar.google.com/citations?user=XyZ123456789">Scholar</a>
        <a href="https://orcid.org/0000-0002-1825-0098">Invalid Checksum ORCID</a>
        <p>Invalid plain ORCID 0000-0001-2345-6780 and valid 0000-0002-1694-233X</p>
        <p>Contact: john@ddu.ac.inPhone: 123</p>
        <p>Actual: Jane.Doe@DDU.AC.IN.</p>
      </div>
    </body></html>
    """
    records = extract_faculty_from_html(
        tricky_html,
        department="CE",
        source_url="https://www.ddu.ac.in/ce-faculty",
    )
    assert len(records) == 1
    rec = records[0]
    assert rec["official_profile_url"] == "https://www.ddu.ac.in/faculty/boundary-test"
    assert rec["scholar_id"] == "XyZ123456789"
    assert rec["orcid"] == "0000-0002-1694-233X"
    assert rec["institutional_email"] == "jane.doe@ddu.ac.in"


def test_scholar_and_official_profile_hostname_validation():
    # Deceptive Scholar domains, unrelated external faculty/profile URLs,
    # deceptive DDU suffix, nav/breadcrumb links, and source listing URL must all be rejected;
    # genuine regional/case-insensitive Scholar URL and www/non-www DDU profile URL must work.
    html = """
    <html><body>
      <div class="faculty-card">
        <h3 class="faculty-name">Dr. Host Guard</h3>
        <span class="designation">Professor</span>
        <nav><a class="profile-link" href="/faculty/nav-item">Nav Profile</a></nav>
        <a class="breadcrumb" href="/faculty/breadcrumb-item">Breadcrumb Profile</a>
        <a href="https://www.ddu.ac.in/ce-faculty#top">Source Listing Self</a>
        <a href="https://scholar.google.com.evil.example/citations?user=Fake123456">Evil Scholar 1</a>
        <a href="https://not-scholar.google.com/citations?user=Fake234567">Evil Scholar 2</a>
        <a href="https://scholar.google.com.example.org/citations?user=Fake345678">Evil Scholar 3</a>
        <a href="https://SCHOLAR.GOOGLE.CO.IN/citations?user=RealIn123456">Real Scholar IN</a>
        <a class="profile-link" href="https://example.com/faculty/profile/host-guard">External Profile</a>
        <a class="profile-link" href="https://ddu.ac.in.evil.example/faculty/host-guard">Deceptive DDU</a>
        <a class="profile-link" href="https://ddu.ac.in/faculty/host-guard">Official DDU Non-WWW</a>
      </div>
    </body></html>
    """
    records = extract_faculty_from_html(
        html,
        department="CE",
        source_url="https://www.ddu.ac.in/ce-faculty",
    )
    assert len(records) == 1
    rec = records[0]
    assert rec["scholar_profile_url"] == "https://scholar.google.co.in/citations?user=RealIn123456"
    assert rec["scholar_id"] == "RealIn123456"
    assert rec["official_profile_url"] == "https://ddu.ac.in/faculty/host-guard"

    # When source_url is unavailable, do not guess any external link as official_profile_url
    no_source_records = extract_faculty_from_html(
        '<div class="faculty-card"><h3 class="faculty-name">Dr. No Source</h3>'
        '<a class="profile-link" href="https://www.ddu.ac.in/faculty/no-source">Profile</a></div>',
        department="CE",
        source_url=None,
    )
    assert len(no_source_records) == 1
    assert no_source_records[0]["official_profile_url"] is None


def test_cli_errors_and_http_failure(tmp_path: Path):
    # Missing input file -> non-zero exit
    assert main(["--department", "CE", "--input-html", str(tmp_path / "missing.html")]) == 2

    # Empty HTML -> non-zero exit
    empty_html = tmp_path / "empty.html"
    empty_html.write_text("<html><body></body></html>", encoding="utf-8")
    assert main(["--department", "CE", "--input-html", str(empty_html)]) == 1

    # Mocked HTTP 500 -> ScraperFetchError
    mock_resp = MagicMock(status_code=500, text="Server Error")
    with patch("scripts.faculty_scraper.extractors._http_requests") as mock_req:
        mock_req.get.return_value = mock_resp
        with pytest.raises(ScraperFetchError):
            fetch_html("https://www.ddu.ac.in/ce-faculty", min_delay=0)


def test_fot_faculty_member_card_structure_and_optional_fields():
    fot_html = """
    <html><body>
      <div class="faculty-member-card">
        <div class="faculty-member-photo-wrap">
          <img class="faculty-member-photo" src="/uploads/faculty-members/sample.jpg" alt="Dr. C. K. Bhensdadia" />
        </div>
        <h3 class="faculty-member-name">Dr. C. K. Bhensdadia</h3>
        <div class="faculty-member-designation">Professor &amp; Head</div>
        <div class="faculty-member-meta-list">
          <div class="faculty-member-meta-item faculty-member-meta-item--faculty"><span>Faculty of Technology</span></div>
          <div class="faculty-member-meta-item faculty-member-meta-item--dept"><span>Computer Engineering</span></div>
          <div class="faculty-member-meta-item faculty-member-meta-item--edu"><span>PhD, M.Tech (IIT-B)</span></div>
          <div class="faculty-member-meta-item faculty-member-meta-item--exp"><span>35 Years</span></div>
          <div class="faculty-member-meta-item faculty-member-meta-item--aicte"><span>AICTE ID: 1-4755019014</span></div>
        </div>
        <div class="faculty-member-email-wrap">
          <a class="faculty-member-email" href="mailto:ckbhensdadia@ddu.ac.in"><span>ckbhensdadia@ddu.ac.in</span></a>
        </div>
        <span class="faculty-type-badge">Teaching Staff</span>
        <div><a href="/faculty-member/dr-c-k-bhensdadia"><span>View Profile</span></a></div>
      </div>
      <div class="faculty-member-card">
        <h3 class="faculty-member-name">Prof. Minimal Card</h3>
      </div>
    </body></html>
    """
    records = extract_faculty_from_html(
        fot_html,
        department="CE",
        source_url="https://fot.ddu.ac.in/faculty-members?faculty_id=1&department_id=1&fid=1&did=1",
    )
    assert len(records) == 2

    first = records[0]
    assert first["full_name"] == "Dr. C. K. Bhensdadia"
    assert first["designation"] == "Professor & Head"
    assert first["department"] == "CE"
    assert first["qualifications"] == "PhD, M.Tech (IIT-B)"
    assert first["experience"] == "35 Years"
    assert first["aicte_id"] == "1-4755019014"
    assert first["faculty_type"] == "Teaching Staff"
    assert first["institutional_email"] == "ckbhensdadia@ddu.ac.in"
    assert first["official_profile_url"] == "https://fot.ddu.ac.in/faculty-member/dr-c-k-bhensdadia"
    assert first["photo_url"] == "https://fot.ddu.ac.in/uploads/faculty-members/sample.jpg"

    minimal = records[1]
    assert minimal["full_name"] == "Prof. Minimal Card"
    assert minimal["department"] == "CE"
    assert minimal["designation"] is None
    assert minimal["qualifications"] is None
    assert minimal["experience"] is None
    assert minimal["aicte_id"] is None
    assert minimal["institutional_email"] is None

    assert extract_faculty_from_html("<html><body><p>Unrelated</p></body></html>", department="CE") == []


def test_ddu_faculty_debug_snapshot_extraction():
    snapshot_path = Path(__file__).resolve().parents[2] / "ddu_faculty_debug.html"
    assert snapshot_path.is_file()
    html = snapshot_path.read_text(encoding="utf-8")
    source_url = "https://fot.ddu.ac.in/faculty-members?faculty_id=1&department_id=1&fid=1&did=1"

    records = extract_faculty_from_html(html, department="CE", source_url=source_url)
    assert len(records) == 26

    first = records[0]
    assert first["full_name"] == "Dr. C. K. Bhensdadia"
    assert first["designation"] == "Professor & Head"
    assert first["department"] == "CE"
    assert first["qualifications"] == "PhD, M.Tech (IIT-B)"
    assert first["experience"] == "35 Years"
    assert first["aicte_id"] == "1-4755019014"
    assert first["institutional_email"] == "ckbhensdadia@ddu.ac.in"
    assert first["official_profile_url"] == "https://fot.ddu.ac.in/faculty-member/dr-c-k-bhensdadia"
    assert first["photo_url"].startswith("https://fot.ddu.ac.in/uploads/faculty-members/")

    second = records[1]
    assert second["full_name"] == "Dr. Brijesh S. Bhatt"
    assert second["designation"] == "Professor"
    assert second["department"] == "CE"
    assert second["qualifications"] == "PhD(IIT-B)"
    assert second["experience"] == "24 Years"
    assert second["aicte_id"] == "1-4755535580"
    assert second["institutional_email"] == "brij.ce@ddu.ac.in"
    assert second["official_profile_url"] == "https://fot.ddu.ac.in/faculty-member/dr-brijesh-s-bhatt"
    assert second["photo_url"].startswith("https://fot.ddu.ac.in/uploads/faculty-members/")

    summary = validate_and_flag_records(records, expected_department="CE")
    assert len(summary["valid_records"]) == 26
    assert summary["validation_failures"] == []

    by_name = {rec["full_name"]: rec for rec in records}
    mrudang = by_name["Dr. Mrudang T. Mehta"]
    assert mrudang["designation"] == "Associate Professor"
    assert mrudang["qualifications"] == "PhD,M.Tech(IIT-R)"
    assert mrudang["aicte_id"] is None

    niyati = by_name["Prof. Niyati J. Buch"]
    assert niyati["designation"] == "Assistant Professor"
    assert niyati["qualifications"] == "PhD(Pursuing)"
    assert niyati["aicte_id"] == "1-4761096046"


def test_validation_aicte_truncated_designation_and_photo_url():
    bad = [
        {
            "full_name": "Dr. Bad Meta",
            "designation": "Assistant",
            "department": "CE",
            "institutional_email": "bad.meta@ddu.ac.in",
            "qualifications": "Professor PhD",
            "aicte_id": "PhD,M.Tech",
            "photo_url": "ftp://bad.example/photo.jpg",
        }
    ]
    summary = validate_and_flag_records(bad, expected_department="CE")
    assert summary["valid_records"] == []
    errs = " ".join(summary["validation_failures"][0]["errors"])
    assert "Invalid AICTE ID format" in errs
    assert "Truncated designation" in errs
    assert "Qualifications contain designation text" in errs
    assert "Invalid URL in photo_url" in errs


def test_filter_teaching_staff_records_preserves_fields_and_excludes_others():
    sample = [
        {"full_name": "Dr. A", "faculty_type": "Teaching Staff", "extra": 1},
        {"full_name": "Prof. B", "faculty_type": "  Teaching Staff  ", "orcid": None},
        {"full_name": "Mr. C", "faculty_type": "Non Teaching Staff"},
        {"full_name": "Ms. D", "faculty_type": None},
        {"full_name": "Mr. E", "faculty_type": ""},
        {"full_name": "Dr. F", "faculty_type": "Visiting Faculty"},
        {"full_name": "Dr. G"},
    ]
    included, summary = filter_teaching_staff_records(sample)
    assert summary == {
        "total_input_records": 7,
        "teaching_staff_included": 2,
        "non_teaching_staff_excluded": 1,
        "unknown_or_missing_excluded": 4,
    }
    assert included == [sample[0], sample[1]]
