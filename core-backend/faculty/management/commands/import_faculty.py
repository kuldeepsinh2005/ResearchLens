"""Idempotent faculty database seeding management command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from django.core.exceptions import ValidationError as DjangoValidationError
from django.core.management.base import BaseCommand, CommandError
from django.core.validators import URLValidator, validate_email
from django.db import transaction
from rest_framework.exceptions import ValidationError as DrfValidationError

from accounts.models import User, UserRole
from departments.models import Department
from faculty.identifiers import (
    normalize_openalex_id,
    normalize_orcid,
    normalize_scholar_id,
)
from faculty.models import FacultyProfile


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split()).strip()
    return cleaned or None


def _resolve_department(raw_dept: Any) -> Department | None:
    dept_str = _clean_str(raw_dept)
    if not dept_str:
        return None
    dept = Department.objects.filter(code__iexact=dept_str).first()
    if dept is not None:
        return dept
    return Department.objects.filter(name__iexact=dept_str).first()


class Command(BaseCommand):
    help = "Import reviewed faculty seed JSON idempotently into User and FacultyProfile."

    def add_arguments(self, parser):
        parser.add_argument("seed_path", type=str, help="Path to faculty_seed.json")
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate and preview import outcomes without writing to the database.",
        )
        parser.add_argument(
            "--default-password",
            type=str,
            default="1234567890",
            help="Initial temporary password for newly created faculty accounts.",
        )

    def handle(self, *args, **options):
        seed_path = Path(options["seed_path"])
        dry_run: bool = options["dry_run"]
        default_password: str = options["default_password"]

        if not default_password or not default_password.strip() or len(default_password) < 8:
            raise CommandError("Default password must be at least 8 non-empty characters.")

        if not seed_path.is_file():
            raise CommandError(f"Seed file not found: {seed_path}")

        try:
            raw_data = json.loads(seed_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CommandError(f"Unable to parse JSON seed file: {exc}") from exc

        if not isinstance(raw_data, list):
            raise CommandError("Seed JSON must be a list of faculty records.")

        summary: dict[str, Any] = {
            "dry_run": dry_run,
            "created": 0,
            "existing_preserved": 0,
            "updated_missing_metadata": 0,
            "skipped": 0,
            "invalid": 0,
            "failed": 0,
            "issues": [],
        }
        url_validator = URLValidator(schemes=["http", "https"])

        # Identify duplicate normalized institutional emails across the entire seed file first.
        email_counts: dict[str, int] = {}
        for entry in raw_data:
            if isinstance(entry, dict):
                raw_em = _clean_str(entry.get("institutional_email"))
                if raw_em:
                    norm_em = raw_em.lower()
                    email_counts[norm_em] = email_counts.get(norm_em, 0) + 1
        duplicate_emails = {em for em, cnt in email_counts.items() if cnt > 1}

        for idx, entry in enumerate(raw_data):
            if not isinstance(entry, dict):
                summary["invalid"] += 1
                summary["issues"].append({"index": idx, "reason": "Record must be a JSON object."})
                continue

            full_name = _clean_str(entry.get("full_name"))
            designation = _clean_str(entry.get("designation"))
            raw_email = _clean_str(entry.get("institutional_email"))
            email = raw_email.lower() if raw_email else None
            department = _resolve_department(entry.get("department"))

            validation_errors: list[str] = []
            if not full_name:
                validation_errors.append("full_name is required.")
            if not designation:
                validation_errors.append("designation is required.")
            if not email:
                validation_errors.append("institutional_email is required.")
            else:
                try:
                    validate_email(email)
                except DjangoValidationError:
                    validation_errors.append("institutional_email is not a valid email address.")
            if department is None:
                validation_errors.append("Valid existing department (code or name) is required.")
            elif not department.is_active:
                validation_errors.append(f"Department '{department.code}' is inactive.")

            optional_urls: dict[str, str | None] = {}
            for url_field in ("official_profile_url", "scholar_profile_url"):
                u_val = _clean_str(entry.get(url_field))
                if u_val:
                    try:
                        url_validator(u_val)
                        optional_urls[url_field] = u_val
                    except DjangoValidationError:
                        validation_errors.append(f"Invalid URL in {url_field}.")
                else:
                    optional_urls[url_field] = None

            orcid = None
            raw_orcid = _clean_str(entry.get("orcid"))
            if raw_orcid:
                try:
                    orcid = normalize_orcid(raw_orcid)
                except DrfValidationError as exc:
                    validation_errors.append(f"Invalid orcid: {exc.detail}")

            openalex_id = None
            raw_openalex = _clean_str(entry.get("openalex_id"))
            if raw_openalex:
                try:
                    openalex_id = normalize_openalex_id(raw_openalex)
                except DrfValidationError as exc:
                    validation_errors.append(f"Invalid openalex_id: {exc.detail}")

            scholar_id = None
            raw_scholar_id = _clean_str(entry.get("scholar_id"))
            if raw_scholar_id:
                try:
                    scholar_id = normalize_scholar_id(raw_scholar_id)
                except DrfValidationError as exc:
                    validation_errors.append(f"Invalid scholar_id: {exc.detail}")

            if validation_errors:
                summary["invalid"] += 1
                summary["issues"].append(
                    {
                        "index": idx,
                        "email": email,
                        "reason": "; ".join(validation_errors),
                    }
                )
                continue

            if email in duplicate_emails:
                summary["skipped"] += 1
                summary["issues"].append(
                    {
                        "index": idx,
                        "email": email,
                        "reason": "Duplicate institutional_email within seed file; conflicting records excluded.",
                    }
                )
                continue

            try:
                existing_user = User.objects.filter(email__iexact=email).first()
                if existing_user is not None:
                    if existing_user.role != UserRole.FACULTY:
                        summary["skipped"] += 1
                        summary["issues"].append(
                            {
                                "index": idx,
                                "email": email,
                                "reason": f"Existing account has non-FACULTY role ({existing_user.role}); preserved.",
                            }
                        )
                        continue

                    existing_profile = FacultyProfile.objects.filter(user=existing_user).first()
                    if existing_profile is None:
                        summary["skipped"] += 1
                        summary["issues"].append(
                            {
                                "index": idx,
                                "email": email,
                                "reason": "Existing FACULTY user has no FacultyProfile; skipped to avoid implicit reassignment.",
                            }
                        )
                        continue

                    if existing_profile.department_id != department.id:
                        summary["skipped"] += 1
                        summary["issues"].append(
                            {
                                "index": idx,
                                "email": email,
                                "reason": (
                                    f"Department conflict: existing profile belongs to {existing_profile.department.code}, "
                                    f"seed specifies {department.code}."
                                ),
                            }
                        )
                        continue

                    # Fill only missing optional metadata safely.
                    incoming_optional = {
                        "official_profile_url": optional_urls["official_profile_url"],
                        "scholar_profile_url": optional_urls["scholar_profile_url"],
                        "scholar_id": scholar_id,
                        "orcid": orcid,
                        "openalex_id": openalex_id,
                    }
                    fields_to_fill = [
                        fname
                        for fname, fval in incoming_optional.items()
                        if fval is not None and not getattr(existing_profile, fname)
                    ]
                    if fields_to_fill:
                        if not dry_run:
                            with transaction.atomic():
                                for fname in fields_to_fill:
                                    setattr(existing_profile, fname, incoming_optional[fname])
                                existing_profile.save()
                        summary["updated_missing_metadata"] += 1
                    else:
                        summary["existing_preserved"] += 1
                    continue

                # Create new FACULTY user (department=NULL) + FacultyProfile atomically.
                if not dry_run:
                    with transaction.atomic():
                        user = User.objects.create_user(
                            email=email,
                            password=default_password,
                            role=UserRole.FACULTY,
                            department=None,
                            is_active=True,
                        )
                        FacultyProfile.objects.create(
                            user=user,
                            department=department,
                            full_name=full_name,
                            designation=designation,
                            institutional_email=email,
                            official_profile_url=optional_urls["official_profile_url"],
                            scholar_profile_url=optional_urls["scholar_profile_url"],
                            scholar_id=scholar_id,
                            orcid=orcid,
                            openalex_id=openalex_id,
                            is_active=True,
                        )
                summary["created"] += 1
            except Exception as exc:
                summary["failed"] += 1
                summary["issues"].append(
                    {
                        "index": idx,
                        "email": email,
                        "reason": str(exc),
                    }
                )

        self.stdout.write(json.dumps(summary, indent=2))
        return None
