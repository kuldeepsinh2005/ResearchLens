"""Safely reset publication-related test data while preserving accounts, faculty, and departments."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from accounts.models import User
from departments.models import Department
from faculty.models import FacultyProfile
from publications.models import (
    EnrichmentRetryState,
    Publication,
    PublicationAuthor,
    PublicationDuplicateDecision,
)

CONFIRMATION_PHRASE = "DELETE PUBLICATION DATA"

# Strict dependency-safe deletion order:
# 1. PublicationDuplicateDecision (references Publication via SET_NULL)
# 2. PublicationAuthor (references Publication via PROTECT)
# 3. Publication (no remaining dependent publication rows)
# 4. EnrichmentRetryState (no FKs; clears enrichment retry budgets/cooldowns)
TARGET_MODELS = (
    PublicationDuplicateDecision,
    PublicationAuthor,
    Publication,
    EnrichmentRetryState,
)

PRESERVED_MODELS = (
    User,
    FacultyProfile,
    Department,
)

RECOMMENDED_BACKUP_CMD = (
    "docker compose exec -T db pg_dump -U rl_admin -d researchlens "
    "--format=custom --file=/tmp/researchlens_pre_reset.dump && "
    "docker compose cp db:/tmp/researchlens_pre_reset.dump ./researchlens_pre_reset.dump"
)


class Command(BaseCommand):
    help = (
        "Reset publication-related data (publications, authors, duplicate decisions, "
        "enrichment retry states) while preserving User, FacultyProfile, and Department."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--confirm",
            action="store_true",
            help=(
                "Execute deletion after interactive confirmation. "
                "Without this flag, the command performs a read-only dry-run."
            ),
        )

    def _collect_counts(self, models) -> dict:
        return {model: model.objects.count() for model in models}

    def _print_plan(self, target_counts: dict, preserved_counts: dict) -> None:
        self.stdout.write(self.style.MIGRATE_HEADING("Publication Data Reset Plan"))
        self.stdout.write("")
        self.stdout.write("Target models/tables (exact deletion order):")
        for idx, model in enumerate(TARGET_MODELS, start=1):
            self.stdout.write(
                f"  {idx}. {model.__name__} ({model._meta.db_table}): {target_counts[model]} row(s)"
            )

        self.stdout.write("")
        self.stdout.write("Explicitly preserved models/tables:")
        for model in PRESERVED_MODELS:
            self.stdout.write(
                f"  - {model.__name__} ({model._meta.db_table}): {preserved_counts[model]} row(s)"
            )

        self.stdout.write("")
        self.stdout.write("Dependencies & notes:")
        self.stdout.write(
            "  - publication_duplicate_decisions references publications (SET_NULL); deleted first."
        )
        self.stdout.write(
            "  - publication_authors references publications (PROTECT) and faculty_profiles (PROTECT); deleted before publications."
        )
        self.stdout.write(
            "  - enrichment_retry_states has no foreign keys; deleted to clear enrichment retry budgets and cooldowns."
        )
        self.stdout.write(
            "  - Django system/admin tables (including django_admin_log) are NOT modified."
        )
        self.stdout.write(
            "  - Foreign-key constraints remain enabled; no schema or migration changes are made."
        )
        self.stdout.write("")
        self.stdout.write("Recommended PostgreSQL backup command (verify backup before resetting):")
        self.stdout.write(f"  {RECOMMENDED_BACKUP_CMD}")
        self.stdout.write("")

    def _prompt_confirmation(self) -> str:
        prompt = (
            f"Type the exact confirmation phrase '{CONFIRMATION_PHRASE}' to permanently "
            "delete the records listed above: "
        )
        try:
            return input(prompt)
        except (EOFError, KeyboardInterrupt):
            return ""

    def handle(self, *args, **options):
        confirm = bool(options["confirm"])

        target_counts_before = self._collect_counts(TARGET_MODELS)
        preserved_counts_before = self._collect_counts(PRESERVED_MODELS)
        self._print_plan(target_counts_before, preserved_counts_before)

        if not confirm:
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: No database records were deleted. "
                    "Re-run with --confirm to execute after verifying your backup."
                )
            )
            return

        entered = self._prompt_confirmation()
        if entered != CONFIRMATION_PHRASE:
            self.stdout.write(
                self.style.ERROR(
                    "Aborted: Confirmation phrase did not match exactly. "
                    "No database records were deleted."
                )
            )
            return

        deleted_counts: dict = {}
        remaining_counts: dict = {}
        preserved_counts_after: dict = {}

        with transaction.atomic():
            preserved_snapshot = self._collect_counts(PRESERVED_MODELS)

            for model in TARGET_MODELS:
                _total_deleted, per_model = model.objects.all().delete()
                unexpected = {
                    label: count
                    for label, count in per_model.items()
                    if label != model._meta.label and count > 0
                }
                if unexpected:
                    raise CommandError(
                        f"Unexpected cascading deletion detected while deleting {model._meta.label}: "
                        f"{unexpected}. Transaction rolled back."
                    )
                deleted_counts[model] = per_model.get(model._meta.label, 0)

            remaining_counts = self._collect_counts(TARGET_MODELS)
            non_zero_remaining = {
                model._meta.db_table: count
                for model, count in remaining_counts.items()
                if count != 0
            }
            if non_zero_remaining:
                raise CommandError(
                    f"Target tables not empty after deletion: {non_zero_remaining}. "
                    "Transaction rolled back."
                )

            preserved_counts_after = self._collect_counts(PRESERVED_MODELS)
            changed_preserved = {
                model._meta.db_table: (preserved_snapshot[model], preserved_counts_after[model])
                for model in PRESERVED_MODELS
                if preserved_snapshot[model] != preserved_counts_after[model]
            }
            if changed_preserved:
                raise CommandError(
                    f"Preserved table counts changed unexpectedly: {changed_preserved}. "
                    "Transaction rolled back."
                )

        self.stdout.write(self.style.SUCCESS("Publication data reset completed successfully."))
        self.stdout.write("")
        self.stdout.write("Deleted record counts:")
        for model in TARGET_MODELS:
            self.stdout.write(
                f"  - {model.__name__} ({model._meta.db_table}): {deleted_counts[model]} deleted, "
                f"{remaining_counts[model]} remaining"
            )

        self.stdout.write("")
        self.stdout.write("Preserved record counts (unchanged):")
        for model in PRESERVED_MODELS:
            self.stdout.write(
                f"  - {model.__name__} ({model._meta.db_table}): "
                f"{preserved_counts_before[model]} -> {preserved_counts_after[model]}"
            )
