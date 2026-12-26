"""Idempotent management command to backfill publication and faculty embeddings."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from faculty.models import FacultyProfile
from publications.embedding_client import (
    EXPECTED_EMBEDDING_DIMENSIONS,
    MAX_EMBEDDING_BATCH_SIZE,
    EmbeddingClientError,
    generate_embeddings,
)
from publications.embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from publications.models import (
    EMBEDDING_DIMENSIONS,
    FacultyEmbedding,
    Publication,
    PublicationEmbedding,
)

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 32
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MAX_RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (0.5, 1.0)
TRANSIENT_ERROR_CODES = frozenset({"connection_error", "timeout"})


@dataclass
class _PendingItem:
    record_id: Any
    text: str
    content_hash: str
    is_update: bool


@dataclass
class SectionStats:
    label: str
    examined: int = 0
    generated: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    changed_during_processing: int = 0
    retry_attempts: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)
    changed_ids: list[str] = field(default_factory=list)

    @property
    def successful(self) -> int:
        return self.generated + self.updated + self.skipped


def _get_configured_model() -> str:
    value = getattr(settings, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    if not isinstance(value, str) or not value.strip():
        return DEFAULT_EMBEDDING_MODEL
    return value.strip()


def _get_configured_dimensions() -> int:
    value = getattr(settings, "EMBEDDING_DIMENSIONS", EXPECTED_EMBEDDING_DIMENSIONS)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CommandError(
            f"EMBEDDING_DIMENSIONS must be a positive integer, got {value!r}."
        )
    if value != EMBEDDING_DIMENSIONS:
        raise CommandError(
            f"Configured EMBEDDING_DIMENSIONS ({value}) does not match "
            f"database VectorField dimensions ({EMBEDDING_DIMENSIONS})."
        )
    return value


def _is_transient_error(exc: EmbeddingClientError) -> bool:
    if exc.code in TRANSIENT_ERROR_CODES:
        return True
    if exc.code == "http_error" and exc.status_code is not None:
        return exc.status_code >= 500 or exc.status_code == 429
    return False


def _call_with_retries(
    texts: list[str],
    *,
    model_name: str,
    dimensions: int,
    stats: SectionStats,
) -> dict[str, Any]:
    """Call the embedding client with bounded retries for transient errors only."""
    last_exc: EmbeddingClientError | None = None
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        try:
            return generate_embeddings(
                texts,
                expected_dimensions=dimensions,
                expected_model=model_name,
            )
        except EmbeddingClientError as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt >= MAX_RETRY_ATTEMPTS:
                raise
            delay = RETRY_BACKOFF_SECONDS[
                min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)
            ]
            stats.retry_attempts += 1
            logger.warning(
                "Transient embedding error (%s, attempt %d/%d); retrying in %.1fs.",
                exc.code,
                attempt,
                MAX_RETRY_ATTEMPTS,
                delay,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class Command(BaseCommand):
    help = (
        "Idempotently generate and backfill vector embeddings for existing "
        "Publication and FacultyProfile records."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--batch-size",
            type=int,
            default=DEFAULT_BATCH_SIZE,
            help=(
                f"Number of records to process per batch "
                f"(default: {DEFAULT_BATCH_SIZE}, max: {MAX_EMBEDDING_BATCH_SIZE})."
            ),
        )
        scope_group = parser.add_mutually_exclusive_group()
        scope_group.add_argument(
            "--publications-only",
            action="store_true",
            help="Process only Publication embeddings.",
        )
        scope_group.add_argument(
            "--faculty-only",
            action="store_true",
            help="Process only FacultyProfile embeddings.",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Regenerate embeddings even when content hash and model name match.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help=(
                "Preview records that would be generated, updated, or skipped "
                "without calling the NLP service or modifying the database."
            ),
        )

    def _iter_batches(self, model_cls, batch_size: int):
        """Yield bounded batches ordered by primary key without loading the whole table."""
        last_id = None
        while True:
            qs = model_cls.objects.all().order_by("id")
            if last_id is not None:
                qs = qs.filter(id__gt=last_id)
            batch = list(qs[:batch_size])
            if not batch:
                break
            yield batch
            last_id = batch[-1].id

    def _persist_embedding(
        self,
        *,
        source_model,
        embedding_model,
        fk_field: str,
        text_builder: Callable[[Any], str],
        item: _PendingItem,
        vector: list[float],
        actual_model: str,
        configured_model: str,
        dimensions: int,
        stats: SectionStats,
    ) -> None:
        """Re-read source record inside an atomic block and persist only if still fresh."""
        if actual_model != configured_model:
            stats.failed += 1
            stats.failures.append(
                (str(item.record_id), f"Model mismatch: expected {configured_model}, got {actual_model}")
            )
            return
        if len(vector) != dimensions:
            stats.failed += 1
            stats.failures.append(
                (str(item.record_id), f"Dimension mismatch: expected {dimensions}, got {len(vector)}")
            )
            return

        with transaction.atomic():
            fresh_record = (
                source_model.objects.select_for_update()
                .filter(pk=item.record_id)
                .first()
            )
            if fresh_record is None:
                stats.changed_during_processing += 1
                stats.changed_ids.append(str(item.record_id))
                return

            fresh_text = text_builder(fresh_record)
            fresh_hash = compute_content_hash(fresh_text)
            if not fresh_text or fresh_hash != item.content_hash:
                stats.changed_during_processing += 1
                stats.changed_ids.append(str(item.record_id))
                return

            existing = (
                embedding_model.objects.select_for_update()
                .filter(**{f"{fk_field}_id": item.record_id})
                .first()
            )
            if existing is None:
                embedding_model.objects.create(
                    **{
                        f"{fk_field}_id": item.record_id,
                        "embedding": vector,
                        "model_name": actual_model,
                        "content_hash": item.content_hash,
                    }
                )
                stats.generated += 1
            else:
                existing.embedding = vector
                existing.model_name = actual_model
                existing.content_hash = item.content_hash
                existing.save(
                    update_fields=["embedding", "model_name", "content_hash", "updated_at"]
                )
                stats.updated += 1

    def _process_pending_items(
        self,
        *,
        pending: list[_PendingItem],
        source_model,
        embedding_model,
        fk_field: str,
        text_builder: Callable[[Any], str],
        model_name: str,
        dimensions: int,
        stats: SectionStats,
    ) -> None:
        if not pending:
            return

        texts = [item.text for item in pending]
        try:
            response = _call_with_retries(
                texts,
                model_name=model_name,
                dimensions=dimensions,
                stats=stats,
            )
        except EmbeddingClientError as exc:
            if len(pending) == 1:
                stats.failed += 1
                stats.failures.append((str(pending[0].record_id), str(exc)))
                return

            # Fall back to single-record isolation so one failing item does not block the batch.
            logger.warning(
                "Batch of %d %s record(s) failed (%s); falling back to individual requests.",
                len(pending),
                stats.label.lower(),
                exc.code,
            )
            for single in pending:
                self._process_pending_items(
                    pending=[single],
                    source_model=source_model,
                    embedding_model=embedding_model,
                    fk_field=fk_field,
                    text_builder=text_builder,
                    model_name=model_name,
                    dimensions=dimensions,
                    stats=stats,
                )
            return

        actual_model = response["model"]
        vectors = response["embeddings"]
        for item, vector in zip(pending, vectors):
            try:
                self._persist_embedding(
                    source_model=source_model,
                    embedding_model=embedding_model,
                    fk_field=fk_field,
                    text_builder=text_builder,
                    item=item,
                    vector=vector,
                    actual_model=actual_model,
                    configured_model=model_name,
                    dimensions=dimensions,
                    stats=stats,
                )
            except Exception as exc:
                logger.exception(
                    "Failed to persist embedding for %s %s.",
                    stats.label.lower(),
                    item.record_id,
                )
                stats.failed += 1
                stats.failures.append((str(item.record_id), f"{type(exc).__name__}: {exc}"))

    def _process_model(
        self,
        *,
        label: str,
        source_model,
        embedding_model,
        fk_field: str,
        text_builder: Callable[[Any], str],
        batch_size: int,
        force: bool,
        dry_run: bool,
        model_name: str,
        dimensions: int,
    ) -> SectionStats:
        stats = SectionStats(label=label)
        fk_id_field = f"{fk_field}_id"

        for batch in self._iter_batches(source_model, batch_size):
            batch_ids = [record.id for record in batch]
            existing_map = {
                row[fk_id_field]: (row["content_hash"], row["model_name"])
                for row in embedding_model.objects.filter(
                    **{f"{fk_id_field}__in": batch_ids}
                ).values(fk_id_field, "content_hash", "model_name")
            }

            pending: list[_PendingItem] = []
            for record in batch:
                stats.examined += 1
                text = text_builder(record)
                if not text:
                    stats.failed += 1
                    stats.failures.append(
                        (str(record.id), "Record produced empty embedding text.")
                    )
                    continue

                content_hash = compute_content_hash(text)
                existing = existing_map.get(record.id)
                if existing is None:
                    is_update = False
                else:
                    stored_hash, stored_model = existing
                    if not force and stored_hash == content_hash and stored_model == model_name:
                        stats.skipped += 1
                        continue
                    is_update = True

                if dry_run:
                    if is_update:
                        stats.updated += 1
                    else:
                        stats.generated += 1
                else:
                    pending.append(
                        _PendingItem(
                            record_id=record.id,
                            text=text,
                            content_hash=content_hash,
                            is_update=is_update,
                        )
                    )

            if not dry_run and pending:
                self._process_pending_items(
                    pending=pending,
                    source_model=source_model,
                    embedding_model=embedding_model,
                    fk_field=fk_field,
                    text_builder=text_builder,
                    model_name=model_name,
                    dimensions=dimensions,
                    stats=stats,
                )

        return stats

    def _print_section(self, stats: SectionStats, *, dry_run: bool) -> None:
        gen_label = "Would generate:" if dry_run else "Generated:"
        upd_label = "Would update:" if dry_run else "Updated:"
        self.stdout.write(f"{stats.label}:")
        self.stdout.write(f"  Total examined:       {stats.examined}")
        self.stdout.write(f"  {gen_label:<22}{stats.generated}")
        self.stdout.write(f"  {upd_label:<22}{stats.updated}")
        self.stdout.write(f"  Skipped:              {stats.skipped}")
        self.stdout.write(f"  Changed in flight:    {stats.changed_during_processing}")
        self.stdout.write(f"  Failed:               {stats.failed}")
        if stats.retry_attempts:
            self.stdout.write(f"  Retry attempts:       {stats.retry_attempts}")
        for record_id, reason in stats.failures:
            self.stdout.write(self.style.ERROR(f"    - FAILED {record_id}: {reason}"))
        for record_id in stats.changed_ids:
            self.stdout.write(
                self.style.WARNING(
                    f"    - CHANGED {record_id}: source record changed during generation; re-run to refresh."
                )
            )
        self.stdout.write("")

    def handle(self, *args, **options):
        batch_size = options["batch_size"]
        if batch_size < 1 or batch_size > MAX_EMBEDDING_BATCH_SIZE:
            raise CommandError(
                f"--batch-size must be between 1 and {MAX_EMBEDDING_BATCH_SIZE}, got {batch_size}."
            )

        model_name = _get_configured_model()
        dimensions = _get_configured_dimensions()

        publications_only = bool(options["publications_only"])
        faculty_only = bool(options["faculty_only"])
        if publications_only and faculty_only:
            raise CommandError(
                "--publications-only and --faculty-only are mutually exclusive."
            )
        force = bool(options["force"])
        dry_run = bool(options["dry_run"])

        include_publications = not faculty_only
        include_faculty = not publications_only

        self.stdout.write(self.style.MIGRATE_HEADING("ResearchLens Embedding Backfill"))
        self.stdout.write("================================")
        self.stdout.write(f"Model: {model_name} (dimensions={dimensions})")
        self.stdout.write(f"Batch size: {batch_size} | Force: {force} | Dry run: {dry_run}")
        self.stdout.write("")

        sections: list[SectionStats] = []
        if include_publications:
            sections.append(
                self._process_model(
                    label="Publications",
                    source_model=Publication,
                    embedding_model=PublicationEmbedding,
                    fk_field="publication",
                    text_builder=build_publication_embedding_text,
                    batch_size=batch_size,
                    force=force,
                    dry_run=dry_run,
                    model_name=model_name,
                    dimensions=dimensions,
                )
            )
        if include_faculty:
            sections.append(
                self._process_model(
                    label="Faculty",
                    source_model=FacultyProfile,
                    embedding_model=FacultyEmbedding,
                    fk_field="faculty",
                    text_builder=build_faculty_embedding_text,
                    batch_size=batch_size,
                    force=force,
                    dry_run=dry_run,
                    model_name=model_name,
                    dimensions=dimensions,
                )
            )

        for stats in sections:
            self._print_section(stats, dry_run=dry_run)

        total_successful = sum(s.successful for s in sections)
        total_failed = sum(s.failed for s in sections)
        total_changed = sum(s.changed_during_processing for s in sections)

        self.stdout.write("Overall:")
        self.stdout.write(f"  Successful:           {total_successful}")
        self.stdout.write(f"  Changed in flight:    {total_changed}")
        self.stdout.write(f"  Failed:               {total_failed}")
        self.stdout.write("")

        if dry_run:
            self.stdout.write(
                self.style.WARNING(
                    "DRY RUN ONLY: No NLP requests were made and no database records were modified."
                )
            )
            if total_failed > 0:
                raise CommandError(
                    f"Dry run found {total_failed} record(s) with invalid/empty embedding text."
                )
            return

        if total_failed > 0:
            self.stdout.write(
                self.style.ERROR(
                    "Backfill completed with errors. Run the command again to retry failed records."
                )
            )
            raise CommandError(f"Backfill completed with {total_failed} failed record(s).")

        if total_changed > 0:
            self.stdout.write(
                self.style.WARNING(
                    "Backfill completed, but some source records changed during generation. "
                    "Run the command again to refresh them."
                )
            )
            return

        self.stdout.write(self.style.SUCCESS("Backfill completed successfully."))
