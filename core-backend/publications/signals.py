"""Django post_save signal handlers for automatic embedding synchronization.

Handlers never make HTTP calls directly; they check relevant update_fields and
schedule post-commit sync via transaction.on_commit().
"""

from __future__ import annotations

from django.db.models.signals import post_save
from django.dispatch import receiver

from faculty.models import FacultyProfile

from .embedding_sync import (
    FACULTY_EMBEDDING_FIELDS,
    PUBLICATION_EMBEDDING_FIELDS,
    schedule_faculty_embedding_sync,
    schedule_publication_embedding_sync,
)
from .embedding_text import (
    build_faculty_embedding_text,
    build_publication_embedding_text,
    compute_content_hash,
)
from .models import Publication


@receiver(post_save, sender=Publication, dispatch_uid="publications.sync_publication_embedding")
def _on_publication_saved(sender, instance: Publication, created: bool, update_fields, raw: bool, **kwargs):
    if raw:
        return
    if not created and update_fields is not None:
        if not (PUBLICATION_EMBEDDING_FIELDS & set(update_fields)):
            return
    text = build_publication_embedding_text(instance)
    if not text:
        return
    expected_hash = compute_content_hash(text)
    schedule_publication_embedding_sync(instance.pk, expected_hash=expected_hash)


@receiver(post_save, sender=FacultyProfile, dispatch_uid="publications.sync_faculty_embedding")
def _on_faculty_saved(sender, instance: FacultyProfile, created: bool, update_fields, raw: bool, **kwargs):
    if raw:
        return
    if not created and update_fields is not None:
        if not (FACULTY_EMBEDDING_FIELDS & set(update_fields)):
            return
    text = build_faculty_embedding_text(instance)
    if not text:
        return
    expected_hash = compute_content_hash(text)
    schedule_faculty_embedding_sync(instance.pk, expected_hash=expected_hash)
