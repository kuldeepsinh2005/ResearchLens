"""Safe incremental migration adding normalized_doi, normalized_title, and GOOGLE_SCHOLAR."""

from collections import defaultdict

from django.db import migrations, models
from django.db.models import Q

from publications.services import normalize_doi, normalize_title


def backfill_and_check_duplicates(apps, schema_editor):
    """Backfill normalized fields, map SCHOLAR->GOOGLE_SCHOLAR, and fail safely on duplicate DOIs."""
    Publication = apps.get_model("publications", "Publication")
    doi_groups = defaultdict(list)

    for pub in Publication.objects.all().iterator():
        norm_doi = normalize_doi(pub.doi)
        norm_title = normalize_title(pub.title)
        new_source = "GOOGLE_SCHOLAR" if pub.metadata_source == "SCHOLAR" else pub.metadata_source

        Publication.objects.filter(pk=pub.pk).update(
            normalized_doi=norm_doi,
            normalized_title=norm_title,
            metadata_source=new_source,
        )
        if norm_doi is not None:
            doi_groups[norm_doi].append(str(pub.pk))

    duplicates = {doi: ids for doi, ids in doi_groups.items() if len(ids) > 1}
    if duplicates:
        raise RuntimeError(
            "Cannot apply uq_publication_normalized_doi; duplicate normalized DOIs exist "
            f"(resolve manually without auto-merging): {duplicates}"
        )


def reverse_metadata_source(apps, schema_editor):
    Publication = apps.get_model("publications", "Publication")
    Publication.objects.filter(metadata_source="GOOGLE_SCHOLAR").update(metadata_source="SCHOLAR")


class Migration(migrations.Migration):
    dependencies = [
        ("publications", "0002_remove_publicationauthor_chk_pub_author_faculty_approval_and_more"),
    ]

    operations = [
        migrations.RemoveConstraint(
            model_name="publication",
            name="uq_publication_doi",
        ),
        migrations.RemoveConstraint(
            model_name="publication",
            name="chk_pub_metadata_source",
        ),
        migrations.AddField(
            model_name="publication",
            name="normalized_doi",
            field=models.CharField(blank=True, max_length=255, null=True),
        ),
        migrations.AddField(
            model_name="publication",
            name="normalized_title",
            field=models.CharField(default="", max_length=512),
        ),
        migrations.AlterField(
            model_name="publication",
            name="metadata_source",
            field=models.CharField(
                choices=[
                    ("GOOGLE_SCHOLAR", "Google Scholar"),
                    ("OPENALEX", "OpenAlex"),
                    ("CROSSREF", "Crossref"),
                    ("MANUAL", "Manual"),
                ],
                default="MANUAL",
                max_length=30,
            ),
        ),
        migrations.RunPython(backfill_and_check_duplicates, reverse_code=reverse_metadata_source),
        migrations.AddIndex(
            model_name="publication",
            index=models.Index(fields=["normalized_title", "publication_year"], name="pub_norm_title_year_idx"),
        ),
        migrations.AddConstraint(
            model_name="publication",
            constraint=models.UniqueConstraint(
                condition=Q(normalized_doi__isnull=False),
                fields=("normalized_doi",),
                name="uq_publication_normalized_doi",
            ),
        ),
        migrations.AddConstraint(
            model_name="publication",
            constraint=models.CheckConstraint(
                condition=Q(metadata_source__in=["GOOGLE_SCHOLAR", "OPENALEX", "CROSSREF", "MANUAL"]),
                name="chk_pub_metadata_source",
            ),
        ),
    ]
