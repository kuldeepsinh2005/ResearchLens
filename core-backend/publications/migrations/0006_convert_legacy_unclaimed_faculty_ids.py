# Generated manually for Batch 1 follow-up: convert legacy string UUIDs in unclaimed_faculty_ids.

import uuid
from django.db import migrations


def _normalize_uuid_str(value):
    if value is None:
        return None
    try:
        return str(uuid.UUID(str(value).strip()))
    except (ValueError, TypeError, AttributeError):
        return None


def forwards_convert_legacy_unclaimed(apps, schema_editor):
    PublicationAuthor = apps.get_model("publications", "PublicationAuthor")
    allowed_actions = {"REJECTED", "UNCLAIMED", "LEGACY_DISMISSED"}

    for author in PublicationAuthor.objects.all().iterator():
        raw = author.unclaimed_faculty_ids
        if not isinstance(raw, list) or not raw:
            continue

        converted = []
        seen = set()
        changed = False

        for item in raw:
            if isinstance(item, dict):
                norm_fid = _normalize_uuid_str(item.get("faculty_id"))
                raw_action = item.get("action")
                action = raw_action if raw_action in allowed_actions else "LEGACY_DISMISSED"
                if raw_action != action or item.get("faculty_id") != norm_fid:
                    changed = True
            elif isinstance(item, str):
                norm_fid = _normalize_uuid_str(item)
                action = "LEGACY_DISMISSED"
                changed = True
            else:
                changed = True
                continue

            if not norm_fid or norm_fid in seen:
                changed = True
                continue

            seen.add(norm_fid)
            converted.append({"faculty_id": norm_fid, "action": action})

        if changed:
            author.unclaimed_faculty_ids = converted
            author.save(update_fields=["unclaimed_faculty_ids"])


def backwards_revert_to_uuid_strings(apps, schema_editor):
    PublicationAuthor = apps.get_model("publications", "PublicationAuthor")

    for author in PublicationAuthor.objects.all().iterator():
        raw = author.unclaimed_faculty_ids
        if not isinstance(raw, list) or not raw:
            continue

        reverted = []
        seen = set()
        changed = False
        for item in raw:
            if isinstance(item, dict):
                norm_fid = _normalize_uuid_str(item.get("faculty_id"))
                changed = True
            elif isinstance(item, str):
                norm_fid = _normalize_uuid_str(item)
            else:
                changed = True
                continue

            if not norm_fid or norm_fid in seen:
                changed = True
                continue
            seen.add(norm_fid)
            reverted.append(norm_fid)

        if changed:
            author.unclaimed_faculty_ids = reverted
            author.save(update_fields=["unclaimed_faculty_ids"])


class Migration(migrations.Migration):

    dependencies = [
        ("publications", "0005_publicationauthor_unclaimed_and_updated_by"),
    ]

    operations = [
        migrations.RunPython(
            forwards_convert_legacy_unclaimed,
            backwards_revert_to_uuid_strings,
        ),
    ]
