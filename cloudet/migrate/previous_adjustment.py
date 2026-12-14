"""Convert a stored adjustment's records together with its hash manifest."""

from pathlib import Path

from cloudet.data.files import file_digest, read_bytes
from cloudet.data.formats import CHECK, COMPLETE, TRANSFORMS, encode_payload, validate_payload
from cloudet.data.project_updates import project_update
from cloudet.data.registration_files import (
    ADJUSTMENT_FILES, CHECK_FILENAME, COMPLETE_FILENAME, previous_dir, verify_previous_files,
)
from cloudet.migrate.record_conversion import decode_conversion_record, publish_conversion
from cloudet.migrate.observation_versions import migrate_observation_document
from cloudet.migrate.settings_records import migrate_adjustment_settings


def migrate_previous_adjustment(root: Path, *, dry_run: bool, preview=None) -> tuple[Path, ...]:
    """Plan or convert the earlier saved adjustment without replacing its covariance."""
    folder = previous_dir(root)
    transform = folder / ADJUSTMENT_FILES[0]
    manifest = folder / COMPLETE_FILENAME
    if not transform.is_file() and not manifest.is_file():
        return ()
    if not folder.resolve().is_relative_to(root):
        raise ValueError("The previous adjustment points outside the project.")

    document, version = decode_conversion_record(COMPLETE, read_bytes(manifest), manifest)
    manifest_values = validate_payload(manifest, COMPLETE, document["body"])
    verify_previous_files(folder, manifest_values["files"])
    files = dict(manifest_values["files"])
    changed = []
    for path, kind in ((transform, TRANSFORMS), (folder / CHECK_FILENAME, CHECK)):
        if not path.is_file():
            continue
        record, earlier = decode_conversion_record(kind, read_bytes(path), path)
        payload = validate_payload(path, kind, record["body"])
        upgraded = migrate_adjustment_settings(root, payload) if kind is TRANSFORMS else None
        if upgraded is not None:
            record = {**record, "body": encode_payload(kind, upgraded)}
        versions = migrate_observation_document(root, record, kind, preview=preview) if kind is TRANSFORMS else None
        if earlier is not None or upgraded is not None or versions is not None:
            if versions is not None:
                record = versions
            changed.append((path, kind, record, earlier))

    update_manifest = version is not None or any(path.name in files for path, _, _, _ in changed)
    targets = tuple(path for path, _, _, _ in changed)
    if update_manifest:
        targets += (manifest,)
    if dry_run or not targets:
        return targets

    with project_update(root, targets):
        for path, kind, record, earlier in changed:
            publish_conversion(path, kind, record, earlier)
            if path.name in files:
                files[path.name] = file_digest(path)
        if update_manifest:
            body = encode_payload(COMPLETE, {**manifest_values, "files": files})
            publish_conversion(manifest, COMPLETE, {**document, "body": body}, version)
        verify_previous_files(folder, files)
    return targets
