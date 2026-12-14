"""Convert a stored adjustment's records together with its hash manifest."""

from pathlib import Path

from cloudet.data.files import file_digest, read_bytes
from cloudet.data.formats import CHECK, COMPLETE, TRANSFORMS, encode_payload, validate_payload
from cloudet.data.project_updates import project_update
from cloudet.data.records import decode_record, write_record
from cloudet.data.registration_files import (
    ADJUSTMENT_FILES, CHECK_FILENAME, COMPLETE_FILENAME, previous_dir, verify_previous_files,
)


def migrate_previous_adjustment(root: Path, *, dry_run: bool) -> tuple[Path, ...]:
    """Plan or convert the earlier saved adjustment without replacing its covariance."""
    folder = previous_dir(root)
    transform = folder / ADJUSTMENT_FILES[0]
    manifest = folder / COMPLETE_FILENAME
    if not transform.is_file() and not manifest.is_file():
        return ()
    if not folder.resolve().is_relative_to(root):
        raise ValueError("The previous adjustment points outside the project.")

    document, version = decode_record(COMPLETE, read_bytes(manifest), manifest)
    payload = validate_payload(manifest, COMPLETE, document["body"])
    verify_previous_files(folder, payload["files"])
    files = dict(payload["files"])
    changed = []
    for path, kind in ((transform, TRANSFORMS), (folder / CHECK_FILENAME, CHECK)):
        if not path.is_file():
            continue
        record, earlier = decode_record(kind, read_bytes(path), path)
        if earlier is not None:
            validate_payload(path, kind, record["body"])
            changed.append((path, kind, record))

    update_manifest = version is not None or any(path.name in files for path, _, _ in changed)
    targets = tuple(path for path, _, _ in changed)
    if update_manifest:
        targets += (manifest,)
    if dry_run or not targets:
        return targets

    with project_update(root, targets):
        for path, kind, record in changed:
            write_record(path, kind, record["body"], root=root, created=record["created"], inputs=record["inputs"])
            if path.name in files:
                files[path.name] = file_digest(path)
        if update_manifest:
            body = encode_payload(COMPLETE, {**payload, "files": files})
            write_record(manifest, COMPLETE, body, root=root, created=document["created"], inputs=document["inputs"],
                         backup_previous=version is None)
        verify_previous_files(folder, files)
    return targets
