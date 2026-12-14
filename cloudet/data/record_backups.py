"""Keep the related files needed to restore a saved record."""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from cloudet.data.files import capture_reads, content_digest, copy_atomic, file_digest, project_writer, publish_generation, read_bytes
from cloudet.data.files import read_json, write_json_atomic
from cloudet.data.project_updates import project_update, recover_project_update
from cloudet.data.records import record_backup_paths, record_input, validate_record_document

_INDEX = "attachments.json"


def converted_backup_path(backup: Path) -> Path:
    """Locate the converted values corresponding to a preserved original record."""
    return backup.parent / ".converted-inputs" / backup.name


def position_backup_path(path: Path) -> Path:
    """Locate the record retained before assigning its permanent position IDs."""
    return path.with_name(path.name + ".before-positions")


def backup_input(backup: Path, originals: bytes) -> dict:
    """Identify the exact bytes used to prepare an archived calculation input."""
    return record_input("archived_input", backup.name, originals)


def backup_contents(backup: Path, kind, *, original: bytes | None = None) -> bytes:
    """Read the converted values when their source still matches the original backup."""
    original = read_bytes(backup) if original is None else original
    converted = converted_backup_path(backup)
    try:
        # The companion is derived from the already recorded original input.
        with capture_reads(isolated=True):
            contents = read_bytes(converted)
    except FileNotFoundError:
        return original
    document = validate_record_document(kind, contents, converted)
    if backup_input(backup, original) in document["inputs"]:
        return contents
    return original


def archived_input_contents(backups, kind, expected):
    """Read an archived input identified by the SHA-256 of its original bytes."""
    for path in backups:
        try:
            original = read_bytes(path)
        except FileNotFoundError:
            continue
        if content_digest(original) == expected:
            return backup_contents(path, kind, original=original)
    return None


def converted_input_pairs(path, kind):
    """Yield preserved inputs with the matching converted record bytes."""
    for backup in record_backup_paths(path):
        try:
            original = read_bytes(backup)
        except FileNotFoundError:
            continue
        converted = backup_contents(backup, kind, original=original)
        if converted != original:
            yield original, converted


def _relative(record: Path, attachment: Path) -> Path:
    return attachment.resolve().relative_to(record.parent.resolve())


def backup_attachments(record: Path, backup: Path, attachments) -> None:
    """Retain the old record's named files before the live record is replaced."""
    folder = backup.with_suffix(".files")
    if folder.exists():
        return
    files = [(path, _relative(record, path)) for path in attachments()]
    if not files:
        return
    staging = folder.with_name(f"{folder.name}.{uuid4().hex}")
    staging.mkdir()
    try:
        digests = {}
        for source, relative in files:
            dest = staging / relative
            copy_atomic(source, dest)
            digests[relative.as_posix()] = file_digest(dest)
        write_json_atomic(staging / _INDEX, digests, sync=True)
        publish_generation(((staging, folder),))
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def restore_record_backup(backup: Path, target: Path) -> None:
    """Restore a backup and its attachments without replacing existing files."""
    folder = backup.with_suffix(".files")
    attachments = read_json(folder / _INDEX) if folder.is_dir() else {}
    copies = []
    for relative, digest in attachments.items():
        source = (folder / relative).resolve()
        dest = (target.parent / relative).resolve()
        if (not source.is_relative_to(folder.resolve()) or not dest.is_relative_to(target.parent.resolve())
                or file_digest(source) != digest):
            raise ValueError(f"invalid backup attachment: {relative}")
        copies.append((source, dest))
    copies.append((backup, target))
    with project_writer(target.parent):
        recover_project_update(target.parent)
        for _, dest in copies:
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
        with project_update(target.parent, tuple(dest for _, dest in copies)):
            for source, dest in copies:
                copy_atomic(source, dest)
