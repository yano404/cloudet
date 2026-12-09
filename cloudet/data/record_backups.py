"""Keep the related files needed to restore a saved record."""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

from cloudet.data.files import file_digest, project_writer, publish_generation, read_json, write_atomic, write_json_atomic
from cloudet.data.project_updates import project_update, recover_project_update

_INDEX = "attachments.json"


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
            with source.open("rb") as stored:
                write_atomic(dest, lambda output: shutil.copyfileobj(stored, output), sync=True)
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
                with source.open("rb") as stored:
                    write_atomic(dest, lambda output: shutil.copyfileobj(stored, output), sync=True)
