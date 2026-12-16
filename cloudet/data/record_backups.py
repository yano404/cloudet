"""Keep the related files needed to restore a saved record."""

from __future__ import annotations

from pathlib import Path

from cloudet.data.files import copy_atomic, file_digest, project_writer
from cloudet.data.files import read_json
from cloudet.data.project_updates import project_update, recover_project_update

_INDEX = "attachments.json"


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
