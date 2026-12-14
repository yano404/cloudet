"""Recoverable updates that replace several project records together."""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from stat import S_IFMT
from uuid import uuid4

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import (
    copy_atomic, file_digest, json_digest, project_writer, publish_generation, read_json, track_publications,
    write_json_atomic,
)
from cloudet.data.osfiles import glob_files, is_os_junk

_UPDATE_DIR = ".cloudet-update"
_MANIFEST = "manifest.json"
_active_update = ContextVar("active_project_update", default=None)


def _record_path(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("a project update names a file outside the project")
    return target


def _discard(record: Path) -> None:
    try:
        shutil.rmtree(record, onerror=_discard_error)
    except OSError as error:
        warnings.warn(f"could not remove finished project update: {error}", stacklevel=2)


def _discard_error(_operation, path, details):
    error = details[1]
    # exFAT removes an AppleDouble sidecar when its primary file is removed.
    if not isinstance(error, FileNotFoundError) or not is_os_junk(path):
        raise error


class InterruptedProjectUpdate(CalculationRefused):
    """The project has a partial update that must be recovered before use."""


def require_committed_update(root: str | Path) -> None:
    """Refuse to read a project with an unfinished publication."""
    root = Path(root).resolve()
    active = _active_update.get()
    if active is not None and active[0] == root:
        return
    journal = root / _UPDATE_DIR
    if not journal.exists():
        return
    try:
        complete = read_json(journal / _MANIFEST)["complete"] is True
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise InterruptedProjectUpdate("The pending project update cannot be read.") from error
    if not complete:
        raise InterruptedProjectUpdate("A project update was interrupted. Open the project for editing to recover it.")


def _existing_digest(path: Path) -> str | None:
    try:
        return file_digest(path)
    except FileNotFoundError:
        return None


def _verify_recovery(root: Path, journal: Path, manifest: dict) -> None:
    """Check all recorded versions before restoring any of the prior files."""
    staged = manifest.get("versions", {})
    for relative, backup in manifest["records"].items():
        original = None if backup is None else file_digest(_record_path(journal, backup))
        versions = staged.get(relative, [original])
        if versions[0] != original:
            raise InterruptedProjectUpdate(f"The backup for {relative} changed. The project update cannot be recovered.")
        current = _existing_digest(_record_path(root, relative))
        if current not in versions:
            raise InterruptedProjectUpdate(f"{relative} changed after the update stopped. Nothing was restored.")


def _folder_version(folder: Path) -> str:
    """Identify a folder's contents without duplicating large attachments."""
    entries = []
    for path in sorted(glob_files(folder, "**/*")):
        info = path.lstat()
        entry = path.relative_to(folder).as_posix(), S_IFMT(info.st_mode)
        entries.append(entry if path.is_dir() and not path.is_symlink() else (*entry, info.st_size, info.st_mtime_ns))
    return json_digest(entries)


def _directory_moves(root, folders):
    """Plan distinct renames within the project, all to unused locations."""
    relatives, moves = set(), []
    for source, destination in folders:
        before = source.relative_to(root).as_posix()
        after = destination.relative_to(root).as_posix()
        if (source.is_symlink() or destination.is_symlink() or _record_path(root, before) != source
                or _record_path(root, after) != destination or not source.is_dir() or destination.exists()):
            raise ValueError(f"Cannot move {before} to {after}: the source or destination is unavailable.")
        if any(path == known or path.is_relative_to(known) or known.is_relative_to(path)
               for path in (source, destination) for known in relatives):
            raise ValueError("Project folder moves must name separate locations.")
        if source.is_relative_to(destination) or destination.is_relative_to(source):
            raise ValueError("A project update cannot move a folder into itself.")
        relatives.update((source, destination))
        moves.append((before, after, _folder_version(source)))
    return moves


def _folder_renames(root, moves, *, restore=False):
    """Verify every folder before starting or reversing the renames."""
    renames = []
    for before, after, version in moves:
        source, destination = _record_path(root, before), _record_path(root, after)
        if source != root / before or destination != root / after:
            raise InterruptedProjectUpdate(f"{before} or {after} points elsewhere.")
        if restore and not source.exists():
            source, destination = destination, source
        elif restore and not destination.exists() and source.is_dir() and _folder_version(source) == version:
            continue
        if not source.is_dir() or destination.exists() or _folder_version(source) != version:
            raise InterruptedProjectUpdate(f"{before} or {after} changed during the project update.")
        renames.append((source, destination))
    return renames


def _recover(root: Path) -> None:
    journal = root / _UPDATE_DIR
    if not journal.exists():
        return
    manifest = read_json(journal / _MANIFEST)
    if not manifest["complete"]:
        _verify_recovery(root, journal, manifest)
        undo_moves = _folder_renames(root, manifest.get("moves", ()), restore=True)
        if undo_moves:
            publish_generation(undo_moves)
        for relative, backup in manifest["records"].items():
            target = _record_path(root, relative)
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                source = _record_path(journal, backup)
                copy_atomic(source, target)
        write_json_atomic(journal / _MANIFEST, {**manifest, "complete": True}, sync=True)
    _finish(journal)


def _finish(journal: Path) -> None:
    finished = journal.with_name(f"{journal.name}.finished-{uuid4().hex}")
    try:
        journal.replace(finished)
    except OSError as error:
        warnings.warn(f"could not set aside finished project update: {error}", stacklevel=2)
    else:
        _discard(finished)


def recover_project_update(project: str | Path) -> None:
    """Restore the records of an interrupted update on an editable open."""
    root = Path(project).resolve()
    current = _active_update.get()
    if current is not None and current[0] == root:
        return
    if (root / _UPDATE_DIR).exists():
        with project_writer(root):
            _recover(root)


@contextmanager
def project_update(project: str | Path, targets: tuple[Path, ...], *, move_folders=()) -> Iterator[None]:
    """Keep file replacements and final folder moves recoverable as one update."""
    root = Path(project).resolve()
    journal = root / _UPDATE_DIR
    preparation = root / f"{_UPDATE_DIR}.preparing"
    with project_writer(root):
        active = _active_update.get()
        if active is not None and active[0] == root:
            if move_folders or not {target.resolve() for target in targets}.issubset(active[1]):
                raise ValueError("the project update does not include all records being changed")
            yield
            return
        _recover(root)
        moves = _directory_moves(root, move_folders)
        if preparation.exists():
            shutil.rmtree(preparation)
        preparation.mkdir()
        records, versions = {}, {}
        try:
            for number, target in enumerate(targets):
                relative = target.resolve().relative_to(root).as_posix()
                name = str(number) if target.is_file() else None
                if name is not None:
                    copy_atomic(target, preparation / name)
                records[relative] = name
                versions[relative] = [None if name is None else file_digest(preparation / name)]
            manifest = {"records": records, "versions": versions, "complete": False}
            if moves:
                manifest["moves"] = moves
            write_json_atomic(preparation / _MANIFEST, manifest, sync=True)
            publish_generation(((preparation, journal),))
        except BaseException:
            _discard(preparation)
            raise
        tracked = {target.resolve(): target.resolve().relative_to(root).as_posix() for target in targets}

        def before_replace(source: Path | None, target: Path) -> None:
            relative = tracked.get(target.resolve())
            if relative is None:
                return
            known = versions[relative]
            if _existing_digest(target) not in known:
                raise InterruptedProjectUpdate(f"{relative} changed during the project update.")
            digest = None if source is None else file_digest(source)
            if digest not in known:
                known.append(digest)
                write_json_atomic(journal / _MANIFEST, manifest, sync=True)

        token = _active_update.set((root, set(tracked)))
        try:
            with track_publications(before_replace):
                yield
            renames = _folder_renames(root, moves)
            for _, target in renames:
                target.parent.mkdir(parents=True, exist_ok=True)
            if renames:
                publish_generation(renames)
            write_json_atomic(journal / _MANIFEST, {**manifest, "complete": True}, sync=True)
        except BaseException:
            _recover(root)
            raise
        finally:
            _active_update.reset(token)
        _finish(journal)
