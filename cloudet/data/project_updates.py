"""Recoverable updates that replace several project records together."""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import (
    file_digest, project_writer, publish_generation, read_json, track_publications, write_atomic, write_json_atomic,
)
from cloudet.data.osfiles import is_os_junk

_UPDATE_DIR = ".cloudet-update"
_MANIFEST = "manifest.json"
_active_update = ContextVar("active_project_update", default=None)


def _record_path(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("a project update names a file outside the project")
    return target


def _copy_record(source: Path, target: Path) -> None:
    def copy(output):
        with source.open("rb") as buffer:
            shutil.copyfileobj(buffer, output)

    write_atomic(target, copy, sync=True)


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
    journal = Path(root) / _UPDATE_DIR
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


def _recover(root: Path) -> None:
    journal = root / _UPDATE_DIR
    if not journal.exists():
        return
    manifest = read_json(journal / _MANIFEST)
    if not manifest["complete"]:
        _verify_recovery(root, journal, manifest)
        for relative, backup in manifest["records"].items():
            target = _record_path(root, relative)
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                source = _record_path(journal, backup)
                _copy_record(source, target)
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
def project_update(project: str | Path, targets: tuple[Path, ...]) -> Iterator[None]:
    """Keep all named records recoverable while the caller writes the update."""
    root = Path(project).resolve()
    journal = root / _UPDATE_DIR
    preparation = root / f"{_UPDATE_DIR}.preparing"
    with project_writer(root):
        active = _active_update.get()
        if active is not None and active[0] == root:
            if not {target.resolve() for target in targets}.issubset(active[1]):
                raise ValueError("the project update does not include all records being changed")
            yield
            return
        _recover(root)
        if preparation.exists():
            shutil.rmtree(preparation)
        preparation.mkdir()
        records, versions = {}, {}
        try:
            for number, target in enumerate(targets):
                relative = target.resolve().relative_to(root).as_posix()
                name = str(number) if target.is_file() else None
                if name is not None:
                    _copy_record(target, preparation / name)
                records[relative] = name
                versions[relative] = [None if name is None else file_digest(preparation / name)]
            manifest = {"records": records, "versions": versions, "complete": False}
            write_json_atomic(preparation / _MANIFEST, manifest, sync=True)
            publish_generation(((preparation, journal),))
        except BaseException:
            _discard(preparation)
            raise
        tracked = {target.resolve(): target.resolve().relative_to(root).as_posix() for target in targets}

        def before_replace(source: Path, target: Path) -> None:
            relative = tracked.get(target.resolve())
            if relative is None:
                return
            known = versions[relative]
            if _existing_digest(target) not in known:
                raise InterruptedProjectUpdate(f"{relative} changed during the project update.")
            digest = file_digest(source)
            if digest not in known:
                known.append(digest)
                write_json_atomic(journal / _MANIFEST, manifest, sync=True)

        token = _active_update.set((root, set(tracked)))
        try:
            with track_publications(before_replace):
                yield
            write_json_atomic(journal / _MANIFEST, {**manifest, "complete": True}, sync=True)
        except BaseException:
            _recover(root)
            raise
        finally:
            _active_update.reset(token)
        _finish(journal)
