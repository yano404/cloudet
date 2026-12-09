"""Recoverable updates that replace several project records together."""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

from cloudet.data.files import project_writer, publish_generation, read_json, write_atomic, write_json_atomic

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
        shutil.rmtree(record)
    except OSError as error:
        warnings.warn(f"could not remove finished project update: {error}", stacklevel=2)


def _recover(root: Path) -> None:
    journal = root / _UPDATE_DIR
    if not journal.exists():
        return
    manifest = read_json(journal / _MANIFEST)
    if not manifest["complete"]:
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
        records = {}
        try:
            for number, target in enumerate(targets):
                relative = target.resolve().relative_to(root).as_posix()
                name = str(number) if target.is_file() else None
                if name is not None:
                    _copy_record(target, preparation / name)
                records[relative] = name
            manifest = {"records": records, "complete": False}
            write_json_atomic(preparation / _MANIFEST, manifest, sync=True)
            publish_generation(((preparation, journal),))
        except BaseException:
            _discard(preparation)
            raise
        token = _active_update.set((root, {target.resolve() for target in targets}))
        try:
            yield
            write_json_atomic(journal / _MANIFEST, {**manifest, "complete": True}, sync=True)
        except BaseException:
            _recover(root)
            raise
        finally:
            _active_update.reset(token)
        _finish(journal)
