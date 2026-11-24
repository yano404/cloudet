"""The ``groups/`` folder of one scan: which groups are readable, and saving it.

Every reader (the GUI's :class:`~cloudet.project.model.DiskGroupRepository`,
registration, markers, the CLI) decides what a readable group is through
:func:`scan_group_docs`. A group is readable when

- ``group_<id>.json`` is a JSON object that names its own id, and
- every plane / cylinder / circle of its ``fit`` can be read (a group is never
  loaded with parts of it silently dropped).

Editing a group (the GUI, ``editable=True``) also needs everything the
editor understands and nothing it would drop: ``group_<id>_indices.npy`` must
exist with a valid integer-array header, and ``fit`` may hold only
``planes`` / ``cylinders`` / ``circles`` (an older flat ``fit`` with
``normal`` / ``d``, or unknown keys, would be lost on the next save). Such
groups are read by registration and the CLI and kept untouched, but not
editable, in the GUI.

Only canonical names belong to cloudet: ``group_<id>`` with the id written
as ``f"{id:03d}"`` (``group_00.json`` is somebody else's file).

Any failure while reading one group makes that group unreadable, with the
reason; it never hides the other groups.

Saving (:func:`commit_groups`) never edits ``groups/`` in place. It builds a
complete new folder next to it (new files for the written groups, hard links
or copies of everything else, including files cloudet does not own and
unreadable groups) and swaps the two folders with two renames. A failure
before the swap leaves ``groups/`` as it was. A crash between the two renames
leaves the old folder as ``.groups-old``; the next read puts it back
(:func:`recover`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np

from cloudet.project.schema import circle_from_json, cylinder_from_json, migrate_group_doc, plane_from_json
from cloudet.project.osfiles import copy_tree, glob_files, list_dir

__all__ = [
    "GROUP_FILE",
    "owned_id",
    "commit_groups",
    "recover",
    "scan_group_docs",
    "warn_unreadable",
]

log = logging.getLogger(__name__)

STAGING = ".groups-new"
RETIRED = ".groups-old"
# Files cloudet writes for a group; anything else in groups/ is left alone.
GROUP_FILE = re.compile(r"group_(\d{3,})(?:\.json|\.ply|_indices\.npy|_(?:p|cyl|cir)\d+_indices\.npy)")
_GROUP_JSON = re.compile(r"group_(\d{3,})\.json")
EDITABLE_FIT_KEYS = frozenset({"planes", "cylinders", "circles"})


def owned_id(name: str, pattern: re.Pattern = GROUP_FILE) -> int | None:
    """The group id of a file cloudet writes (canonical name only), else None."""
    m = pattern.fullmatch(name)
    if m is None:
        return None
    gid = int(m.group(1))
    return gid if m.group(1) == f"{gid:03d}" else None
_ENTITY_PARSERS = (("planes", plane_from_json), ("cylinders", cylinder_from_json), ("circles", circle_from_json))


def recover(d: Path) -> None:
    """Finish or undo an interrupted :func:`commit_groups` in scan folder ``d``."""
    d = Path(d)
    gdir, old, new = d / "groups", d / RETIRED, d / STAGING
    if old.is_dir():
        if gdir.exists():
            shutil.rmtree(old, ignore_errors=True)  # the swap completed
        else:
            os.rename(old, gdir)  # stopped between the renames: keep the old folder
    if new.exists():
        shutil.rmtree(new, ignore_errors=True)


def _check_fit(fit) -> None:
    if fit is None:
        return
    if not isinstance(fit, dict):
        raise ValueError("fit is not a JSON object")
    for kind, parse in _ENTITY_PARSERS:
        entries = fit.get(kind)
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"fit.{kind} is not a list")
        for k, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"fit.{kind}[{k}] is not a JSON object")
            try:
                parse(entry)
            except Exception as e:
                raise ValueError(f"fit.{kind}[{k}] cannot be read ({type(e).__name__}: {e})") from e


def _check_indices(path: Path) -> None:
    if not path.is_file():
        raise ValueError("point indices file is missing (written without points: not editable here)")
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _fortran, dtype = np.lib.format._read_array_header(f, version)
    if len(shape) != 1 or dtype.kind not in "iu":
        raise ValueError(f"point indices file holds {dtype} {shape}, not integers")


def _read_group_doc(gdir: Path, gid: int, path: Path, editable: bool) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("not a JSON object")
    doc = migrate_group_doc(raw)
    if int(doc["group_id"]) != gid:
        raise ValueError(f"names group {doc['group_id']!r}")
    fit = doc.get("fit")
    _check_fit(fit)
    if editable and isinstance(fit, dict) and set(fit) - EDITABLE_FIT_KEYS:
        extra = ", ".join(sorted(set(fit) - EDITABLE_FIT_KEYS))
        raise ValueError(f"fit holds {extra} (an older or foreign layout): not editable here")
    indices = gdir / f"group_{gid:03d}_indices.npy"
    if editable or indices.exists():
        _check_indices(indices)
    return doc


def scan_group_docs(d: Path, *, editable: bool = False) -> tuple[list[dict], dict[int, str]]:
    """Readable group documents of scan folder ``d`` (by id), and the others (id -> reason).

    ``editable``: also require what the editor needs (see the module docstring).
    """
    d = Path(d)
    recover(d)
    gdir = d / "groups"
    if not gdir.is_dir():
        return [], {}
    docs, bad = [], {}
    for path in sorted(glob_files(gdir, "group_*.json")):
        gid = owned_id(path.name, _GROUP_JSON)
        if gid is None:
            continue
        try:
            docs.append(_read_group_doc(gdir, gid, path, editable))
        except Exception as e:  # one broken group never hides the others
            bad[gid] = f"{path.name}: {type(e).__name__}: {e}"
    docs.sort(key=lambda doc: int(doc["group_id"]))
    return docs, bad


def warn_unreadable(d: Path, bad: Mapping[int, str]) -> None:
    for gid, why in sorted(bad.items()):
        log.warning("%s: group %d is not loaded and will be kept as is (%s)", d, gid, why)


def _link_or_copy(src, dst) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def commit_groups(d: Path, write: Callable[[Path], None], replaced: Iterable[int]) -> None:
    """Replace the files of groups ``replaced`` in ``d/groups`` all at once.

    ``write(root)`` writes the new files of the groups that stay (into
    ``root/groups``, as :func:`cloudet.project.store.save_group` does).
    Groups in ``replaced`` that ``write`` does not write are deleted. Every
    other file in ``groups/`` is kept.
    """
    d = Path(d)
    recover(d)
    replaced = {int(i) for i in replaced}
    gdir, root, old = d / "groups", d / STAGING, d / RETIRED
    staged = root / "groups"
    try:
        staged.mkdir(parents=True)
        if gdir.is_dir():
            for p in list_dir(gdir):
                gid = owned_id(p.name)
                if gid is not None and gid in replaced:
                    continue
                if p.is_dir():
                    copy_tree(p, staged / p.name, copy_function=_link_or_copy)
                else:
                    _link_or_copy(p, staged / p.name)
        write(root)
        had_groups = gdir.is_dir()
        if had_groups:
            os.rename(gdir, old)
        try:
            os.rename(staged, gdir)
        except BaseException:
            if had_groups:
                os.rename(old, gdir)
            raise
    finally:
        shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)
