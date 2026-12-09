"""The ``groups/`` folder of one scan: which groups are readable, and saving it.

Every reader (the GUI's :class:`~cloudet.mark.group_model.DiskGroupRepository`,
registration, markers, the CLI) decides what a group is and which files hold
it through :func:`read_group` / :func:`scan_group_files`.

Files
-----
``group_<id>.json`` is a group's commit point. Its data files carry a
generation ``s<G>`` (G >= 1, no leading zero), so a save never overwrites
a file a committed json names::

    group_001.json               the group (names the files below)
    group_001_s7.ply             points
    group_001_s7_indices.npy     indices into the source cloud
    group_001_s7_p0_indices.npy  inliers of plane 0 (cyl<k> / cir<k> alike)
    group_001_s7.json.tmp        the next json, before it is committed
    group_001_s7.deleted         the group's deletion, committed

A json written this way has ``"files": 2``: its ``ply_file``,
``indices_file`` and each entity's ``inlier_indices_file`` name the files
(missing or null: none), all of one generation and of the kind of their key.
An older json (no marker) names files without a generation; a missing key
means the fixed name (``group_001_indices.npy``, ``group_001_p0_indices.npy``)
when that file exists. Only these names belong to cloudet (``group_00.json``,
``group_001_s07.ply`` or ``group_001_s7.json`` are somebody else's files).

Reading
-------
A group is readable when its json is a JSON object naming its own id, every
plane / cylinder / circle of its ``fit`` can be read, and every file it names
is one of its own names and is whole (PLY / npy header readable, payload as
long as the header says, point counts equal to ``num_points``). Editing it in
the GUI (``editable=True``) also needs the indices file and a ``fit`` of only
``planes`` / ``cylinders`` / ``circles``. Any failure makes that one group
unreadable, with the reason; it never hides the other groups and it is never
read with parts dropped.

When ``group_<id>.json`` is missing, a ``.deleted`` means the group is gone.
Otherwise the newest ``.json.tmp`` is read as the group when it is whole,
names the generation it replaces (``"replaces"``) and that generation's
files are still there: the save stopped while renaming it over the json
(exFAT and Windows replace an existing name in two steps). A new group's tmp
(``"replaces": null``) is never read: its rename has nothing to replace and
cannot stop half way. Reading never writes, except for putting back a folder
an older cloudet left half swapped (``.groups-old``, see :func:`recover`).

Saving
------
:func:`commit_groups` writes each changed group under a new generation,
makes the new files reach the disk, renames each ``.json.tmp`` onto its json
(a deletion: the json onto a ``.deleted``), makes the folder reach the disk,
and only then removes the old files. No file is copied or linked, so a save
costs what the changed groups cost. Whatever step it stops at, each group
reads as before or as saved:

- an exception while writing removes what this save wrote: nothing changed;
- an exception once committing has begun raises :class:`PartialCommit`,
  saying which groups the disk shows committed;
- what a stopped save leaves is finished or removed by the scan's next save
  (never by a read). Unreadable groups and files that are not cloudet's are
  never touched.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.data.files import publish_generation
from cloudet.data.osfiles import list_dir
from cloudet.data.schema import circle_from_json, cylinder_from_json, migrate_group_doc, plane_from_json
from cloudet.data.formats import GROUP, load_payload
from cloudet.data.records import preserve_legacy_record, record_document

__all__ = [
    "FILES_VERSION",
    "GroupFiles",
    "GroupWriter",
    "PartialCommit",
    "commit_groups",
    "file_name",
    "parse_name",
    "read_group",
    "recover",
    "scan_group_docs",
    "scan_group_files",
    "scan_groups_folder",
    "warn_unreadable",
]

log = logging.getLogger(__name__)

FILES_VERSION = 2
STAGING = ".groups-new"  # left by an older cloudet's folder swap
RETIRED = ".groups-old"
EDITABLE_FIT_KEYS = frozenset({"planes", "cylinders", "circles"})
KINDS = (("planes", "p", "plane_index", plane_from_json),
         ("cylinders", "cyl", "cylinder_index", cylinder_from_json),
         ("circles", "cir", "circle_index", circle_from_json))

_LEGACY = re.compile(r"group_(\d{3,})(\.json|\.ply|_indices\.npy|_(p|cyl|cir)(\d+)_indices\.npy)")
_GEN = re.compile(r"group_(\d{3,})_s([1-9]\d*)(\.ply|_indices\.npy|_(p|cyl|cir)(\d+)_indices\.npy|\.json\.tmp|\.deleted)")
_ROLE = {".json": "json", ".ply": "ply", "_indices.npy": "indices", ".json.tmp": "tmp", ".deleted": "deleted"}


@dataclass(frozen=True)
class Name:
    """A file name that belongs to cloudet."""

    gid: int
    gen: int  # 0: no generation (older files, the json)
    role: str  # json / ply / indices / p / cyl / cir / tmp / deleted
    index: int | None = None  # entity index of p / cyl / cir

    @property
    def file(self) -> str:
        return file_name(self.gid, self.gen, self.role, self.index)


def parse_name(name: str) -> Name | None:
    """The cloudet file ``name`` stands for (canonical names only), else None."""
    m, gen = _GEN.fullmatch(name), None
    if m is not None:
        gid_s, gen, rest, kind, idx = m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5)
    else:
        m = _LEGACY.fullmatch(name)
        if m is None:
            return None
        gid_s, gen, rest, kind, idx = m.group(1), 0, m.group(2), m.group(3), m.group(4)
    gid = int(gid_s)
    if gid_s != f"{gid:03d}":
        return None
    if kind is not None:
        if idx != str(int(idx)):
            return None
        return Name(gid, gen, kind, int(idx))
    return Name(gid, gen, _ROLE[rest])


def _json_name(gid: int) -> str:
    return f"group_{gid:03d}.json"


def file_name(gid: int, gen: int, role: str, index: int | None = None) -> str:
    """The name of a group's file (``gen`` 0: the older fixed names)."""
    if role == "json":
        return _json_name(gid)
    stem = f"group_{gid:03d}" + (f"_s{gen}" if gen else "")
    if role in ("p", "cyl", "cir"):
        return f"{stem}_{role}{index}_indices.npy"
    return stem + {"ply": ".ply", "indices": "_indices.npy", "tmp": ".json.tmp", "deleted": ".deleted"}[role]


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupFiles:
    """One readable group: its document and the files it names."""

    gid: int
    doc: dict  # migrated; the entities' ``inlier_indices_file`` removed (disk names stay here)
    source: Path  # the json (or the .json.tmp of a stopped commit)
    gen: int  # generation of its files (0: older names)
    ply: Path | None
    indices: Path | None
    inliers: Mapping[tuple[str, int], Path] = field(default_factory=dict)  # (kind, entity index) -> file

    @property
    def names(self) -> set[str]:
        """Every file of the group, the json included."""
        out = {_json_name(self.gid)}
        out.update(p.name for p in (self.ply, self.indices) if p is not None)
        out.update(p.name for p in self.inliers.values())
        return out


def recover(d: Path) -> None:
    """Finish or undo a folder swap an older cloudet left half done in scan folder ``d``."""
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
    for kind, _tok, _key, parse in KINDS:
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


def _npy_length(path: Path) -> int:
    """Length of a 1-D integer npy (header and payload size checked)."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _fortran, dtype = np.lib.format._read_array_header(f, version)
        offset = f.tell()
    if len(shape) != 1 or dtype.kind not in "iu":
        raise ValueError(f"{path.name} holds {dtype} {shape}, not integers")
    if path.stat().st_size < offset + shape[0] * dtype.itemsize:
        raise ValueError(f"{path.name} is truncated")
    return int(shape[0])


def _named(gdir: Path, gid: int, value, role: str, index: int | None, gen: int | None) -> Path | None:
    """The file a json names for ``role``; raises unless it is the group's own name of that role."""
    if value is None:
        return None
    if not isinstance(value, str) or "/" in value or "\\" in value or value != Path(value).name:
        raise ValueError(f"names {value!r}, not a file of the group")
    n = parse_name(value)
    if n is None or n.gid != gid or n.role != role or n.index != index:
        raise ValueError(f"names {value!r}, not its own {role} file")
    if gen is not None and n.gen != gen:
        raise ValueError(f"names {value!r}, not of generation {gen}")
    path = gdir / value
    if not path.is_file():
        raise ValueError(f"{value} is missing")
    return path


def _entities(fit) -> Iterable[tuple[str, str, int, dict]]:
    """(kind, token, entity index, entry) of every entity of ``fit``."""
    if not isinstance(fit, dict):
        return
    for kind, tok, key, _parse in KINDS:
        for k, entry in enumerate(fit.get(kind) or []):
            if isinstance(entry, dict):
                yield kind, tok, int(entry.get(key, k)), entry


def read_group(gdir: Path, gid: int, source: Path | None = None, *, editable: bool = False) -> GroupFiles:
    """Group ``gid`` of folder ``gdir`` from ``source`` (default: its json); raises ValueError
    (or OSError) with the reason when it is not readable. See the module docstring."""
    try:
        return _read_group(Path(gdir), gid, source, editable)
    except (KeyError, TypeError, AttributeError, IndexError) as e:  # a document of unexpected shape
        raise ValueError(f"cannot be read ({type(e).__name__}: {e})") from e


def _read_group(gdir: Path, gid: int, source: Path | None, editable: bool) -> GroupFiles:
    source = Path(source) if source is not None else gdir / _json_name(gid)
    raw = load_payload(source, GROUP)
    if not isinstance(raw, dict):
        raise ValueError("not a JSON object")
    doc = migrate_group_doc(raw)
    try:
        if int(doc["group_id"]) != gid:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"names group {doc.get('group_id')!r}") from None
    new = doc.get("files") == FILES_VERSION
    tmp = parse_name(source.name)
    if tmp is not None and tmp.role == "tmp" and not new:
        raise ValueError("an unfinished save")
    fit = doc.get("fit")
    _check_fit(fit)
    if editable and isinstance(fit, dict) and set(fit) - EDITABLE_FIT_KEYS:
        extra = ", ".join(sorted(set(fit) - EDITABLE_FIT_KEYS))
        raise ValueError(f"fit holds {extra} (an older or foreign layout): not editable here")

    gen = 0
    if new:
        named = [doc.get("ply_file"), doc.get("indices_file")]
        named += [e.get("inlier_indices_file") for *_k, e in _entities(fit)]
        gens = {parse_name(v).gen for v in named if isinstance(v, str) and parse_name(v) is not None}
        if len(gens) > 1:
            raise ValueError("names files of different generations")
        gen = gens.pop() if gens else 0
        if tmp is not None and tmp.role == "tmp" and gens is not None and gen and tmp.gen != gen:
            raise ValueError("an unfinished save of another generation")

    def value(d: dict, key: str, role: str, index: int | None = None):
        if key in d or new:
            return d.get(key)
        name = file_name(gid, 0, role, index)  # older json: the fixed name, when that file exists
        return name if (gdir / name).is_file() else None

    ply = _named(gdir, gid, value(doc, "ply_file", "ply"), "ply", None, gen)
    indices = _named(gdir, gid, value(doc, "indices_file", "indices"), "indices", None, gen)
    n_points = doc.get("num_points")
    if indices is not None:
        n = _npy_length(indices)
        if isinstance(n_points, int) and n != n_points:
            raise ValueError(f"{indices.name} holds {n} indices, the group {n_points} points")
    elif editable:
        raise ValueError("point indices file is missing (written without points: not editable here)")
    if ply is not None:
        from cloudet.core.plyio import check_ply

        n = check_ply(ply)
        if isinstance(n_points, int) and n != n_points:
            raise ValueError(f"{ply.name} holds {n} points, the group {n_points}")

    inliers: dict[tuple[str, int], Path] = {}
    if isinstance(fit, dict):
        fit = {k: ([dict(e) if isinstance(e, dict) else e for e in v] if isinstance(v, list) else v)
               for k, v in fit.items()}
        for kind, tok, idx, entry in _entities(fit):
            path = _named(gdir, gid, value(entry, "inlier_indices_file", tok, idx), tok, idx, gen)
            entry.pop("inlier_indices_file", None)
            if path is not None:
                _npy_length(path)
                if (kind, idx) in inliers:
                    raise ValueError(f"two {kind} with index {idx}")
                inliers[(kind, idx)] = path
        doc["fit"] = fit
    return GroupFiles(gid, doc, source, gen, ply, indices, inliers)


@dataclass
class _Folder:
    """What ``groups/`` holds, by group id (one listing)."""

    gdir: Path
    names: dict[int, list[Name]] = field(default_factory=dict)

    @classmethod
    def list(cls, gdir: Path) -> _Folder:
        out = cls(gdir)
        if gdir.is_dir():
            for p in list_dir(gdir):
                n = parse_name(p.name)
                if n is not None and p.is_file():
                    out.names.setdefault(n.gid, []).append(n)
        return out

    def has(self, gid: int, role: str) -> bool:
        return any(n.role == role for n in self.names.get(gid, ()))

    def next_gen(self, gid: int) -> int:
        return max((n.gen for n in self.names.get(gid, ())), default=0) + 1

    def without_json(self, gid: int) -> tuple[str, GroupFiles | None]:
        """State of a group with no json and no .deleted: ``("pending", tmp)`` (a commit stopped
        half way: read the tmp), ``("garbage", None)`` (what writing a save left: removable) or
        ``("unknown", None)`` (keep everything; report it unreadable)."""
        names = self.names.get(gid, [])
        tmps = [n for n in names if n.role == "tmp"]
        if not tmps:
            return "garbage", None
        top = max(n.gen for n in tmps)
        try:
            g = read_group(self.gdir, gid, self.gdir / file_name(gid, top, "tmp"))
            with open(g.source, encoding="utf-8") as f:
                replaces = load_payload(Path(f.name), GROUP).get("replaces")
        except (OSError, ValueError):
            g, replaces = None, "incomplete"
        if g is not None and replaces is None:
            return "garbage", None  # a new group's tmp: its rename cannot stop half way
        older = [n for n in names if n.gen != top]
        if g is None:
            return ("unknown", None) if older else ("garbage", None)
        if isinstance(replaces, int) and any(n.gen == replaces and n.role != "tmp" for n in older):
            return "pending", g
        return "unknown", None


def scan_group_files(d: Path, *, editable: bool = False) -> tuple[list[GroupFiles], dict[int, str]]:
    """Readable groups of scan folder ``d`` (its ``groups/``, by id), and the others (id -> reason)."""
    d = Path(d)
    if editable:
        recover(d)
    groups = d / "groups"
    if not groups.is_dir() and (d / ".groups-old").is_dir():
        groups = d / ".groups-old"
    return scan_groups_folder(groups, editable=editable)


def scan_groups_folder(gdir: Path, *, editable: bool = False) -> tuple[list[GroupFiles], dict[int, str]]:
    """Readable groups of the groups folder ``gdir`` itself (any name), and the others."""
    gdir = Path(gdir)
    folder = _Folder.list(gdir)
    groups, bad = [], {}
    for gid in sorted(folder.names):
        if folder.has(gid, "json"):
            try:
                groups.append(read_group(gdir, gid, editable=editable))
            except Exception as e:  # one broken group never hides the others
                bad[gid] = f"{_json_name(gid)}: {type(e).__name__}: {e}"
        elif not folder.has(gid, "deleted"):
            state, g = folder.without_json(gid)
            if state == "pending":
                if editable:
                    try:
                        g = read_group(gdir, gid, g.source, editable=True)
                    except Exception as e:
                        bad[gid] = f"{g.source.name}: {type(e).__name__}: {e}"
                        continue
                groups.append(g)
            elif state == "unknown":
                bad[gid] = (f"group_{gid:03d}: no json, and the files left do not show a save that stopped "
                            "half way (kept as they are)")
    return groups, bad


def scan_group_docs(d: Path, *, editable: bool = False) -> tuple[list[dict], dict[int, str]]:
    """Readable group documents of scan folder ``d`` (by id), and the others (id -> reason).

    ``editable``: also require what the editor needs (see the module docstring).
    """
    groups, bad = scan_group_files(d, editable=editable)
    return [g.doc for g in groups], bad


def warn_unreadable(d: Path, bad: Mapping[int, str]) -> None:
    for gid, why in sorted(bad.items()):
        log.warning("%s: group %d is not loaded and will be kept as is (%s)", d, gid, why)


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------


class PartialCommit(Exception):
    """Committing stopped part way: the disk shows ``committed`` groups saved
    and ``deleted`` ones deleted; the others are as before."""

    def __init__(self, committed: set[int], deleted: set[int], cause: BaseException, *,
                 unknown: set[int] = frozenset()):
        self.committed, self.deleted, self.cause = set(committed), set(deleted), cause
        self.unknown = set(unknown)  # cannot be told (the disk could not be read): kept, written again next save
        done = ", ".join(f"G{g}" for g in sorted(self.committed | self.deleted)) or "none"
        extra = f"; not known: {', '.join(f'G{g}' for g in sorted(self.unknown))}" if self.unknown else ""
        super().__init__(f"groups saved: {done}{extra}; the others were not ({type(cause).__name__}: {cause})")


def _sync_fd(fd: int) -> None:
    if sys.platform == "darwin":
        import fcntl

        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)  # fsync leaves the data in the drive's cache on macOS
            return
        except OSError:
            pass
    os.fsync(fd)


def _sync_file(path) -> None:
    """Make a file's data reach the disk."""
    with open(path, "rb+") as f:
        _sync_fd(f.fileno())


def _sync_dir(path) -> bool:
    """Make a folder's renames reach the disk; False when the system cannot.
    Windows cannot open a folder (NTFS keeps metadata in order through its journal)."""
    if os.name == "nt":
        return True
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        _sync_fd(fd)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _unlink(path: Path) -> bool:
    """Remove a file; never raises (a file that cannot be removed is said and left for the next save)."""
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError as e:
        log.warning("%s could not be removed (%s); the next save removes it", path, e)
        return False


def _discard(paths: Iterable[Path]) -> None:
    """Remove files this save wrote and did not commit."""
    for p in list(paths):
        _unlink(Path(p))


def _remove_group_files(gdir: Path, names: Iterable[Name], keep: set[str] = frozenset()) -> None:
    """Remove the given cloudet files of one group except ``keep``; a tombstone only once
    every other file of the group is gone."""
    names = [n for n in names if n.file not in keep]
    ok = all([_unlink(gdir / n.file) for n in names if n.role != "deleted"])
    if ok:
        for n in names:
            if n.role == "deleted":
                _unlink(gdir / n.file)


@dataclass
class GroupWriter:
    """The new files of one group in one save (generation ``gen``, replacing generation ``replaces``)."""

    gdir: Path
    gid: int
    gen: int
    replaces: int | None  # None: a new group
    files: list[Path] = field(default_factory=list)  # every file created, the tmp json last
    tmp_json: Path | None = None

    def create(self, role: str, index: int | None = None) -> Path:
        """A new, empty file of this generation (recorded before it is written; never an existing one)."""
        path = self.gdir / file_name(self.gid, self.gen, role, index)
        if path in self.files:
            raise ValueError(f"{path.name} written twice in one save")
        self.files.append(path)
        try:
            with open(path, "xb"):
                pass
        except FileExistsError:
            self.files.remove(path)
            raise RuntimeError(f"{path.name} exists: generation {self.gen} of group {self.gid} is taken") from None
        return path

    def done(self, path: Path) -> None:
        """``path`` is written: make it reach the disk."""
        _sync_file(path)

    def write_json(self, doc: dict) -> None:
        path = self.create("tmp")
        with open(path, "w", encoding="utf-8") as f:
            payload = {**doc, "files": FILES_VERSION, "replaces": self.replaces}
            json.dump(record_document(GROUP, GROUP.legacy[1](payload)), f, indent=2)
        self.done(path)
        self.tmp_json = path

    @property
    def names(self) -> set[str]:
        """The files the committed json names, and the json."""
        return {p.name for p in self.files if p != self.tmp_json} | {_json_name(self.gid)}


class Stager:
    """Hands each group of a save its :class:`GroupWriter`."""

    def __init__(self, gdir: Path):
        self.gdir = gdir
        self.folder = _Folder.list(gdir)
        self.writers: dict[int, GroupWriter] = {}

    def group(self, gid: int) -> GroupWriter:
        gid = int(gid)
        if gid in self.writers:
            raise ValueError(f"group {gid} written twice in one save")
        self.gdir.mkdir(parents=True, exist_ok=True)
        replaces = None
        if self.folder.has(gid, "json"):
            try:
                replaces = read_group(self.gdir, gid).gen
            except Exception as e:  # unreadable groups are kept as they are
                raise ValueError(f"group {gid} on disk cannot be read and is kept as is ({e})") from e
        w = GroupWriter(self.gdir, gid, self.folder.next_gen(gid), replaces)
        self.writers[gid] = w
        return w

    def files(self) -> list[Path]:
        return [p for w in self.writers.values() for p in w.files]


def _resume(gdir: Path) -> None:
    """Step 0: finish what a stopped save committed (a .json.tmp or a .deleted without json)."""
    folder = _Folder.list(gdir)
    moved = False
    for gid, names in folder.names.items():
        if folder.has(gid, "json"):
            if folder.has(gid, "deleted"):  # the deletion was not committed
                for n in names:
                    if n.role == "deleted":
                        _unlink(gdir / n.file)
        elif folder.has(gid, "deleted"):
            _remove_group_files(gdir, names)
        else:
            state, g = folder.without_json(gid)
            if state == "pending":
                publish_generation(((g.source, gdir / _json_name(gid)),))
                moved = True
    if moved:
        _sync_dir(gdir)


def _clean(gdir: Path) -> None:
    """Step 1: remove what a stopped save left (in groups that read whole; generation files without a json)."""
    folder = _Folder.list(gdir)
    for gid, names in folder.names.items():
        if folder.has(gid, "json"):
            try:
                g = read_group(gdir, gid, editable=True)
            except Exception:  # unreadable (or not editable here): touch nothing
                continue
            _remove_group_files(gdir, names, g.names)
        elif not folder.has(gid, "deleted") and folder.without_json(gid)[0] == "garbage":
            _remove_group_files(gdir, [n for n in names if n.gen])


def _remove_old_files(gdir: Path, writers: Mapping[int, GroupWriter], deleted: set[int]) -> None:
    """Step 4: the files the committed jsons no longer name; the deleted groups' files, tombstones
    last. Never raises: what is left is removed by the next save."""
    try:
        folder = _Folder.list(gdir)
        for gid, w in writers.items():
            _remove_group_files(gdir, folder.names.get(gid, ()), w.names)
        for gid in deleted:
            _remove_group_files(gdir, folder.names.get(gid, ()))
    except Exception as e:
        log.warning("%s: old files are left for the next save (%s: %s)", gdir, type(e).__name__, e)


def _json_gen(path: Path) -> int | None:
    """The generation a json names files of (by their names only), or None when that cannot be told."""
    try:
        doc = load_payload(path, GROUP)
        names = [doc.get("ply_file"), doc.get("indices_file")]
        gens = {parse_name(v).gen for v in names if isinstance(v, str) and parse_name(v) is not None}
        return gens.pop() if len(gens) == 1 else None
    except Exception:
        return None


@dataclass
class _DiskState:
    committed: set[int] = field(default_factory=set)
    deleted: set[int] = field(default_factory=set)
    pending: set[int] = field(default_factory=set)  # committed, but the json not there yet (rename cut)
    unknown: set[int] = field(default_factory=set)  # cannot tell: nothing of the group is removed


def _on_disk(gdir: Path, writers: Mapping[int, GroupWriter], deleting: set[int]) -> _DiskState:
    """What the disk shows after an exception while committing (never raises)."""
    out = _DiskState()
    try:
        folder = _Folder.list(gdir)
    except Exception:
        out.unknown = set(writers) | set(deleting)
        return out
    for gid, w in writers.items():
        try:
            if folder.has(gid, "json"):
                gen = _json_gen(gdir / _json_name(gid))
                if gen == w.gen:
                    out.committed.add(gid)
                elif gen is None or gen != w.replaces:
                    out.unknown.add(gid)
            else:
                state = folder.without_json(gid)[0]
                if state == "pending":
                    out.committed.add(gid)  # reads as the new state; the next save finishes the rename
                    out.pending.add(gid)
                elif w.replaces is not None or state == "unknown":
                    out.unknown.add(gid)
        except Exception:
            out.unknown.add(gid)
    for gid in deleting:
        if folder.has(gid, "json"):
            continue
        if folder.has(gid, "deleted"):
            out.deleted.add(gid)
        else:
            out.unknown.add(gid)
    return out


def _group_attachments(folder: Path, group_id: int):
    group = read_group(folder, group_id)
    return [file for file in (group.ply, group.indices, *group.inliers.values()) if file is not None]


def commit_groups(d: Path, stage: Callable[[Stager], None], replaced: Iterable[int]) -> None:
    """Replace the files of groups ``replaced`` in ``d/groups``, one group at a time.

    ``stage(stager)`` writes the new files of the groups that stay, each
    through ``stager.group(gid)`` (as :func:`cloudet.data.store.stage_group`
    does). Groups in ``replaced`` that ``stage`` does not write are deleted.
    Every other file in ``groups/`` is kept. See the module docstring.
    """
    d = Path(d)
    recover(d)
    gdir = d / "groups"
    replaced = {int(i) for i in replaced}
    if gdir.is_dir():
        _resume(gdir)
        _clean(gdir)
    stager = Stager(gdir)
    try:
        stage(stager)
        unfinished = [gid for gid, w in stager.writers.items() if w.tmp_json is None]
        if unfinished:
            raise RuntimeError(f"groups {unfinished} were not written whole")
        if set(stager.writers) - replaced:
            raise ValueError(f"groups {sorted(set(stager.writers) - replaced)} written but not in replaced")
    except BaseException:
        _discard(stager.files())
        raise
    writers = stager.writers
    folder = _Folder.list(gdir)
    deleting = {gid for gid in replaced - set(writers) if folder.has(gid, "json")}
    if not writers and not deleting:
        return
    try:
        for group_id in sorted(set(writers) | deleting):
            preserve_legacy_record(gdir / _json_name(group_id), GROUP,
                                   attachments=lambda: _group_attachments(gdir, group_id))
        publish_generation((w.tmp_json, gdir / _json_name(gid)) for gid, w in writers.items())
        publish_generation((gdir / _json_name(gid), gdir / file_name(gid, folder.next_gen(gid), "deleted"))
                           for gid in sorted(deleting))
        synced = _sync_dir(gdir)
    except Exception as e:
        st = _on_disk(gdir, writers, deleting)
        # only what is known not committed is removed; what cannot be told stays
        lost = {g for g in writers if g not in st.committed and g not in st.unknown}
        _discard(p for g in lost for p in writers[g].files)
        done = {g: w for g, w in writers.items() if g in st.committed and g not in st.pending}
        if (st.committed or st.deleted) and _sync_dir(gdir):  # old files, as after a whole commit
            _remove_old_files(gdir, done, st.deleted)
        if st.committed == set(writers) and st.deleted == deleting:  # all of it reached the disk
            log.warning("%s: saved, but %s: %s", gdir, type(e).__name__, e)
            return
        if not st.committed and not st.deleted and not st.unknown:
            raise  # nothing changed
        raise PartialCommit(st.committed, st.deleted, e, unknown=st.unknown) from e
    if not synced:
        log.warning("%s: the folder could not be flushed to disk; old files are left for the next save", gdir)
        return
    _remove_old_files(gdir, writers, deleting)
