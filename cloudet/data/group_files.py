"""Commit and recover the files of groups saved in a scan."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path


from cloudet.data.files import publish_generation
from cloudet.data.osfiles import list_dir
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


from cloudet.data.group_file_names import Name, group_json_name, file_name, parse_name
from cloudet.data.group_record_reader import FILES_VERSION, GroupFiles, read_group

log = logging.getLogger(__name__)

STAGING = ".groups-new"  # left by an older cloudet's folder swap
RETIRED = ".groups-old"


# reading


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


@dataclass
class _Folder:
    """What ``groups/`` holds, by group id (one listing)."""

    gdir: Path
    names: dict[int, list[Name]] = field(default_factory=dict)

    @classmethod
    def list(cls, gdir: Path, group_ids: set[int] | None = None) -> _Folder:
        out = cls(gdir)
        if group_ids is not None:
            for gid in group_ids:
                if (gdir / group_json_name(gid)).is_file():
                    out.names[gid] = [Name(gid, 0, "json")]
            group_ids = group_ids - out.names.keys()
        if (group_ids is None or group_ids) and gdir.is_dir():
            for p in list_dir(gdir):
                n = parse_name(p.name)
                if n is not None and (group_ids is None or n.gid in group_ids) and p.is_file():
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


def scan_groups_folder(gdir: Path, *, editable: bool = False, group_ids: set[int] | None = None) -> tuple[list[GroupFiles], dict[int, str]]:
    """Readable groups of the groups folder ``gdir`` itself (any name), and the others."""
    gdir = Path(gdir)
    folder = _Folder.list(gdir, group_ids)
    groups, bad = [], {}
    for gid in sorted(folder.names):
        if folder.has(gid, "json"):
            try:
                groups.append(read_group(gdir, gid, editable=editable))
            except Exception as e:  # one broken group never hides the others
                bad[gid] = f"{group_json_name(gid)}: {type(e).__name__}: {e}"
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


# saving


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
        return {p.name for p in self.files if p != self.tmp_json} | {group_json_name(self.gid)}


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
                publish_generation(((g.source, gdir / group_json_name(gid)),))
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
                gen = _json_gen(gdir / group_json_name(gid))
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


def group_record_attachments(path: Path) -> list[Path]:
    """Find the legacy point and index files referred to by the group record."""
    name = parse_name(path.name)
    if name is None or name.role != "json":
        raise ValueError(f"{path.name}: not a group record")
    group = read_group(path.parent, name.gid, infer_missing_id=True)
    return [file for file in (group.ply, group.indices, *group.inliers.values()) if file is not None]


def commit_groups(d: Path, stage: Callable[[Stager], None], replaced: Iterable[int]) -> None:
    """Replace the files of groups ``replaced`` in ``d/groups``, one group at a time.

    ``stage(stager)`` writes the new files of the groups that stay, each
    through ``stager.group(gid)`` (as :func:`cloudet.data.group_storage.stage_group`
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
            path = gdir / group_json_name(group_id)
            preserve_legacy_record(path, GROUP, attachments=lambda: group_record_attachments(path))
        publish_generation((w.tmp_json, gdir / group_json_name(gid)) for gid, w in writers.items())
        publish_generation((gdir / group_json_name(gid), gdir / file_name(gid, folder.next_gen(gid), "deleted"))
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
