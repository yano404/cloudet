"""Commit and recover the files of planes saved in a scan."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

if sys.platform == "darwin":
    import fcntl

from cloudet.data.files import publish_generation
from cloudet.data.layout import SCANS_SUBDIR
from cloudet.data.mark_planes.availability import require_mark_planes
from cloudet.data.osfiles import list_dir
from cloudet.data.formats import MARK_PLANE, encode_payload, load_payload
from cloudet.data.records import record_document

__all__ = [
    "FILES_VERSION",
    "PlaneFiles",
    "PlaneWriter",
    "PartialCommit",
    "commit_planes",
    "file_name",
    "parse_name",
    "plane_files_for_id",
    "read_plane_record",
    "scan_plane_docs",
    "scan_plane_files",
    "scan_planes_folder",
    "warn_unreadable",
]


from cloudet.data.mark_planes.paths import Name, plane_record_name, file_name, parse_name, planes_dir
from cloudet.data.mark_planes.reader import FILES_VERSION, PlaneFiles, UnreadablePlaneInliers, read_plane_record

log = logging.getLogger(__name__)

@dataclass
class _Folder:
    """What ``planes/`` holds, by plane id (one listing)."""

    gdir: Path
    names: dict[int, list[Name]] = field(default_factory=dict)

    @classmethod
    def list(cls, gdir: Path, plane_ids: set[int] | None = None) -> _Folder:
        """Index the plane filenames once, optionally for a subset of plane IDs."""
        folder = cls(gdir)
        if plane_ids is not None:
            for plane_id in plane_ids:
                if (gdir / plane_record_name(plane_id)).is_file():
                    folder.names[plane_id] = [Name(plane_id, 0, "json")]
            plane_ids = plane_ids - folder.names.keys()
        if (plane_ids is None or plane_ids) and gdir.is_dir():
            for path in list_dir(gdir):
                name = parse_name(path.name)
                if name is not None and (plane_ids is None or name.plane_id in plane_ids) and path.is_file():
                    folder.names.setdefault(name.plane_id, []).append(name)
        return folder

    def has(self, plane_id: int, role: str) -> bool:
        """Test whether the listing contains the plane's requested file role."""
        return any(name.role == role for name in self.names.get(plane_id, ()))

    def next_gen(self, plane_id: int) -> int:
        """Choose a generation beyond the current and leftover files."""
        return max((name.gen for name in self.names.get(plane_id, ())), default=0) + 1

    def without_json(self, plane_id: int) -> tuple[str, PlaneFiles | None]:
        """State of a plane with no json and no .deleted: ``("pending", tmp)`` (a commit stopped
        half way: read the tmp), ``("garbage", None)`` (what writing a save left: removable) or
        ``("unknown", None)`` (keep everything; report it unreadable)."""
        names = self.names.get(plane_id, [])
        pending_files = [name for name in names if name.role == "tmp"]
        if not pending_files:
            return "garbage", None
        newest_generation = max(name.gen for name in pending_files)
        try:
            plane = read_plane_record(self.gdir, plane_id, self.gdir / file_name(plane_id, newest_generation, "tmp"))
            with open(plane.source, encoding="utf-8") as stream:
                replaces = load_payload(Path(stream.name), MARK_PLANE).get("replaces")
        except (OSError, ValueError):
            plane, replaces = None, "incomplete"
        if plane is not None and replaces is None:
            return "garbage", None  # a new plane's tmp: its rename cannot stop half way
        older = [name for name in names if name.gen != newest_generation]
        if plane is None:
            return ("unknown", None) if older else ("garbage", None)
        if isinstance(replaces, int) and any(name.gen == replaces and name.role != "tmp" for name in older):
            return "pending", plane
        return "unknown", None


def scan_plane_files(d: Path, *, editable: bool = False) -> tuple[list[PlaneFiles], dict[int, str]]:
    """Readable planes of scan folder ``d`` (its ``planes/``, by id), and the others (id -> reason)."""
    return scan_planes_folder(planes_dir(Path(d)), editable=editable)


def plane_files_for_id(project_dir: str | Path, plane_id: int) -> PlaneFiles | None:
    """Read one plane from a scan, distinguishing missing from unreadable."""
    plane_id = int(plane_id)
    planes, unreadable = scan_planes_folder(planes_dir(Path(project_dir)), plane_ids={plane_id})
    if plane_id in unreadable:
        raise ValueError(unreadable[plane_id])
    return planes[0] if planes else None


def scan_planes_folder(gdir: Path, *, editable: bool = False, plane_ids: set[int] | None = None,
                       inlier_errors: dict[int, str] | None = None) -> tuple[list[PlaneFiles], dict[int, str]]:
    """List readable planes and their errors, optionally identifying unreadable fitted inliers."""
    gdir = Path(gdir)
    scan = gdir.parent
    root = scan.parent.parent if scan.parent.name == SCANS_SUBDIR else scan
    require_mark_planes(root, scan=scan)
    folder = _Folder.list(gdir, plane_ids)
    planes, unreadable = [], {}
    for plane_id in sorted(folder.names):
        if folder.has(plane_id, "json"):
            try:
                planes.append(read_plane_record(gdir, plane_id, editable=editable))
            except Exception as error:  # Keep other planes readable when one is broken.
                unreadable[plane_id] = f"{plane_record_name(plane_id)}: {type(error).__name__}: {error}"
                if inlier_errors is not None and isinstance(error, UnreadablePlaneInliers):
                    inlier_errors[plane_id] = str(error)
        elif not folder.has(plane_id, "deleted"):
            state, plane = folder.without_json(plane_id)
            if state == "pending":
                if editable:
                    try:
                        plane = read_plane_record(gdir, plane_id, plane.source, editable=True)
                    except Exception as error:
                        unreadable[plane_id] = f"{plane.source.name}: {type(error).__name__}: {error}"
                        continue
                planes.append(plane)
            elif state == "unknown":
                unreadable[plane_id] = (f"plane_{plane_id:03d}: no json, and the files left do not show a save that stopped "
                            "half way (kept as they are)")
    return planes, unreadable


def scan_plane_docs(d: Path, *, editable: bool = False) -> tuple[list[dict], dict[int, str]]:
    """Readable plane documents of scan folder ``d`` (by id), and the others (id -> reason).

    ``editable``: also require what the editor needs (see the module docstring).
    """
    planes, unreadable = scan_plane_files(d, editable=editable)
    return [plane.doc for plane in planes], unreadable


def warn_unreadable(d: Path, bad: Mapping[int, str]) -> None:
    """Report skipped planes and the reasons their files were preserved."""
    for plane_id, why in sorted(bad.items()):
        log.warning("%s: plane %d is not loaded and will be kept as is (%s)", d, plane_id, why)


# saving


class PartialCommit(Exception):
    """Committing stopped part way: the disk shows ``committed`` planes saved
    and ``deleted`` ones deleted; the others are as before."""

    def __init__(self, committed: set[int], deleted: set[int], cause: BaseException, *,
                 unknown: set[int] = frozenset()):
        self.committed, self.deleted, self.cause = set(committed), set(deleted), cause
        self.unknown = set(unknown)  # cannot be told (the disk could not be read): kept, written again next save
        done = ", ".join(f"p{g}" for g in sorted(self.committed | self.deleted)) or "none"
        extra = f"; not known: {', '.join(f'p{g}' for g in sorted(self.unknown))}" if self.unknown else ""
        super().__init__(f"planes saved: {done}{extra}; the others were not ({type(cause).__name__}: {cause})")


def _sync_fd(fd: int) -> None:
    if sys.platform == "darwin":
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


def _remove_plane_files(gdir: Path, names: Iterable[Name], keep: set[str] = frozenset()) -> None:
    """Remove the given cloudet files of one plane except ``keep``; a tombstone only once
    every other file of the plane is gone."""
    names = [n for n in names if n.file not in keep]
    ok = all([_unlink(gdir / n.file) for n in names if n.role != "deleted"])
    if ok:
        for n in names:
            if n.role == "deleted":
                _unlink(gdir / n.file)


@dataclass
class PlaneWriter:
    """The new files of one plane in one save (generation ``gen``, replacing generation ``replaces``)."""

    gdir: Path
    plane_id: int
    gen: int
    replaces: int | None  # None: a new plane
    files: list[Path] = field(default_factory=list)  # every file created, the tmp json last
    tmp_json: Path | None = None

    def create(self, role: str, index: int | None = None) -> Path:
        """A new, empty file of this generation (recorded before it is written; never an existing one)."""
        path = self.gdir / file_name(self.plane_id, self.gen, role, index)
        if path in self.files:
            raise ValueError(f"{path.name} written twice in one save")
        self.files.append(path)
        try:
            with open(path, "xb"):
                pass
        except FileExistsError:
            self.files.remove(path)
            raise RuntimeError(f"{path.name} exists: generation {self.gen} of plane {self.plane_id} is taken") from None
        return path

    def done(self, path: Path) -> None:
        """``path`` is written: make it reach the disk."""
        _sync_file(path)

    def write_json(self, doc: dict) -> None:
        """Write and flush the record that will publish this generation."""
        path = self.create("tmp")
        with open(path, "w", encoding="utf-8") as f:
            payload = {**doc, "files": FILES_VERSION, "replaces": self.replaces}
            json.dump(record_document(MARK_PLANE, encode_payload(MARK_PLANE, payload)), f, indent=2)
        self.done(path)
        self.tmp_json = path

    @property
    def names(self) -> set[str]:
        """The files the committed json names, and the json."""
        return {p.name for p in self.files if p != self.tmp_json} | {plane_record_name(self.plane_id)}


class Stager:
    """Hands each plane of a save its :class:`PlaneWriter`."""

    def __init__(self, gdir: Path):
        self.gdir = gdir
        self.folder = _Folder.list(gdir)
        self.writers: dict[int, PlaneWriter] = {}

    def plane(self, plane_id: int) -> PlaneWriter:
        """Allocate a writer and remember the generation it may replace."""
        plane_id = int(plane_id)
        if plane_id in self.writers:
            raise ValueError(f"plane {plane_id} written twice in one save")
        self.gdir.mkdir(parents=True, exist_ok=True)
        replaces = None
        if self.folder.has(plane_id, "json"):
            try:
                replaces = read_plane_record(self.gdir, plane_id).gen
            except Exception as error:
                raise ValueError(f"plane {plane_id} on disk cannot be read and is kept as is ({error})") from error
        writer = PlaneWriter(self.gdir, plane_id, self.folder.next_gen(plane_id), replaces)
        self.writers[plane_id] = writer
        return writer

    def files(self) -> list[Path]:
        """List staged files that can be removed if publication fails."""
        return [path for writer in self.writers.values() for path in writer.files]


def _resume(gdir: Path) -> None:
    """Step 0: finish what a stopped save committed (a .json.tmp or a .deleted without json)."""
    folder = _Folder.list(gdir)
    moved = False
    for plane_id, names in folder.names.items():
        if folder.has(plane_id, "json"):
            if folder.has(plane_id, "deleted"):  # the deletion was not committed
                for name in names:
                    if name.role == "deleted":
                        _unlink(gdir / name.file)
        elif folder.has(plane_id, "deleted"):
            _remove_plane_files(gdir, names)
        else:
            state, plane = folder.without_json(plane_id)
            if state == "pending":
                publish_generation(((plane.source, gdir / plane_record_name(plane_id)),))
                moved = True
    if moved:
        _sync_dir(gdir)


def _clean(gdir: Path) -> None:
    """Step 1: remove what a stopped save left (in planes that read whole; generation files without a json)."""
    folder = _Folder.list(gdir)
    for plane_id, names in folder.names.items():
        if folder.has(plane_id, "json"):
            try:
                plane = read_plane_record(gdir, plane_id, editable=True)
            except Exception:  # unreadable (or not editable here): touch nothing
                continue
            _remove_plane_files(gdir, names, plane.names)
        elif not folder.has(plane_id, "deleted") and folder.without_json(plane_id)[0] == "garbage":
            _remove_plane_files(gdir, [name for name in names if name.gen])


def _remove_old_files(gdir: Path, writers: Mapping[int, PlaneWriter], deleted: set[int]) -> None:
    """Step 4: the files the committed jsons no longer name; the deleted planes' files, tombstones
    last. Never raises: what is left is removed by the next save."""
    try:
        folder = _Folder.list(gdir)
        for plane_id, writer in writers.items():
            _remove_plane_files(gdir, folder.names.get(plane_id, ()), writer.names)
        for plane_id in deleted:
            _remove_plane_files(gdir, folder.names.get(plane_id, ()))
    except Exception as e:
        log.warning("%s: old files are left for the next save (%s: %s)", gdir, type(e).__name__, e)


def _json_gen(path: Path) -> int | None:
    """The generation a json names files of (by their names only), or None when that cannot be told."""
    try:
        document = load_payload(path, MARK_PLANE)
        names = [document.get("ply_file"), document.get("indices_file")]
        generations = {parse_name(filename).gen for filename in names if isinstance(filename, str) and parse_name(filename) is not None}
        return generations.pop() if len(generations) == 1 else None
    except Exception:
        return None


@dataclass
class _DiskState:
    committed: set[int] = field(default_factory=set)
    deleted: set[int] = field(default_factory=set)
    pending: set[int] = field(default_factory=set)  # committed, but the json not there yet (rename cut)
    unknown: set[int] = field(default_factory=set)  # cannot tell: nothing of the plane is removed


def _on_disk(gdir: Path, writers: Mapping[int, PlaneWriter], deleting: set[int]) -> _DiskState:
    """What the disk shows after an exception while committing (never raises)."""
    disk_state = _DiskState()
    try:
        folder = _Folder.list(gdir)
    except Exception:
        disk_state.unknown = set(writers) | set(deleting)
        return disk_state
    for plane_id, writer in writers.items():
        try:
            if folder.has(plane_id, "json"):
                generation = _json_gen(gdir / plane_record_name(plane_id))
                if generation == writer.gen:
                    disk_state.committed.add(plane_id)
                elif generation is None or generation != writer.replaces:
                    disk_state.unknown.add(plane_id)
            else:
                state = folder.without_json(plane_id)[0]
                if state == "pending":
                    disk_state.committed.add(plane_id)  # reads as the new state; the next save finishes the rename
                    disk_state.pending.add(plane_id)
                elif writer.replaces is not None or state == "unknown":
                    disk_state.unknown.add(plane_id)
        except Exception:
            disk_state.unknown.add(plane_id)
    for plane_id in deleting:
        if folder.has(plane_id, "json"):
            continue
        if folder.has(plane_id, "deleted"):
            disk_state.deleted.add(plane_id)
        else:
            disk_state.unknown.add(plane_id)
    return disk_state


def commit_planes(d: Path, stage: Callable[[Stager], None], replaced: Iterable[int]) -> None:
    """Replace the files of planes ``replaced`` in ``d/planes``, one plane at a time.

    ``stage(stager)`` writes the new files of the planes that stay, each
    through ``stager.plane(plane_id)`` (as :func:`cloudet.data.mark_planes.storage.stage_plane`
    does). Groups in ``replaced`` that ``stage`` does not write are deleted.
    Every other file in ``planes/`` is kept. See the module docstring.
    """
    scan_path = Path(d)
    gdir = planes_dir(scan_path)
    replaced = {int(i) for i in replaced}
    if gdir.is_dir():
        _resume(gdir)
        _clean(gdir)
    stager = Stager(gdir)
    try:
        stage(stager)
        unfinished = [plane_id for plane_id, writer in stager.writers.items() if writer.tmp_json is None]
        if unfinished:
            raise RuntimeError(f"planes {unfinished} were not written whole")
        if set(stager.writers) - replaced:
            raise ValueError(f"planes {sorted(set(stager.writers) - replaced)} written but not in replaced")
    except BaseException:
        _discard(stager.files())
        raise
    writers = stager.writers
    folder = _Folder.list(gdir)
    deleting = {plane_id for plane_id in replaced - set(writers) if folder.has(plane_id, "json")}
    if not writers and not deleting:
        return
    try:
        publish_generation((writer.tmp_json, gdir / plane_record_name(plane_id)) for plane_id, writer in writers.items())
        publish_generation(
            (gdir / plane_record_name(plane_id), gdir / file_name(plane_id, folder.next_gen(plane_id), "deleted"))
            for plane_id in sorted(deleting)
        )
        synced = _sync_dir(gdir)
    except Exception as error:
        disk_state = _on_disk(gdir, writers, deleting)
        # only what is known not committed is removed; what cannot be told stays
        uncommitted = {
            plane_id for plane_id in writers if plane_id not in disk_state.committed and plane_id not in disk_state.unknown
        }
        _discard(path for plane_id in uncommitted for path in writers[plane_id].files)
        finished = {
            plane_id: writer for plane_id, writer in writers.items()
            if plane_id in disk_state.committed and plane_id not in disk_state.pending
        }
        if (disk_state.committed or disk_state.deleted) and _sync_dir(gdir):  # old files, as after a whole commit
            _remove_old_files(gdir, finished, disk_state.deleted)
        if disk_state.committed == set(writers) and disk_state.deleted == deleting:  # all of it reached the disk
            log.warning("%s: saved, but %s: %s", gdir, type(error).__name__, error)
            return
        if not disk_state.committed and not disk_state.deleted and not disk_state.unknown:
            raise  # nothing changed
        raise PartialCommit(disk_state.committed, disk_state.deleted, error, unknown=disk_state.unknown) from error
    if not synced:
        log.warning("%s: the folder could not be flushed to disk; old files are left for the next save", gdir)
        return
    _remove_old_files(gdir, writers, deleting)
