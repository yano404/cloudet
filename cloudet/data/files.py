"""Filesystem primitives for project records and writers."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from threading import local
from typing import Any
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused


_reads = ContextVar("project_reads", default=None)
_before_publish = ContextVar("before_project_publish", default=None)
_active_update = ContextVar("active_project_update", default=None)
_held = local()


@dataclass(frozen=True)
class FileVersion:
    """Identity and timestamps used to detect a changed file within a session."""

    device: int
    inode: int
    size_bytes: int | None = None
    modified_ns: int | None = None
    changed_ns: int | None = None

    @classmethod
    def from_stat(cls, info: os.stat_result, *, identity_only: bool = False) -> FileVersion:
        """Capture file state, or only the identity of a container being watched."""
        if identity_only:
            return cls(info.st_dev, info.st_ino)
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


    @classmethod
    def at_path(cls, path: Path) -> FileVersion | None:
        """Read a file's current state without opening it."""
        try:
            return cls.from_stat(path.stat())
        except OSError:
            return None


def file_digest(path: str | Path, *, algorithm: str = "sha256", chunk_bytes: int = 1024 * 1024,
                should_stop: Callable[[], bool] | None = None) -> str:
    """Hash an input in chunks, with optional cancellation between reads."""
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            if should_stop is not None and should_stop():
                raise InterruptedError(f"hashing {path} was stopped")
            digest.update(block)
    return digest.hexdigest()


def file_digest_if_readable(path: str | Path) -> str | None:
    """Return the SHA-256 when the input is available."""
    try:
        return file_digest(path)
    except OSError:
        return None


def file_digest_if_present(path: Path) -> str | None:
    """Hash a regular file if present, letting read errors propagate."""
    return file_digest(path) if path.is_file() else None


def content_digest(data: bytes, *, algorithm: str = "sha256") -> str:
    """Hash bytes already read from an input."""
    return hashlib.new(algorithm, data).hexdigest()


_SHA256_DIGEST = re.compile(r"[0-9a-f]{64}")


def is_sha256_digest(value: object) -> bool:
    """Recognize a SHA-256 digest written as lowercase ASCII hexadecimal."""
    return isinstance(value, str) and _SHA256_DIGEST.fullmatch(value) is not None


def json_bytes(value: Any, *, separators=None, ensure_ascii: bool = True, default=None) -> bytes:
    """Serialize with sorted keys, retaining a record's existing JSON encoding options."""
    return json.dumps(value, sort_keys=True, separators=separators, ensure_ascii=ensure_ascii,
                      default=default).encode("utf-8")


def json_digest(value: Any, *, algorithm: str = "sha256", separators=None, ensure_ascii: bool = True) -> str:
    """Hash the JSON encoding with sorted keys."""
    return content_digest(json_bytes(value, separators=separators, ensure_ascii=ensure_ascii), algorithm=algorithm)


@contextmanager
def capture_reads(*, include_missing: bool = False, isolated: bool = False):
    """Capture input bytes, optionally keeping selection reads out of the parent inputs."""
    captured_records = {}
    parent_capture = None if isolated else _reads.get()
    parent_records, parent_includes_missing = parent_capture or (None, False)
    if parent_records is not None:
        include_missing = include_missing or parent_includes_missing
    token = _reads.set((captured_records, include_missing))
    try:
        yield captured_records
    finally:
        _reads.reset(token)
        if parent_records is not None:
            for path, data in captured_records.items():
                if (data is not None or parent_includes_missing) and parent_records.setdefault(path, data) != data:
                    raise ValueError(f"project input changed while being read: {path.name}")


def read_bytes(path: str | Path) -> bytes:
    """Read input bytes and register the version in any active capture."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        _capture_read(path, None)
        raise
    _capture_read(path, data)
    return data


def _capture_read(path: Path, data: bytes | None) -> None:
    capture = _reads.get()
    if capture is None:
        return
    captured_records, include_missing = capture
    if data is not None or include_missing:
        previous = captured_records.setdefault(path.resolve(), data)
        if previous != data:
            raise ValueError(f"project input changed while being read: {path.name}")


def read_json(path: str | Path, *, encoding: str = "utf-8-sig") -> Any:
    """Read a UTF-8 project record and capture its bytes if requested."""
    return json.loads(read_bytes(path).decode(encoding))


@contextmanager
def track_publications(before_replace: Callable[[Path | None, Path], None]):
    """Observe each replacement, with no source for a removal."""
    parent_observer = _before_publish.get()

    def notify(source, target):
        if parent_observer is not None:
            parent_observer(source, target)
        before_replace(source, target)

    token = _before_publish.set(notify)
    try:
        yield
    finally:
        _before_publish.reset(token)


def publish_generation(staged: Iterable[tuple[Path, Path]], *, index: tuple[Path, Path] | None = None) -> None:
    """Publish staged siblings in order, replacing the generation's index last.

    The caller holds the writer lock if required and handles recovery if publication
    stops partway through. The index refers only to payloads already published.
    """
    before_replace = _before_publish.get()
    for source, target in staged:
        if before_replace is not None:
            before_replace(source, target)
        os.replace(source, target)
    if index is not None:
        if before_replace is not None:
            before_replace(*index)
        os.replace(*index)


def remove_file(path: Path) -> None:
    """Remove a published file without losing its prior version during recovery."""
    before_replace = _before_publish.get()
    if before_replace is not None and path.exists():
        before_replace(None, path)
    path.unlink(missing_ok=True)


def write_atomic(path: str | Path, write, *, sync: bool = False, mkdir: bool = True) -> Path:
    """Replace one file with the result of writing to a private sibling."""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    staged_file = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        with staged_file.open("wb") as handle:
            write(handle)
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
        publish_generation(((staged_file, path),))
    except BaseException:
        staged_file.unlink(missing_ok=True)
        raise
    return path


def write_npy_atomic(path: str | Path, array) -> Path:
    """Publish a complete NumPy array using the same replacement as other records."""
    return write_atomic(path, lambda handle: np.save(handle, array))


def copy_atomic(source: Path, target: Path, *, preserve_metadata: bool = False) -> Path:
    """Publish a durable copy, optionally keeping its source's file metadata."""
    def copy(output):
        with source.open("rb") as incoming:
            shutil.copyfileobj(incoming, output)
        if preserve_metadata:
            output.flush()
            shutil.copystat(source, output.name)

    return write_atomic(target, copy, sync=True)


def json_file_bytes(doc: Any, *, indent: int | None = 2, ensure_ascii: bool = False,
                    newline: bool = True, sort_keys: bool = False) -> bytes:
    """Serialize JSON with the formatting used when publishing project files."""
    data = json.dumps(doc, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys) + ("\n" if newline else "")
    return data.encode("utf-8")


def write_json_atomic(path: str | Path, doc: Any, *, indent: int | None = 2, ensure_ascii: bool = False,
                      sync: bool = False, newline: bool = True, mkdir: bool = True, sort_keys: bool = False,
                      preserve_metadata: bool = False) -> Path:
    """Publish JSON, optionally carrying the existing file's metadata into the replacement."""
    data = json_file_bytes(doc, indent=indent, ensure_ascii=ensure_ascii, newline=newline, sort_keys=sort_keys)

    def write(handle):
        handle.write(data)
        if preserve_metadata:
            handle.flush()
            shutil.copystat(path, handle.name)

    return write_atomic(path, write, sync=sync, mkdir=mkdir)


class FileLock:
    """An advisory lock released by the OS even when the process exits abruptly."""

    def __init__(self, path: Path, *, directory: bool = False):
        self.path = path
        self.directory = directory
        self.handle = None

    def acquire(self, *, wait: bool = True, shared: bool = False) -> bool:
        """Hold a shared or exclusive lock, or return False when it is busy."""
        if self.directory:
            handle = os.open(self.path, os.O_RDONLY)
        elif shared:
            handle = self.path.open("rb")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.path.open("a+b")
        try:
            if os.name == "nt":
                handle.seek(0)
                if shared:
                    mode = msvcrt.LK_RLCK if wait else msvcrt.LK_NBRLCK
                else:
                    mode = msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK
                msvcrt.locking(handle.fileno(), mode, 1)
            else:
                mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(handle, mode | (0 if wait else fcntl.LOCK_NB))
        except OSError as error:
            self._close(handle)
            if isinstance(error, BlockingIOError) or os.name == "nt" and error.errno in (13, 36):
                return False
            raise
        self.handle = handle
        return True

    def release(self) -> None:
        """Release the lock by closing its handle."""
        if self.handle is not None:
            self._close(self.handle)
            self.handle = None

    def _close(self, handle) -> None:
        if self.directory:
            os.close(handle)
        else:
            handle.close()


class ProjectWriteBusy(CalculationRefused):
    """Another operation owns the project writer."""


def project_write_lock_path(root: str | Path) -> Path:
    """Locate the writer lock shared by project record updates."""
    return Path(root).resolve() / ".cloudet-write.lock"


@contextmanager
def project_writer(root: str | Path, *, wait: bool = True):
    """Serialize project transactions across threads and processes."""
    lock_path = project_write_lock_path(root)
    writer_locks = getattr(_held, "paths", None)
    if writer_locks is None:
        writer_locks = _held.paths = set()
    if lock_path in writer_locks:
        yield
        return
    lock = FileLock(lock_path)
    if not lock.acquire(wait=wait):
        raise ProjectWriteBusy("another process is writing the project")
    writer_locks.add(lock_path)
    try:
        yield
    finally:
        writer_locks.remove(lock_path)
        lock.release()


PROJECT_UPDATE_DIR = ".cloudet-update"
PROJECT_UPDATE_MANIFEST = "manifest.json"


def active_project_targets(root: Path) -> set[Path] | None:
    """Return the targets tracked by this context for the resolved project."""
    update = _active_update.get()
    if update is None:
        return None
    project, targets = update
    return targets if project == root else None


@contextmanager
def track_project_update(root: Path, targets: set[Path]):
    """Identify the publication this context can read before it is committed."""
    token = _active_update.set((root, targets))
    try:
        yield
    finally:
        _active_update.reset(token)


class InterruptedProjectUpdate(CalculationRefused):
    """The project has a partial update that must be recovered before use."""


def _validate_project_update_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.keys() != {"records", "versions", "complete"}:
        raise ValueError("expected only the current update manifest fields")
    if type(manifest["complete"]) is not bool:
        raise ValueError("expected a boolean completion flag")
    records, versions = manifest.get("records"), manifest.get("versions")
    if not isinstance(records, dict) or not isinstance(versions, dict) or records.keys() != versions.keys():
        raise ValueError("expected matching record and version tables")
    for target, backup in records.items():
        if not target or (backup is not None and (not isinstance(backup, str) or not backup)):
            raise ValueError("expected a target name and optional backup name")
        digests = versions[target]
        if (not isinstance(digests, list) or not digests
                or any(digest is not None and not is_sha256_digest(digest) for digest in digests)):
            raise ValueError(f"{target}: expected a nonempty list of recorded digests")
        if (backup is None) != (digests[0] is None):
            raise ValueError(f"{target}: backup and original digest disagree")


def read_project_update_manifest(journal: Path) -> dict:
    """Read and validate the published journal before deciding whether to recover."""
    try:
        manifest = read_json(journal / PROJECT_UPDATE_MANIFEST)
        _validate_project_update_manifest(manifest)
        return manifest
    except (OSError, ValueError) as error:
        raise InterruptedProjectUpdate("The pending project update cannot be read.") from error


def require_committed_update(root: str | Path) -> None:
    """Refuse to read a project with an unfinished publication."""
    root = Path(root).resolve()
    if active_project_targets(root) is not None:
        return
    journal = root / PROJECT_UPDATE_DIR
    if not journal.exists():
        return
    if not read_project_update_manifest(journal)["complete"]:
        raise InterruptedProjectUpdate("A project update was interrupted. Open the project for editing to recover it.")



@contextmanager
def project_reader(root: str | Path):
    """Read a set of records without crossing a write publication."""
    lock_path = project_write_lock_path(root)
    if lock_path in getattr(_held, "paths", ()):
        yield
        return
    reader_locks = getattr(_held, "read_paths", None)
    if reader_locks is None:
        reader_locks = _held.read_paths = set()
    if lock_path in reader_locks:
        yield
        return
    lock = FileLock(lock_path)
    try:
        acquired = lock.acquire(shared=True)
    except FileNotFoundError:
        require_committed_update(lock_path.parent)
        yield
        if lock_path.exists():
            raise CalculationRefused("the project changed while being read; read it again")
        return
    if not acquired:
        raise CalculationRefused("another process is writing the project")
    reader_locks.add(lock_path)
    try:
        require_committed_update(lock_path.parent)
        yield
    finally:
        reader_locks.remove(lock_path)
        lock.release()


def reserve_number(root: str | Path, counter: Path, minimum: int) -> int:
    """Reserve an ID before use, retaining the high-water mark after deletion."""
    with project_writer(root):
        try:
            stored = int(counter.read_text(encoding="ascii"))
        except FileNotFoundError:
            stored = minimum
        number = max(minimum, stored)
        write_atomic(counter, lambda handle: handle.write(f"{number + 1}\n".encode("ascii")), sync=True)
        return number
