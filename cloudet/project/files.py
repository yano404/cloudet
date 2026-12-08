"""Filesystem primitives for project records and writers."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
from threading import local
from typing import Any
from uuid import uuid4


_reads = ContextVar("project_reads", default=None)
_held = local()


def file_digest(path: str | Path) -> str:
    """Hash an input without loading the whole file into memory."""
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@contextmanager
def capture_reads():
    """Capture the exact bytes of records read in this operation."""
    records = {}
    parent = _reads.get()
    token = _reads.set(records)
    try:
        yield records
    finally:
        _reads.reset(token)
        if parent is not None:
            for path, data in records.items():
                if parent.setdefault(path, data) != data:
                    raise ValueError(f"project input changed while being read: {path.name}")


def read_bytes(path: str | Path) -> bytes:
    path = Path(path)
    data = path.read_bytes()
    records = _reads.get()
    if records is not None:
        key = path.resolve()
        previous = records.setdefault(key, data)
        if previous != data:
            raise ValueError(f"project input changed while being read: {path.name}")
    return data


def read_json(path: str | Path, *, encoding: str = "utf-8-sig") -> Any:
    """Read a UTF-8 project record and capture its bytes if requested."""
    return json.loads(read_bytes(path).decode(encoding))


def write_atomic(path: str | Path, write, *, sync: bool = False, mkdir: bool = True) -> Path:
    """Replace one file with the result of writing to a private sibling."""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as handle:
            write(handle)
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def write_json_atomic(path: str | Path, doc: Any, *, indent: int | None = 2, ensure_ascii: bool = False,
                      sync: bool = False, newline: bool = True, mkdir: bool = True, sort_keys: bool = False) -> Path:
    data = json.dumps(doc, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys) + ("\n" if newline else "")
    return write_atomic(path, lambda handle: handle.write(data.encode("utf-8")), sync=sync, mkdir=mkdir)


class FileLock:
    """An advisory lock released by the OS even when the process exits abruptly."""

    def __init__(self, path: Path, *, directory: bool = False):
        self.path = path
        self.directory = directory
        self.handle = None

    def acquire(self, *, wait: bool = True) -> bool:
        if self.directory:
            handle = os.open(self.path, os.O_RDONLY)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except OSError as error:
            self._close(handle)
            if isinstance(error, BlockingIOError) or os.name == "nt" and error.errno in (13, 36):
                return False
            raise
        self.handle = handle
        return True

    def release(self) -> None:
        if self.handle is not None:
            self._close(self.handle)
            self.handle = None

    def _close(self, handle) -> None:
        if self.directory:
            os.close(handle)
        else:
            handle.close()


@contextmanager
def project_writer(root: str | Path):
    """Serialize project transactions across threads and processes."""
    path = Path(root).resolve() / ".cloudet-write.lock"
    active = getattr(_held, "paths", None)
    if active is None:
        active = _held.paths = set()
    if path in active:
        yield
        return
    lock = FileLock(path)
    if not lock.acquire():
        raise ValueError("another process is writing the project")
    active.add(path)
    try:
        yield
    finally:
        active.remove(path)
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
