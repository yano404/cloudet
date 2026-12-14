"""Identify the content of the point file used to build a cache.

Caches (display points, pick index, thinned clouds and ICP edges) record the
cloud they were made from. Recording its absolute path and modification time
made every cache stale as soon as the project and its clouds were moved or
copied (another disk, another machine), although the cloud is the same.

A cloud is identified by its size and the SHA-1 of its whole content: moving
or copying it keeps them, any change of a point changes them. Hashing a large
cloud takes seconds, so the hash is remembered beside the caches
(``<memo_dir>/cloud_identity.json``) with the file's resolved path, size and
mtime, inode and change time. Compute it again when that file state changes.

A remembered hash made within ``RACY_NS`` of either file timestamp is not trusted (git's "racy git"):
the file may have been rewritten with the same size within the file system's time resolution
(coarse on exFAT), keeping its mtime. Such a record is hashed again until it is older than that.

Records written before (``source_path`` / ``cloud`` with ``mtime_ns``) still
match a file that has not moved or changed since, so caches made in place
are not rebuilt.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from cloudet.core.plyio import read_ply_xyz
from cloudet.data.files import FileVersion, file_digest
from cloudet.data.formats import load_cache, store_cache

__all__ = [
    "MEMO_FILE", "CloudSource", "capture_cloud_source", "cloud_identity", "legacy_record_matches",
    "memoized_cloud_identity", "prepare_cloud_identity",
]

MEMO_FILE = "cloud_identity.json"
RACY_NS = 2 * 10**9  # mtime resolution to allow for (exFAT: 2 s)
_CHUNK = 8 << 20
_MEMORY_LIMIT = 256  # Bound the number of file versions remembered in one process.
_recent_digests: OrderedDict[tuple[Path, FileVersion], str] = OrderedDict()
_digest_lock = Lock()


def _read_memo(memo: Path) -> dict:
    try:
        doc = load_cache(memo, "cloud_identity", 1)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _source_state(resolved, info):
    return {"path": str(resolved), "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "device": info.st_dev, "inode": info.st_ino, "changed_ns": info.st_ctime_ns}


def _past_timestamp_resolution(read_ns, modified_ns, changed_ns):
    return read_ns - max(modified_ns, changed_ns) >= RACY_NS


def _matching_identity(memo, state):
    entry = _read_memo(memo).get(state["path"])
    if (isinstance(entry, dict) and all(entry.get(key) == value for key, value in state.items())
            and entry.get("content_sha1") and _past_timestamp_resolution(
                int(entry.get("hashed_ns", 0)), state["mtime_ns"], state["changed_ns"])):
        return {"size_bytes": state["size_bytes"], "content_sha1": str(entry["content_sha1"])}
    return None


def memoized_cloud_identity(path: str | Path, *, memo_dir: str | Path):
    """Identify an unchanged source from its memo without hashing any cloud bytes."""
    resolved = Path(path).expanduser().resolve()
    return _matching_identity(Path(memo_dir) / MEMO_FILE, _source_state(resolved, resolved.stat()))


@dataclass(frozen=True)
class CloudSource:
    """The selected path and file version that give a point array its identity."""

    selected: Path
    path: Path
    version: FileVersion | None

    def matches_point_file(self):
        """Check the selected path and the file's metadata without reading points."""
        return self.selected.resolve() == self.path and FileVersion.at_path(self.path) == self.version

    def read_points(self):
        """Read the captured points, refusing a replacement during the read."""
        self.require_same_cloud()
        points = read_ply_xyz(self.path)
        self.require_same_cloud()
        return points

    def require_same_cloud(self):
        """Refuse to derive saved data from a different version of the cloud."""
        if self.version is None:
            raise FileNotFoundError(self.selected)
        if not self.matches_point_file():
            raise OSError("The scan points changed. Open the scan again.")


def capture_cloud_source(path):
    """Capture the current file, or retain a source already associated with points."""
    if isinstance(path, CloudSource):
        return path
    selected = Path(path).expanduser().absolute()
    resolved = selected.resolve()
    return CloudSource(selected, resolved, FileVersion.at_path(resolved))


@dataclass(frozen=True)
class _PreparedCloudIdentity:
    identity: dict
    path: Path
    version: FileVersion
    memo: Path | None
    entry: dict | None = None

    def matches_source(self) -> bool:
        """Check that the open source still refers to the file whose hash was read."""
        return FileVersion.from_stat(self.path.stat()) == self.version

    def remember(self) -> None:
        """Publish the small memo after a successful lookup or build."""
        if self.memo is None or self.entry is None:
            return
        memo = self.memo
        try:
            if not self.matches_source():
                return
            doc = _read_memo(memo)
            doc[self.entry["path"]] = self.entry
            store_cache(memo, "cloud_identity", 1, doc, indent=None, sort_keys=True, newline=False)
        except OSError:
            pass



def _cancel_identity_read(should_stop):
    if should_stop is not None and should_stop():
        raise InterruptedError("reading the cloud identity was stopped")


def _file_cloud_sha1(path, version, hashed_ns, should_stop):
    stable = _past_timestamp_resolution(hashed_ns, version.modified_ns, version.changed_ns)
    key = path, version
    if stable:
        with _digest_lock:
            found = _recent_digests.get(key)
            if found is not None:
                _recent_digests.move_to_end(key)
                return found
    digest = file_digest(path, algorithm="sha1", chunk_bytes=_CHUNK, should_stop=should_stop)
    _cancel_identity_read(should_stop)
    if stable and FileVersion.at_path(path) == version:
        with _digest_lock:
            _recent_digests[key] = digest
            _recent_digests.move_to_end(key)
            if len(_recent_digests) > _MEMORY_LIMIT:
                _recent_digests.popitem(last=False)
    return digest


def prepare_cloud_identity(path: str | Path, *, memo_dir: str | Path | None = None,
                           should_stop=None) -> _PreparedCloudIdentity:
    """Read the source identity and stage its memo entry without writing a cache."""
    _cancel_identity_read(should_stop)
    path = Path(path).expanduser()
    resolved = path.resolve()
    info = resolved.stat()
    version = FileVersion.from_stat(info)
    state = _source_state(resolved, info)
    memo = None if memo_dir is None else Path(memo_dir) / MEMO_FILE
    if memo is not None:
        identity = _matching_identity(memo, state)
        if identity is not None:
            _cancel_identity_read(should_stop)
            return _PreparedCloudIdentity(identity, path, version, memo)
    hashed_ns = time.time_ns()
    sha1 = _file_cloud_sha1(resolved, version, hashed_ns, should_stop)
    _cancel_identity_read(should_stop)
    identity = {"size_bytes": state["size_bytes"], "content_sha1": sha1}
    entry = {**state, "content_sha1": sha1, "hashed_ns": hashed_ns}
    return _PreparedCloudIdentity(identity, path, version, memo, entry)


def cloud_identity(path: str | Path, *, memo_dir: str | Path | None = None, write_memo: bool = True,
                   should_stop=None) -> dict:
    """Return the cloud's size and SHA-1, reusing a valid memo when available."""
    prepared = prepare_cloud_identity(path, memo_dir=memo_dir, should_stop=should_stop)
    _cancel_identity_read(should_stop)
    if write_memo:
        prepared.remember()
    return prepared.identity


def legacy_record_matches(record: dict, path: str | Path, *, path_key: str, size_key: str) -> bool:
    """Whether an older record (absolute path, size, mtime_ns) names ``path`` as it is now."""
    try:
        p = Path(path).expanduser().resolve()
        st = p.stat()
        return (str(record.get(path_key)) == str(p) and int(record.get(size_key, -1)) == int(st.st_size)
                and int(record.get("mtime_ns", -1)) == int(st.st_mtime_ns))
    except (OSError, TypeError, ValueError):
        return False


def matches_cloud_identity(recorded, current, path) -> bool:
    """Check a content identity or a scan record that predates content hashing."""
    if not isinstance(recorded, dict):
        return False
    if "cloud" in recorded and "mtime_ns" in recorded:
        return legacy_record_matches(recorded, path, path_key="cloud", size_key="size")
    return current is not None and recorded == current
