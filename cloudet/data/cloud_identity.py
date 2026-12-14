"""Which cloud file a cache was made from, wherever the project lives.

Caches (display points, pick index, thinned clouds and ICP edges) record the
cloud they were made from. Recording its absolute path and modification time
made every cache stale as soon as the project and its clouds were moved or
copied (another disk, another machine), although the cloud is the same.

A cloud is identified by its size and the SHA-1 of its whole content: moving
or copying it keeps them, any change of a point changes them. Hashing a large
cloud takes seconds, so the hash is remembered beside the caches
(``<memo_dir>/cloud_identity.json``) with the file's resolved path, size and
mtime, inode and change time. Compute it again when that file state changes.

A remembered hash made within ``RACY_NS`` of the file's mtime is not trusted (git's "racy git"):
the file may have been rewritten with the same size within the file system's time resolution
(coarse on exFAT), keeping its mtime. Such a record is hashed again until it is older than that.

Records written before (``source_path`` / ``cloud`` with ``mtime_ns``) still
match a file that has not moved or changed since, so caches made in place
are not rebuilt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from cloudet.data.files import FileVersion, file_digest
from cloudet.data.formats import load_cache, store_cache

__all__ = ["MEMO_FILE", "cloud_identity", "legacy_record_matches", "memoized_cloud_identity", "prepare_cloud_identity"]

MEMO_FILE = "cloud_identity.json"
RACY_NS = 2 * 10**9  # mtime resolution to allow for (exFAT: 2 s)
_CHUNK = 8 << 20


def _read_memo(memo: Path) -> dict:
    try:
        doc = load_cache(memo, "cloud_identity", 1)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def _source_state(resolved, info):
    return {"path": str(resolved), "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "device": info.st_dev, "inode": info.st_ino, "changed_ns": info.st_ctime_ns}


def _matching_identity(memo, state):
    entry = _read_memo(memo).get(state["path"])
    if (isinstance(entry, dict) and all(entry.get(key) == value for key, value in state.items())
            and entry.get("content_sha1") and int(entry.get("hashed_ns", 0)) - state["mtime_ns"] >= RACY_NS):
        return {"size_bytes": state["size_bytes"], "content_sha1": str(entry["content_sha1"])}
    return None


def memoized_cloud_identity(path: str | Path, *, memo_dir: str | Path):
    """Identify an unchanged source from its memo without hashing any cloud bytes."""
    resolved = Path(path).expanduser().resolve()
    return _matching_identity(Path(memo_dir) / MEMO_FILE, _source_state(resolved, resolved.stat()))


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
            doc = _read_memo(memo)
            doc[self.entry["path"]] = self.entry
            store_cache(memo, "cloud_identity", 1, doc, indent=None, sort_keys=True, newline=False)
        except OSError:
            pass



@lru_cache(maxsize=256)
def _cloud_digest_for_file_state(path, version):
    """Reuse the digest in a read-only session only while the file state matches."""
    return file_digest(path, algorithm="sha1", chunk_bytes=_CHUNK)

def prepare_cloud_identity(path: str | Path, *, memo_dir: str | Path | None = None,
                           should_stop=None) -> _PreparedCloudIdentity:
    """Read the source identity and stage its memo entry without writing a cache."""
    path = Path(path).expanduser()
    resolved = path.resolve()
    info = resolved.stat()
    version = FileVersion.from_stat(info)
    state = _source_state(resolved, info)
    memo = None if memo_dir is None else Path(memo_dir) / MEMO_FILE
    if memo is not None:
        identity = _matching_identity(memo, state)
        if identity is not None:
            return _PreparedCloudIdentity(identity, path, version, memo)
    hashed_ns = time.time_ns()  # a rewrite during the read must leave the record racy
    sha1 = (_cloud_digest_for_file_state(resolved, version) if should_stop is None else
            file_digest(resolved, algorithm="sha1", chunk_bytes=_CHUNK, should_stop=should_stop))
    identity = {"size_bytes": state["size_bytes"], "content_sha1": sha1}
    entry = {**state, "content_sha1": sha1, "hashed_ns": hashed_ns}
    return _PreparedCloudIdentity(identity, path, version, memo, entry)


def cloud_identity(path: str | Path, *, memo_dir: str | Path | None = None, write_memo: bool = True,
                   should_stop=None) -> dict:
    """Return the cloud's size and SHA-1, reusing a valid memo when available."""
    prepared = prepare_cloud_identity(path, memo_dir=memo_dir, should_stop=should_stop)
    if should_stop is not None and should_stop():
        raise InterruptedError("reading the cloud identity was stopped")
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
