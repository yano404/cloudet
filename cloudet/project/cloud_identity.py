"""Which cloud file a cache was made from, wherever the project lives.

Caches (display points, pick index, thinned clouds and ICP edges) record the
cloud they were made from. Recording its absolute path and modification time
made every cache stale as soon as the project and its clouds were moved or
copied (another disk, another machine), although the cloud is the same.

A cloud is identified by its size and the SHA-1 of its whole content: moving
or copying it keeps them, any change of a point changes them. Hashing a large
cloud takes seconds, so the hash is remembered beside the caches
(``<memo_dir>/cloud_identity.json``) with the file's resolved path, size and
mtime: it is computed again only when one of them changes (after a move:
once).

A remembered hash made within ``RACY_NS`` of the file's mtime is not trusted (git's "racy git"):
the file may have been rewritten with the same size within the file system's time resolution
(coarse on exFAT), keeping its mtime. Such a record is hashed again until it is older than that.

Records written before (``source_path`` / ``cloud`` with ``mtime_ns``) still
match a file that has not moved or changed since, so caches made in place
are not rebuilt.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from cloudet.project.formats import cache_document, load_cache

__all__ = ["MEMO_FILE", "cloud_identity", "legacy_record_matches"]

MEMO_FILE = "cloud_identity.json"
RACY_NS = 2 * 10**9  # mtime resolution to allow for (exFAT: 2 s)
_CHUNK = 8 << 20


def _content_sha1(path: Path, should_stop=None) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            if should_stop is not None and should_stop():
                raise InterruptedError(f"hashing {path} was stopped")
            h.update(chunk)
    return h.hexdigest()


def _read_memo(memo: Path) -> dict:
    try:
        doc = load_cache(memo, "cloud_identity", 1)
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def cloud_identity(path: str | Path, *, memo_dir: str | Path | None = None, write_memo: bool = True,
                   should_stop=None) -> dict:
    """``{"size_bytes", "content_sha1"}`` of the cloud file ``path``. With ``memo_dir``, the hash
    is taken from (and, with ``write_memo``, written to) its memo while the file's path, size and
    mtime are the same. ``should_stop()`` is asked between chunks of the hash (InterruptedError)."""
    path = Path(path).expanduser()
    resolved = path.resolve()
    st = resolved.stat()
    state = {"path": str(resolved), "size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    memo = None if memo_dir is None else Path(memo_dir) / MEMO_FILE
    if memo is not None:
        entry = _read_memo(memo).get(str(resolved))
        if (isinstance(entry, dict) and all(entry.get(k) == v for k, v in state.items()) and entry.get("content_sha1")
                and int(entry.get("hashed_ns", 0)) - state["mtime_ns"] >= RACY_NS):
            return {"size_bytes": state["size_bytes"], "content_sha1": str(entry["content_sha1"])}
    hashed_ns = time.time_ns()  # before reading: a rewrite during the read leaves the record racy
    sha1 = _content_sha1(resolved, should_stop)
    if memo is not None and write_memo:  # a cache of the hash: failing to write it changes nothing but speed
        try:
            doc = _read_memo(memo)
            doc[str(resolved)] = {**state, "content_sha1": sha1, "hashed_ns": hashed_ns}
            memo.parent.mkdir(parents=True, exist_ok=True)
            tmp = memo.with_name(f"{memo.name}.{os.getpid()}.{threading.get_ident()}.writing")
            tmp.write_text(json.dumps(cache_document("cloud_identity", 1, doc), sort_keys=True), encoding="utf-8")
            tmp.replace(memo)
        except OSError:
            pass
    return {"size_bytes": state["size_bytes"], "content_sha1": sha1}


def legacy_record_matches(record: dict, path: str | Path, *, path_key: str, size_key: str) -> bool:
    """Whether an older record (absolute path, size, mtime_ns) names ``path`` as it is now."""
    try:
        p = Path(path).expanduser().resolve()
        st = p.stat()
        return (str(record.get(path_key)) == str(p) and int(record.get(size_key, -1)) == int(st.st_size)
                and int(record.get("mtime_ns", -1)) == int(st.st_mtime_ns))
    except (OSError, TypeError, ValueError):
        return False
