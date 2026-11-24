"""Which cloud file a cache was made from, wherever the project lives.

Caches (display points, pick index, thinned clouds and ICP edges) record the
cloud they were made from. Recording its absolute path and modification time
made every cache stale as soon as the project and its clouds were moved or
copied (another disk, another machine), although the cloud is the same.

A cloud is identified by its size and the SHA-1 of three samples of its bytes
(the first, middle and last MiB): moving or copying it keeps them, rewriting
it changes them (a PLY written again differs in its header or its data). It
costs reading 3 MiB, whatever the file's size.

Records written before (``source_path`` / ``cloud`` with ``mtime_ns``) still
match a file that has not moved or changed since, so caches made in place
are not rebuilt.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["SAMPLE_BYTES", "cloud_identity", "legacy_record_matches"]

SAMPLE_BYTES = 1 << 20


def cloud_identity(path: str | Path) -> dict:
    """``{"size_bytes", "sample_sha1"}`` of the cloud file ``path``."""
    path = Path(path).expanduser()
    size = path.stat().st_size
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for start in sorted({0, max(0, size // 2 - SAMPLE_BYTES // 2), max(0, size - SAMPLE_BYTES)}):
            f.seek(start)
            h.update(f.read(SAMPLE_BYTES))
    return {"size_bytes": int(size), "sample_sha1": h.hexdigest()}


def legacy_record_matches(record: dict, path: str | Path, *, path_key: str, size_key: str) -> bool:
    """Whether an older record (absolute path, size, mtime_ns) names ``path`` as it is now."""
    try:
        p = Path(path).expanduser().resolve()
        st = p.stat()
        return (str(record.get(path_key)) == str(p) and int(record.get(size_key, -1)) == int(st.st_size)
                and int(record.get("mtime_ns", -1)) == int(st.st_mtime_ns))
    except (OSError, TypeError, ValueError):
        return False
