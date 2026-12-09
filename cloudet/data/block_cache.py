"""A scan's source points split once into blocks of space, so a pick reads only the blocks around it.

``<root>/scans/<scan>/cache/blocks/``::

    blocks.json              the header (written last: a cache without it does not exist)
    xyz.<token>.npy          float64 (N, 3): original exported coordinates (mm)
    index.<token>.npy        int32 / int64 (N,): each point's vertex number in the source cloud

Blocks are cubes of ``block_mm`` (250 mm) on a grid with its origin at 0 of the cloud's own (exported)
frame; the header records the origin, the size and, per block, its key, first row and number of
points. The points of a block are contiguous, in vertex order. Earlier caches
store float32 relative to the block corner and support the approximate reader.

The cache belongs to one cloud: the header records its identity (size and SHA-1 of the whole file,
:func:`cloudet.data.cloud_identity.cloud_identity`, with its 2 s rule); another cloud (rewritten,
replaced) makes it stale, and it is built again. Writing is safe on exFAT: the data files are written
under new names, the header is written to a temporary file and renamed over the old one, and only then
are the old data files removed. Reading needs no lock: a header names its own data files.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.files import FileLock
from cloudet.data.constants import BLOCK_MM
from cloudet.data.files import publish_generation
from cloudet.data.formats import cache_document, load_cache

__all__ = ["BLOCK_MM", "Blocks", "blocks_dir", "build_blocks", "has_source_blocks", "load_blocks"]

VERSION = 2
HEADER = "blocks.json"
_OFF = 1 << 20  # block indices are offset by this (21 bits each in a key)


def _key(ijk: np.ndarray) -> np.ndarray:
    q = np.asarray(ijk, dtype=np.int64) + _OFF
    return (q[..., 0] << 42) | (q[..., 1] << 21) | q[..., 2]


def _unkey(key: np.ndarray) -> np.ndarray:
    key = np.asarray(key, dtype=np.int64)
    m = (1 << 21) - 1
    return np.stack([(key >> 42) & m, (key >> 21) & m, key & m], axis=-1) - _OFF


def blocks_dir(root: str | Path, scan_id: str) -> Path:
    return scan_cache_dir(root, scan_id) / "blocks"


def _identity(root: str | Path, scan_id: str, path: Path, *, write_memo: bool = True, should_stop=None) -> dict:
    from cloudet.data.cloud_identity import cloud_identity

    return cloud_identity(path, memo_dir=blocks_dir(root, scan_id).parent, write_memo=write_memo,
                          should_stop=should_stop)


@dataclass
class Blocks:
    """One scan's block cache (memory-mapped)."""

    directory: Path
    block_mm: float
    origin: np.ndarray
    keys: np.ndarray  # sorted
    starts: np.ndarray
    counts: np.ndarray
    xyz: np.ndarray  # memmap (N, 3)
    index: np.ndarray  # memmap (N,)
    exact: bool = False
    source_crops: bool = False

    @property
    def n_points(self) -> int:
        return int(len(self.index))

    def corner(self, pos) -> np.ndarray:
        """Return the lower corners of the indicated blocks."""
        return self.origin + _unkey(self.keys[pos]) * self.block_mm

    def positions(self, lo, hi) -> np.ndarray:
        """The positions (in ``keys``) of the blocks meeting the box [lo, hi] (the cloud's frame), sorted."""
        lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        b = self.block_mm
        i0 = np.floor((lo - self.origin) / b).astype(np.int64)
        i1 = np.floor((hi - self.origin) / b).astype(np.int64)
        if not len(self.keys) or np.any(i1 < i0):
            return np.zeros(0, dtype=np.int64)
        grid = np.stack(np.meshgrid(*[np.arange(a, c + 1) for a, c in zip(i0, i1)], indexing="ij"), axis=-1)
        want = _key(grid.reshape(-1, 3))
        pos = np.clip(np.searchsorted(self.keys, want), 0, len(self.keys) - 1)
        return np.sort(pos[self.keys[pos] == want])

    def read_positions(self, pos, offset) -> tuple[np.ndarray, np.ndarray]:
        """Every point of the blocks at ``pos``: (xyz float32 relative to ``offset``, vertex numbers)."""
        offset = np.asarray(offset, dtype=np.float64)
        pos = np.asarray(pos, dtype=np.int64)
        n = int(self.counts[pos].sum())
        out = np.empty((n, 3), dtype=np.float32)
        idx = np.empty(n, dtype=self.index.dtype)
        at = 0
        for p in pos:
            a, c = int(self.starts[p]), int(self.counts[p])
            corner = self.corner(p)
            local = self.xyz[a:a + c]
            if self.exact:
                local = (local - corner).astype(np.float32)
            out[at:at + c] = np.asarray(local, dtype=np.float64) + (corner - offset)
            idx[at:at + c] = self.index[a:a + c]
            at += c
        return out, idx

    def source_points(self, positions, keep, offset, *, chunk, interior=()):
        """Filter nearby original vertices and return the selected rows in acquisition order."""
        if not self.exact:
            raise ValueError("exact source points need an updated block cache")
        points, indices = [], []
        interior = set(interior)
        for position in positions:
            start = int(self.starts[position])
            stop = start + int(self.counts[position])
            for begin in range(start, stop, chunk):
                end = min(begin + chunk, stop)
                vertices = self.xyz[begin:end]
                rows = self.index[begin:end]
                if position not in interior:
                    selected = keep(vertices)
                    if not selected.any():
                        continue
                    vertices, rows = vertices[selected], rows[selected]
                points.append((vertices - offset).astype(np.float32))
                indices.append(rows)
        if not indices:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=self.index.dtype)
        if len(indices) == 1:
            return points[0], np.asarray(indices[0])
        if sum(map(len, indices)) == self.n_points:
            ordered = np.empty((self.n_points, 3), dtype=np.float32)
            for rows, vertices in zip(indices, points):
                ordered[rows] = vertices
            return ordered, np.arange(self.n_points, dtype=self.index.dtype)
        rows = np.concatenate(indices)
        xyz = np.concatenate(points)
        order = np.argsort(rows, kind="stable")
        return xyz[order], rows[order]

    def read(self, lo, hi, offset) -> tuple[np.ndarray, np.ndarray]:
        """Every point of the blocks meeting the box [lo, hi] (the cloud's frame): (xyz float32
        relative to ``offset``, vertex numbers)."""
        return self.read_positions(self.positions(lo, hi), offset)


def _load_header(path):
    try:
        return load_cache(path, "scan_blocks", VERSION)
    except ValueError:
        return load_cache(path, "scan_blocks", 1)


def has_source_blocks(root: str | Path, scan_id: str, *, exact: bool = True) -> bool:
    """Look for block files without opening or hashing the point cloud."""
    directory = blocks_dir(root, scan_id)
    try:
        header = _load_header(directory / HEADER)
        versions = (VERSION,) if exact else (1, VERSION)
        return header.get("version") in versions and all(
            (directory / header["files"][kind]).is_file() for kind in ("xyz", "index")
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def load_blocks(root: str | Path, scan_id: str, path: str | Path, *, write_memo: bool = False,
                exact: bool = False) -> Blocks | None:
    """The scan's block cache when it exists and was made from the cloud at ``path`` as it is now;
    else None. Without a header nothing is read or hashed (no file is written); with
    ``write_memo=False`` nothing is written at all (the hash memo is only read).
    With ``exact=True`` only caches preserving the original coordinates are accepted."""
    d = blocks_dir(root, scan_id)
    head = d / HEADER
    if not head.is_file():
        return None
    try:
        doc = _load_header(head)
        version = int(doc.get("version", 0))
        if version not in (1, VERSION) or (exact and version != VERSION):
            return None
        if doc.get("source") != _identity(root, scan_id, Path(path), write_memo=write_memo):
            return None
        xyz = np.load(d / doc["files"]["xyz"], mmap_mode="r")
        index = np.load(d / doc["files"]["index"], mmap_mode="r")
        n = int(doc["n_points"])
        if xyz.shape != (n, 3) or index.shape != (n,) or xyz.dtype != (np.float64 if version == VERSION else np.float32):
            return None
        return Blocks(d, float(doc["block_mm"]), np.asarray(doc["origin"], dtype=np.float64),
                      np.asarray(doc["keys"], dtype=np.int64), np.asarray(doc["starts"], dtype=np.int64),
                      np.asarray(doc["counts"], dtype=np.int64), xyz, index, exact=version == VERSION,
                      source_crops=version == VERSION and doc.get("source_crops", True))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _sweep(d: Path) -> None:
    """Remove everything in the cache folder its header does not name: data and temporary files of
    earlier, stopped or crashed builds (there is one build at a time; the OS's ._ files are not ours)."""
    from cloudet.data.osfiles import list_dir

    keep = {HEADER}
    try:
        doc = _load_header(d / HEADER)
        keep |= set(doc.get("files", {}).values())
    except (OSError, ValueError, AttributeError):
        pass
    for f in list_dir(d):
        if f.is_file() and f.name not in keep and (f.name.endswith(".writing") or f.name.endswith(".npy")):
            try:
                f.unlink()
            except OSError:
                pass


class Stopped(Exception):
    """The build was asked to stop."""


def build_blocks(root: str | Path, scan_id: str, path: str | Path, *, block_mm: float = BLOCK_MM,
                 chunk: int = 4_000_000, should_stop=None) -> Blocks | None:
    """Split the cloud at ``path`` into blocks and write the cache (two passes over the file: count,
    then place). Returns the cache, or None when ``should_stop()`` said so (nothing is left behind)."""
    folder = blocks_dir(root, scan_id)
    folder.mkdir(parents=True, exist_ok=True)
    lock = FileLock(folder / ".building.lock")
    if not lock.acquire(wait=False):
        return None
    try:
        return _build_blocks(root, scan_id, Path(path), block_mm=block_mm, chunk=chunk, should_stop=should_stop)
    finally:
        lock.release()


def _build_blocks(root, scan_id, path, *, block_mm, chunk, should_stop):
    from cloudet.core.plyio import iter_ply_xyz, read_ply_count

    path = Path(path)
    d = blocks_dir(root, scan_id)
    d.mkdir(parents=True, exist_ok=True)
    _sweep(d)  # what a crashed build left
    stop = should_stop or (lambda: False)
    try:
        identity = _identity(root, scan_id, path, should_stop=stop)  # before reading: a change during the build makes it stale
    except InterruptedError:
        return None
    previous = load_blocks(root, scan_id, path)
    # Previously built caches keep the rounding their crop consumers already used.
    source_crops = previous is None or previous.source_crops
    origin = np.zeros(3)

    def keys_of(xyz):
        return _key(np.floor((xyz - origin) / block_mm).astype(np.int64))

    # pass 1: the points per block
    parts_k, parts_c = [], []
    for _s0, xyz in iter_ply_xyz(path, chunk=chunk):
        if stop():
            return None
        k, c = np.unique(keys_of(xyz), return_counts=True)
        parts_k.append(k)
        parts_c.append(c)
    allk = np.concatenate(parts_k) if parts_k else np.zeros(0, dtype=np.int64)
    keys, inv = np.unique(allk, return_inverse=True)
    counts = np.bincount(inv, weights=np.concatenate(parts_c) if parts_c else None, minlength=len(keys)).astype(np.int64)
    starts = np.r_[0, np.cumsum(counts)[:-1]].astype(np.int64)
    n = int(counts.sum())
    if n != read_ply_count(path):
        raise ValueError(f"{path}: counted {n} points, the header says {read_ply_count(path)}")
    token = secrets.token_hex(6)
    names = {"xyz": f"xyz.{token}.npy", "index": f"index.{token}.npy"}
    tmp = {k: d / f"{v}.{os.getpid()}.{threading.get_ident()}.writing" for k, v in names.items()}
    try:
        xyz_out = np.lib.format.open_memmap(tmp["xyz"], mode="w+", dtype=np.float64, shape=(n, 3))
        idx_out = np.lib.format.open_memmap(tmp["index"], mode="w+", dtype=np.int32 if n < 2**31 else np.int64,
                                            shape=(n,))
        cursor = starts.copy()
        # pass 2: each chunk's points into their blocks (in vertex order within a block)
        for s0, xyz in iter_ply_xyz(path, chunk=chunk):
            if stop():
                raise Stopped
            k = keys_of(xyz)
            order = np.argsort(k, kind="stable")
            ks = k[order]
            cut = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            ends = np.r_[cut[1:], len(ks)]
            pos = np.searchsorted(keys, ks[cut])
            for a, e, p in zip(cut, ends, pos):
                rows = order[a:e]
                at = int(cursor[p])
                xyz_out[at:at + len(rows)] = xyz[rows]
                idx_out[at:at + len(rows)] = s0 + rows
                cursor[p] += len(rows)
        xyz_out.flush()
        idx_out.flush()
        del xyz_out, idx_out
        if not np.array_equal(cursor, starts + counts):
            raise ValueError(f"{path}: the second pass did not place every point (the file changed?)")
        doc = {"version": VERSION, "block_mm": float(block_mm), "origin": origin.tolist(), "n_points": n,
               "source": identity, "files": names, "keys": keys.tolist(), "starts": starts.tolist(),
               "counts": counts.tolist(), "source_crops": source_crops}
        head_tmp = d / f"{HEADER}.{os.getpid()}.{threading.get_ident()}.writing"
        tmp["header"] = head_tmp
        head_tmp.write_text(json.dumps(cache_document("scan_blocks", VERSION, doc)), encoding="utf-8")
        publish_generation(((tmp[k], d / v) for k, v in names.items()), index=(head_tmp, d / HEADER))
    except Stopped:
        _sweep(d)
        return None
    except BaseException:
        _sweep(d)  # data renamed before a failed header write: not named by any header
        raise
    finally:
        for t in tmp.values():
            if t.exists():
                try:
                    t.unlink()
                except OSError:
                    pass
    _sweep(d)  # the data files of earlier headers
    return load_blocks(root, scan_id, path)
