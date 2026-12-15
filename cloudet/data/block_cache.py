"""A scan's source points split once into blocks of space, so a pick reads only the blocks around it.

``<root>/scans/<scan>/cache/blocks/``::

    blocks.json              the header (written last: a cache without it does not exist)
    xyz.<token>.npy          float64 (N, 3): original exported coordinates (mm)
    index.<token>.npy        int32 / int64 (N,): each point's vertex number in the source cloud

Blocks are cubes of ``block_mm`` (250 mm) in the cloud's own (exported) frame. The grid uses zero
as its origin when the cell numbers fit and can shift by whole cells for distant coordinates.
The header records the origin, size, and each block's key, first row and number of points.
The points of a block are contiguous, in vertex order. Earlier caches
store float32 relative to the block corner and support the approximate reader.

The cache belongs to one cloud: the header records its identity (size and SHA-1 of the whole file,
:func:`cloudet.data.cloud_identity.cloud_identity`, with its 2 s rule); another cloud (rewritten,
replaced) makes it stale, and it is built again. Writing is safe on exFAT: the data files are written
under new names, the header is written to a temporary file and renamed over the old one, and only then
are the old data files removed. Reading needs no lock: a header names its own data files.
"""

from __future__ import annotations

import errno
import json
import os
import secrets
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from math import prod
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryFile

import numpy as np

from cloudet.core import plyio
from cloudet.data.block_keys import (
    block_grid_origin, block_query_limits, pack_block_cells, saved_block_range_is_valid, unpack_block_cells,
)
from cloudet.data.cache_paths import scan_cache_dir
from cloudet.data.cloud_identity import cloud_identity, memoized_cloud_identity, prepare_cloud_identity
from cloudet.data.constants import BLOCK_MM
from cloudet.data.files import FileLock, FileVersion, project_writer, publish_generation
from cloudet.data.formats import cache_document, load_cache
from cloudet.data.osfiles import list_dir

__all__ = ["BLOCK_MM", "Blocks", "blocks_dir", "build_blocks", "has_source_blocks", "load_blocks",
           "prepare_source_blocks"]

VERSION = 2
HEADER = "blocks.json"


def blocks_dir(root: str | Path, scan_id: str) -> Path:
    """Locate the regenerable spatial index for a scan."""
    return scan_cache_dir(root, scan_id) / "blocks"


def _identity(root: str | Path, scan_id: str, path: Path, *, write_memo: bool = True, should_stop=None) -> dict:
    return cloud_identity(path, memo_dir=blocks_dir(root, scan_id).parent, write_memo=write_memo,
                          should_stop=should_stop)


class _BlockCoordinates(Enum):
    RELATIVE = "relative to each block"
    SOURCE_WITH_ROUNDED_CROPS = "source with rounded crop boundaries"
    SOURCE = "source"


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
    coordinates: _BlockCoordinates

    @property
    def has_source_coordinates(self) -> bool:
        """Whether the arrays retain the original coordinates."""
        return self.coordinates is not _BlockCoordinates.RELATIVE

    @property
    def uses_source_crops(self) -> bool:
        """Whether Review admits points by their original coordinates."""
        return self.coordinates is _BlockCoordinates.SOURCE

    @property
    def n_points(self) -> int:
        """Count the original vertices represented in the cache."""
        return int(len(self.index))

    def corner(self, pos) -> np.ndarray:
        """Return the lower corners of the indicated blocks."""
        return self.origin + unpack_block_cells(self.keys[pos]) * self.block_mm

    def positions(self, lo, hi) -> np.ndarray:
        """Find the sorted block positions that meet a box in exported coordinates."""
        limits = block_query_limits(lo, hi, self.origin, self.block_mm)
        if not len(self.keys) or limits is None:
            return np.zeros(0, dtype=np.int64)
        first, last = limits
        if prod(int(length) for length in last - first + 1) > len(self.keys):
            cells = unpack_block_cells(self.keys)
            return np.flatnonzero(np.all((cells >= first) & (cells <= last), axis=1))
        ranges = [np.arange(start, end + 1) for start, end in zip(first, last)]
        grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1)
        requested = pack_block_cells(grid.reshape(-1, 3))
        positions = np.clip(np.searchsorted(self.keys, requested), 0, len(self.keys) - 1)
        return np.sort(positions[self.keys[positions] == requested])

    def read_positions(self, pos, offset) -> tuple[np.ndarray, np.ndarray]:
        """Read block points as float32 offsets with their original vertex numbers."""
        offset = np.asarray(offset, dtype=np.float64)
        positions = np.asarray(pos, dtype=np.int64)
        point_count = int(self.counts[positions].sum())
        points = np.empty((point_count, 3), dtype=np.float32)
        vertex_numbers = np.empty(point_count, dtype=self.index.dtype)
        written = 0
        for position in positions:
            start, count = int(self.starts[position]), int(self.counts[position])
            corner = self.corner(position)
            source = slice(start, start + count)
            destination = slice(written, written + count)
            local = self.xyz[source]
            if self.has_source_coordinates:
                local = (local - corner).astype(np.float32)
            np.add(local, corner - offset, out=points[destination], dtype=np.float64)
            vertex_numbers[destination] = self.index[source]
            written += count
        return points, vertex_numbers

    def source_points(self, positions, keep, offset, *, chunk, interior=()):
        """Filter nearby original vertices and return the selected rows in acquisition order."""
        if not self.has_source_coordinates:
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

    def sample_points(self, positions, step):
        """Take regularly spaced source rows from the blocks in a spatial query."""
        starts = self.starts[positions]
        stops = starts + self.counts[positions]
        phase = step // 2
        rows = [np.arange(start + (phase - start) % step, stop, step) for start, stop in zip(starts, stops)]
        selected = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        return self.xyz[selected], self.index[selected]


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
                exact: bool = False, hash_source: bool = True) -> Blocks | None:
    """The scan's block cache when it exists and was made from the cloud at ``path`` as it is now;
    else None. Without a header nothing is read or hashed (no file is written); with
    ``write_memo=False`` nothing is written at all (the hash memo is only read).
    Older indices are usable only if the original coordinates fit their recorded grid.
    With ``exact=True`` only caches preserving the original coordinates are accepted. With
    ``hash_source=False`` an existing, still-current memo is required."""
    cache_folder = blocks_dir(root, scan_id)
    head = cache_folder / HEADER
    if not head.is_file():
        return None
    try:
        header = _load_header(head)
        version = int(header.get("version", 0))
        if version not in (1, VERSION) or (exact and version != VERSION):
            return None
        identity = (_identity(root, scan_id, Path(path), write_memo=write_memo) if hash_source
                    else memoized_cloud_identity(path, memo_dir=cache_folder.parent))
        if identity is None or header.get("source") != identity:
            return None
        xyz_path = cache_folder / header["files"]["xyz"]
        xyz = np.load(xyz_path, mmap_mode="r")
        index = np.load(cache_folder / header["files"]["index"], mmap_mode="r")
        point_count = int(header["n_points"])
        if xyz.shape != (point_count, 3) or index.shape != (point_count,) or xyz.dtype != (np.float64 if version == VERSION else np.float32):
            return None
        origin = np.asarray(header["origin"], dtype=np.float64)
        block_mm = float(header["block_mm"])
        if origin.shape != (3,) or not np.all(np.isfinite(origin)) or not np.isfinite(block_mm) or block_mm <= 0:
            return None
        if version != VERSION or header.get("verified_cell_range") is not True:
            source_ply = version != VERSION
            checked_path = Path(path) if source_ply else xyz_path
            checked_version = FileVersion.at_path(checked_path)
            if checked_version is None or not saved_block_range_is_valid(
                checked_path, checked_version, tuple(origin), block_mm, source_ply=source_ply,
            ):
                return None
        if version != VERSION:
            coordinates = _BlockCoordinates.RELATIVE
        elif header.get("source_crops", True):
            coordinates = _BlockCoordinates.SOURCE
        else:
            coordinates = _BlockCoordinates.SOURCE_WITH_ROUNDED_CROPS
        return Blocks(cache_folder, block_mm, origin,
                      np.asarray(header["keys"], dtype=np.int64), np.asarray(header["starts"], dtype=np.int64),
                      np.asarray(header["counts"], dtype=np.int64), xyz, index, coordinates)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _sweep(cache_folder: Path) -> None:
    """Remove everything in the cache folder its header does not name: data and temporary files of
    earlier, stopped or crashed builds (there is one build at a time; the OS's ._ files are not ours)."""
    keep = {HEADER}
    try:
        header = _load_header(cache_folder / HEADER)
        keep |= set(header.get("files", {}).values())
    except (OSError, ValueError, AttributeError):
        pass
    for f in list_dir(cache_folder):
        if f.is_file() and f.name not in keep and (f.name.endswith(".writing") or f.name.endswith(".npy")):
            try:
                f.unlink()
            except OSError:
                pass


class Stopped(Exception):
    """The build was asked to stop."""


# Reserve room in the capacity estimate for the array headers and filesystem bookkeeping.
_BLOCK_METADATA_BYTES = 64 << 10


def _index_dtype(n_points):
    return np.dtype(np.int32 if n_points < 2**31 else np.int64)


def _check_capacity(folder, n_points, retain_source):
    vector_bytes = 3 * np.dtype(np.float64).itemsize
    bytes_per_point = vector_bytes * (1 + retain_source) + _index_dtype(n_points).itemsize
    required = n_points * bytes_per_point + _BLOCK_METADATA_BYTES
    destination = next(path for path in (folder, *folder.parents) if path.is_dir())
    free = disk_usage(destination).free
    if free < required:
        raise OSError(errno.ENOSPC, f"not enough free space for blocks ({required:,} bytes needed, {free:,} free)")


def build_blocks(root: str | Path, scan_id: str, path: str | Path, *, block_mm: float = BLOCK_MM,
                 chunk: int = 4_000_000, should_stop=None, reuse_source_read: bool = False) -> Blocks | None:
    """Build under a scan lock and take the project lock only to publish the generation."""
    if not np.isfinite(block_mm) or block_mm <= 0:
        raise ValueError("the block size must be finite and positive")
    folder = blocks_dir(root, scan_id)
    path = Path(path)
    n_points = plyio.read_ply_count(path)
    _check_capacity(folder, n_points, reuse_source_read)
    lock = FileLock(folder / ".building.lock")
    if not lock.acquire(wait=False):
        return None
    try:
        spool = TemporaryFile(dir=folder) if reuse_source_read else nullcontext(None)
        with spool as source_copy:
            return _build_blocks(root, scan_id, path, n_points, block_mm, chunk, should_stop, source_copy)
    finally:
        lock.release()


def prepare_source_blocks(root, scan_id, path, *, hash_source=True, cancelled=None):
    """Prepare original point blocks, raising on cancellation instead of reporting a cache miss."""
    stop = cancelled or (lambda: False)
    if not stop():
        blocks = load_blocks(root, scan_id, path, exact=True, hash_source=hash_source)
        if blocks is None:
            blocks = build_blocks(root, scan_id, path, should_stop=stop, reuse_source_read=True)
        if not stop():
            return blocks
    raise InterruptedError("Preparing scan points was stopped")


def _build_blocks(root, scan_id, path, n_points, block_mm, chunk, should_stop, source_copy):
    folder = blocks_dir(root, scan_id)
    _sweep(folder)
    stop = should_stop or (lambda: False)
    origin = np.zeros(3)

    def keys_of(xyz):
        return pack_block_cells(np.floor((xyz - origin) / block_mm))

    def source():
        nonlocal origin
        for first_vertex, xyz in plyio.iter_ply_xyz(path, chunk=chunk):
            if stop():
                raise Stopped
            if first_vertex == 0:
                origin = block_grid_origin(xyz, block_mm)
            if source_copy is not None:
                xyz.tofile(source_copy)
            yield xyz

    def placement_chunks():
        if source_copy is None:
            yield from plyio.iter_ply_xyz(path, chunk=chunk)
        elif n_points:
            source_copy.flush()
            replay = np.memmap(source_copy, mode="r", dtype=np.float64, shape=(n_points, 3))
            for start in range(0, n_points, chunk):
                yield start, replay[start:start + chunk]

    try:
        prepared = prepare_cloud_identity(path, memo_dir=folder.parent, should_stop=stop)
        previous = load_blocks(root, scan_id, path)
        source_crops = previous is None or previous.uses_source_crops
        rows = _count_blocks(source(), keys_of, stop)
        counted_points = int(rows.counts.sum())
        if counted_points != n_points:
            raise ValueError(f"{path}: counted {counted_points} points, the header says {n_points}")
        header = {"version": VERSION, "block_mm": float(block_mm), "origin": origin.tolist(), "n_points": n_points,
                  "source": prepared.identity, "source_crops": source_crops, "verified_cell_range": True}
        _stage_blocks(root, folder, placement_chunks(), keys_of, rows, stop, header, prepared)
    except (InterruptedError, Stopped):
        return None
    return load_blocks(root, scan_id, path)


@dataclass(frozen=True)
class _BlockRows:
    """Locate each sorted spatial key's contiguous run of point rows."""

    keys: np.ndarray
    starts: np.ndarray
    counts: np.ndarray


def _count_blocks(chunks, keys_of, stop):
    summaries = []
    for xyz in chunks:
        if stop():
            raise Stopped
        summaries.append(np.unique(keys_of(xyz), return_counts=True))
    if not summaries:
        empty = np.zeros(0, dtype=np.int64)
        return _BlockRows(empty, empty, empty)
    block_keys, block_counts = zip(*summaries)
    keys, positions = np.unique(np.concatenate(block_keys), return_inverse=True)
    counts = np.bincount(positions, weights=np.concatenate(block_counts), minlength=len(keys)).astype(np.int64)
    starts = np.cumsum(np.r_[0, counts])[:-1]
    return _BlockRows(keys, starts, counts)


def _write_block_points(chunks, keys_of, layout, xyz_out, index_out, stop):
    cursor = layout.starts.copy()
    for start, xyz in chunks:
        if stop():
            raise Stopped
        chunk_keys = keys_of(xyz)
        order = np.argsort(chunk_keys, kind="stable")
        sorted_keys = chunk_keys[order]
        cuts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        ends = np.r_[cuts[1:], len(sorted_keys)]
        positions = np.searchsorted(layout.keys, sorted_keys[cuts])
        for begin, end, position in zip(cuts, ends, positions):
            rows = order[begin:end]
            output_start = int(cursor[position])
            xyz_out.write(output_start, xyz[rows])
            index_out.write(output_start, start + rows)
            cursor[position] += len(rows)
    if not np.array_equal(cursor, layout.starts + layout.counts):
        raise ValueError("the second pass did not place every point (the point file changed?)")


class _ArrayOutput:
    """Write contiguous runs into a private NPY file through ordinary file I/O."""

    def __init__(self, handle, shape, dtype):
        self.handle = handle
        self.dtype = np.dtype(dtype)
        self.row_bytes = self.dtype.itemsize * (shape[1] if len(shape) > 1 else 1)
        np.lib.format.write_array_header_1_0(
            handle, {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": shape})
        self.data_start = handle.tell()

    def write(self, start, rows):
        self.handle.seek(self.data_start + start * self.row_bytes)
        np.asarray(rows, dtype=self.dtype).tofile(self.handle)


def _stage_blocks(root, folder, chunks, keys_of, rows, stop, header, prepared):
    n_points = header["n_points"]
    token = secrets.token_hex(6)
    names = {"xyz": f"xyz.{token}.npy", "index": f"index.{token}.npy"}
    temporary = {key: folder / f"{name}.{os.getpid()}.{threading.get_ident()}.writing" for key, name in names.items()}
    try:
        with temporary["xyz"].open("w+b") as xyz_file, temporary["index"].open("w+b") as index_file:
            xyz_out = _ArrayOutput(xyz_file, (n_points, 3), np.float64)
            index_out = _ArrayOutput(index_file, (n_points,), _index_dtype(n_points))
            _write_block_points(chunks, keys_of, rows, xyz_out, index_out, stop)
            for handle in (xyz_file, index_file):
                handle.flush()
                os.fsync(handle.fileno())
        document = {**header, "files": names, "keys": rows.keys.tolist(), "starts": rows.starts.tolist(),
                    "counts": rows.counts.tolist()}
        header_path = folder / f"{HEADER}.{os.getpid()}.{threading.get_ident()}.writing"
        header_path.write_text(json.dumps(cache_document("scan_blocks", VERSION, document)), encoding="utf-8")
        with project_writer(root, wait=False):
            if stop():
                raise Stopped
            if not prepared.matches_source():
                raise ValueError("the scan changed while its blocks were being prepared")
            publish_generation(((temporary[key], folder / name) for key, name in names.items()),
                               index=(header_path, folder / HEADER))
            prepared.remember()
    finally:
        _sweep(folder)  # keep only the last complete generation
