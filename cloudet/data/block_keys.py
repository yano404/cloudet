"""Encode scan block coordinates without letting one axis overflow into another."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from cloudet.core.plyio import iter_ply_xyz
from cloudet.data.files import FileVersion


_AXIS_BITS = 21  # Signed cell indices are biased so packed keys sort by x, y, z.
_CELL_BIAS = 1 << (_AXIS_BITS - 1)
_CELL_MIN = -_CELL_BIAS
_CELL_MAX = _CELL_BIAS - 1
_CELL_MASK = (1 << _AXIS_BITS) - 1
_RANGE_CHUNK = 1_000_000  # Limit the points scanned at a time in older caches.
_CHECKED_VERSIONS = 64  # Reuse range checks for the same file while a project is open.


def _cell_limits(points, origin, block_mm):
    lower = np.floor((points.min(axis=0) - origin) / block_mm)
    upper = np.floor((points.max(axis=0) - origin) / block_mm)
    return lower, upper


def block_grid_origin(first_points, block_mm):
    """Keep the origin when possible, otherwise shift the grid by whole cells."""
    origin = np.zeros(3)
    if not len(first_points):
        return origin
    lower, upper = _cell_limits(first_points, origin, block_mm)
    outside = (lower < _CELL_MIN) | (upper > _CELL_MAX)
    centre = lower + np.floor((upper - lower) / 2.0)
    return np.where(outside, centre * block_mm, origin)


def pack_block_cells(cells: np.ndarray) -> np.ndarray:
    """Encode cell triples only after checking that each axis fits."""
    if cells.size and not (_CELL_MIN <= cells.min() and cells.max() <= _CELL_MAX):
        raise ValueError("the scan points exceed the block grid's coordinate range")
    biased = cells.astype(np.int64, copy=False) + _CELL_BIAS
    return (biased[..., 0] << (2 * _AXIS_BITS)) | (biased[..., 1] << _AXIS_BITS) | biased[..., 2]


def unpack_block_cells(keys: np.ndarray) -> np.ndarray:
    """Recover the signed cell coordinates of these packed keys."""
    keys = np.asarray(keys, dtype=np.int64)
    return np.stack([
        (keys >> (2 * _AXIS_BITS)) & _CELL_MASK, (keys >> _AXIS_BITS) & _CELL_MASK, keys & _CELL_MASK,
    ], axis=-1) - _CELL_BIAS


def block_query_limits(lower, upper, origin, block_mm):
    """Intersect a query with the grid before converting its bounds to integers."""
    first = np.floor((np.asarray(lower, dtype=np.float64) - origin) / block_mm)
    last = np.floor((np.asarray(upper, dtype=np.float64) - origin) / block_mm)
    first = np.maximum(first, _CELL_MIN)
    last = np.minimum(last, _CELL_MAX)
    if not np.all(first <= last):
        return None
    return first.astype(np.int64), last.astype(np.int64)


@lru_cache(maxsize=_CHECKED_VERSIONS)
def saved_block_range_is_valid(path: Path, version: FileVersion, origin: tuple, block_mm: float, *, source_ply: bool):
    """Check the coordinate range of one older cache without writing any files."""
    if source_ply:
        chunks = (points for _, points in iter_ply_xyz(path, chunk=_RANGE_CHUNK))
    else:
        xyz = np.load(path, mmap_mode="r", allow_pickle=False)
        chunks = (xyz[start:start + _RANGE_CHUNK] for start in range(0, len(xyz), _RANGE_CHUNK))
    grid_origin = np.asarray(origin, dtype=np.float64)
    for points in chunks:
        if len(points):
            lower, upper = _cell_limits(points, grid_origin, block_mm)
            if not (np.all(lower >= _CELL_MIN) and np.all(upper <= _CELL_MAX)):
                return False
    return FileVersion.at_path(path) == version
