"""Group and look up the three integer coordinates of occupied voxels."""

from dataclasses import dataclass
from math import prod

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused


_MIN_CELL = -(1 << 63)
_CELL_LIMIT = 1 << 63
_MIN_PACKED_BIN = np.iinfo(np.int32).min
_MAX_PACKED_BIN = np.iinfo(np.int32).max
_BIN_WORD_BITS = np.iinfo(np.int32).bits
_EXACT_FLOAT_INTEGER = 1 << 53
_DENSE_SURFACE_INDEX_BYTES = 8 << 20  # Memory budget for an occupied-bin lookup table.
VOXEL_RULE_ID = "floor_xyz_division_v1"


class VoxelCoordinatesOutOfRange(CalculationRefused):
    """A point's cell cannot be represented as three signed 64-bit integers."""


def floor_voxel_coordinates(points, cell_mm: float, *, origin=None, backend=np):
    """Quantize coordinates before narrowing them to integer cell indices."""
    return _floor_grid_coordinates(points, cell_mm, 3, origin=origin, backend=backend)


def _floor_grid_coordinates(points, cell_mm, axes, *, origin=None, backend=np):
    if not np.isfinite(cell_mm) or cell_mm <= 0:
        raise CalculationRefused("Voxel size must be finite and positive.")
    points = backend.asarray(points)
    if points.ndim != 2 or points.shape[1] != axes:
        raise CalculationRefused(f"Expected {axes} coordinates per point on the grid.")
    with np.errstate(over="ignore", invalid="ignore"):
        if origin is None:
            cells = points / cell_mm
        else:
            cells = backend.asarray(points, dtype=backend.float64) - origin
            cells /= cell_mm
        return backend.floor(cells, out=cells)


def voxel_coordinates(points, cell_mm: float, *, origin=None, backend=np):
    """Return the coordinates of the cell containing each point, without wrapping."""
    return _integer_grid_coordinates(points, cell_mm, 3, origin=origin, backend=backend)


def _integer_grid_coordinates(points, cell_mm, axes, *, origin=None, backend=np):
    cells = _floor_grid_coordinates(points, cell_mm, axes, origin=origin, backend=backend)
    if cells.size and not (_MIN_CELL <= cells.min() and cells.max() < _CELL_LIMIT):
        raise VoxelCoordinatesOutOfRange("A point is outside the supported voxel coordinate range.")
    return cells.astype(backend.int64)


def surface_bin_coordinates(uv, bin_mm: float) -> np.ndarray:
    """Return signed U and V bin coordinates for points in the surface frame."""
    return _integer_grid_coordinates(uv, bin_mm, 2)


def floor_surface_coordinates(uv, bin_mm: float) -> np.ndarray:
    """Find surface bins before choosing a representable grid for display."""
    return _floor_grid_coordinates(uv, bin_mm, 2)


def packed_voxel_strides(dimensions) -> tuple[int, int, int] | None:
    """Return linear strides only when every key in this box fits in an int64."""
    widths = tuple(map(int, dimensions))
    if min(widths) < 1 or prod(widths) >= _CELL_LIMIT:
        return None
    return widths[1] * widths[2], widths[2], 1


def pack_voxel_coordinates(xyz, strides, lower=None):
    """Encode XYZ cell arrays known to be inside a checked box."""
    x, y, z = xyz
    if lower is not None:
        x, y, z = x - lower[0], y - lower[1], z - lower[2]
    return x * strides[0] + y * strides[1] + z


def _signed_cell_coordinates(coordinates, axes=3):
    coordinates = np.asarray(coordinates)
    if coordinates.ndim != 2 or coordinates.shape[1] != axes or (coordinates.size and coordinates.dtype.kind not in "iu"):
        raise CalculationRefused(f"Expected {axes} integer coordinates per cell.")
    if coordinates.dtype.kind == "u" and np.any(coordinates >= _CELL_LIMIT):
        raise CalculationRefused("A voxel is outside the supported coordinate range.")
    return coordinates.astype(np.int64, copy=False)


def _ordered_tuple_keys(coordinates):
    """Use big-endian words and flip the sign bit to preserve signed tuple order."""
    ordered = coordinates.view(np.uint64) ^ np.uint64(_CELL_LIMIT)
    word_bytes = np.dtype(np.int64).itemsize * coordinates.shape[1]
    return np.ascontiguousarray(ordered, dtype=">u8").view(f"V{word_bytes}").reshape(-1)


def _matching_rows(sorted_keys, keys):
    positions = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return np.where(sorted_keys[positions] == keys, positions, -1)


@dataclass(frozen=True)
class _CellEncoding:
    lower: np.ndarray
    upper: np.ndarray
    strides: tuple[int, int, int] | None

    @classmethod
    def for_coordinates(cls, coordinates):
        if not len(coordinates):
            empty = np.zeros(3, dtype=np.int64)
            return cls(empty, empty, (1, 1, 1))
        lower, upper = coordinates.min(axis=0), coordinates.max(axis=0)
        widths = [int(end) - int(start) + 1 for start, end in zip(lower, upper)]
        return cls(lower, upper, packed_voxel_strides(widths))

    def encode(self, coordinates):
        """Encode coordinates already known to be inside the reference box."""
        if self.strides is None:
            return _ordered_tuple_keys(coordinates)
        return pack_voxel_coordinates(coordinates.T, self.strides, self.lower)


@dataclass(frozen=True)
class VoxelIndex:
    """A searchable set of occupied cells, ordered by integer XYZ coordinates."""

    coordinates: np.ndarray
    _keys: np.ndarray
    _encoding: _CellEncoding

    def __len__(self):
        return len(self.coordinates)

    def _match(self, keys):
        return _matching_rows(self._keys, keys)

    def locate(self, coordinates: np.ndarray) -> np.ndarray:
        """Return the index row for each query coordinate, or −1 outside the set."""
        coordinates = _signed_cell_coordinates(coordinates)
        matches = np.full(len(coordinates), -1, dtype=np.intp)
        if len(self):
            inside = np.all((coordinates >= self._encoding.lower) & (coordinates <= self._encoding.upper), axis=1)
            matches[inside] = self._match(self._encoding.encode(coordinates[inside]))
        return matches

    def adjacent(self, offset, rows=None) -> np.ndarray:
        """Look up immediate neighbours of occupied cells without crossing the box limits."""
        coordinates = self.coordinates if rows is None else self.coordinates[rows]
        matches = np.full(len(coordinates), -1, dtype=np.intp)
        inside = np.ones(len(coordinates), dtype=bool)
        for axis, step in enumerate(offset):
            if step < 0:
                inside &= coordinates[:, axis] > self._encoding.lower[axis]
            elif step > 0:
                inside &= coordinates[:, axis] < self._encoding.upper[axis]
        if not inside.any():
            return matches
        if self._encoding.strides is None:
            keys = self._encoding.encode(coordinates[inside] + offset)
        else:
            jump = sum(int(step) * stride for step, stride in zip(offset, self._encoding.strides))
            keys = self._keys[inside if rows is None else rows[inside]] + jump
        matches[inside] = self._match(keys)
        return matches


@dataclass(frozen=True)
class VoxelGroups:
    """Occupied cells, a representative row per cell, and each input row's cell."""

    index: VoxelIndex
    first_rows: np.ndarray
    membership: np.ndarray


def group_voxels(coordinates: np.ndarray) -> VoxelGroups:
    """Group equal voxel coordinates without merging any distinct three-tuples."""
    coordinates = _signed_cell_coordinates(coordinates)
    encoding = _CellEncoding.for_coordinates(coordinates)
    keys, first, membership = np.unique(encoding.encode(coordinates), return_index=True, return_inverse=True)
    return VoxelGroups(VoxelIndex(coordinates[first], keys, encoding), first, membership)


def _bins_fit_in_signed_words(coordinates):
    return not coordinates.size or (_MIN_PACKED_BIN <= coordinates.min() and coordinates.max() <= _MAX_PACKED_BIN)


def _packed_bin_keys(coordinates):
    u = (coordinates[:, 0] - _MIN_PACKED_BIN).view(np.uint64)
    u <<= _BIN_WORD_BITS
    u |= (coordinates[:, 1] - _MIN_PACKED_BIN).view(np.uint64)
    return u


def group_surface_bins(coordinates):
    """Return distinct U/V bins in signed lexicographic order and each point's bin row."""
    coordinates = _signed_cell_coordinates(coordinates, 2)
    encode = _packed_bin_keys if _bins_fit_in_signed_words(coordinates) else _ordered_tuple_keys
    _, first, membership = np.unique(encode(coordinates), return_index=True, return_inverse=True)
    return coordinates[first], membership


class SurfaceBinIndex:
    """Look up occupied bins of a surface without changing their caller's order."""

    def __init__(self, bins_i, bins_j):
        coordinates = _signed_cell_coordinates(np.column_stack((bins_i, bins_j)), 2)
        self._count = len(coordinates)
        if not self._count:
            return
        self._lower = coordinates.min(axis=0)
        self._upper = coordinates.max(axis=0)
        self._exact_bounds = (int(self._lower.min()) >= -_EXACT_FLOAT_INTEGER
                              and int(self._upper.max()) <= _EXACT_FLOAT_INTEGER)
        widths = tuple(int(end) - int(start) + 1 for start, end in zip(self._lower, self._upper))
        self._dense = None
        if prod(widths) * np.dtype(np.intp).itemsize <= _DENSE_SURFACE_INDEX_BYTES:
            self._dense = np.full(widths, -1, dtype=np.intp)
            indices = coordinates - self._lower
            self._dense[indices[:, 0], indices[:, 1]] = np.arange(self._count)
        else:
            self._encode = _packed_bin_keys if _bins_fit_in_signed_words(coordinates) else _ordered_tuple_keys
            # Keep the last input position of a bin, as in the dense assignment.
            self._keys, reverse_rows = np.unique(self._encode(coordinates)[::-1], return_index=True)
            self._rows = self._count - 1 - reverse_rows

    def positions(self, uv, bin_mm: float) -> np.ndarray:
        """Return original bin rows or −1 for samples outside the indexed bins."""
        matches = np.full(len(uv), -1, dtype=np.intp)
        if not self._count:
            return matches
        floored = floor_surface_coordinates(uv, bin_mm)
        u, v = floored.T
        low_u, low_v = self._lower
        high_u, high_v = self._upper
        inside = (u >= low_u) & (u <= high_u) & (v >= low_v) & (v <= high_v)
        if self._dense is not None and self._exact_bounds:
            matches[inside] = self._dense[u[inside].astype(np.int64) - low_u, v[inside].astype(np.int64) - low_v]
            return matches
        candidate_rows = np.flatnonzero(inside & (u < _CELL_LIMIT) & (v < _CELL_LIMIT))
        cells = floored[candidate_rows].astype(np.int64)
        # Comparing a float with a very large integer bound can round that bound outward.
        if self._dense is not None:
            inside = np.all((cells >= self._lower) & (cells <= self._upper), axis=1)
            offsets = cells[inside] - self._lower
            matches[candidate_rows[inside]] = self._dense[offsets[:, 0], offsets[:, 1]]
        else:
            if self._encode is _packed_bin_keys:
                inside = np.all((cells >= _MIN_PACKED_BIN) & (cells <= _MAX_PACKED_BIN), axis=1)
                candidate_rows, cells = candidate_rows[inside], cells[inside]
            hits = _matching_rows(self._keys, self._encode(cells))
            matches[candidate_rows] = np.where(hits >= 0, self._rows[hits], -1)
        return matches
