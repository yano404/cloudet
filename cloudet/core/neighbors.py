"""Find nearby scan points and separate layers along a camera ray."""

from __future__ import annotations

import numpy as np


__all__ = [
    "VoxelHashGrid",
    "voxel_downsample_indices",
    "display_indices",
    "display_xyz",
    "resolve_display_backend",
    "depth_layers_along_ray",
]


from cloudet.core.point_display import (
    display_indices,
    display_xyz,
    resolve_display_backend,
    voxel_downsample_indices,
)

_INDEX_CHUNK = 1_000_000  # Rows per pass when constructing the cell index.
_MAX_QUERY_CELLS = 8_000  # Above this threshold, read the bounding box in slabs.


def _as_xyz(points: np.ndarray) -> np.ndarray:
    """Validate ``(N, 3)`` without promoting the whole cloud to float64.

    Survey clouds are often float32; copying 300M+ points to float64 roughly
    doubles RAM and is the usual cause of pick-time memory spikes.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if points.dtype.kind not in "f":
        points = np.asarray(points, dtype=np.float64)
    return points


def _compact_ids(n_points: int, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Use int32 indices when N fits, to cut RAM/disk of the spatial index."""
    if n_points <= np.iinfo(np.int32).max:
        return tuple(np.asarray(a, dtype=np.int32) for a in arrays)
    return tuple(np.asarray(a, dtype=np.int64) for a in arrays)


def _keys_chunked(points: np.ndarray, origin: np.ndarray, cell_size: float):
    """Linear voxel keys without an (N, 3) int64 index (that alone is 8 bytes × 3N)."""
    point_count = len(points)
    inverse_cell_size = 1.0 / float(cell_size)
    last_cell = np.zeros(3, dtype=np.int64)
    for start in range(0, point_count, _INDEX_CHUNK):
        chunk = points[start : start + _INDEX_CHUNK]
        cell_coordinates = np.floor((chunk - origin) * inverse_cell_size).astype(np.int64)
        np.maximum(last_cell, cell_coordinates.max(axis=0), out=last_cell)
    dimensions = last_cell + 1
    keys = np.empty(point_count, dtype=np.int64)
    for start in range(0, point_count, _INDEX_CHUNK):
        chunk = points[start : start + _INDEX_CHUNK]
        cell_coordinates = np.floor((chunk - origin) * inverse_cell_size).astype(np.int64)
        keys[start : start + len(chunk)] = (
            (cell_coordinates[:, 0] * dimensions[1] + cell_coordinates[:, 1]) * dimensions[2] + cell_coordinates[:, 2]
        )
    return keys, dimensions


def _unique_runs(keys: np.ndarray, order: np.ndarray):
    """Cell keys / start offsets from argsort, without copying all keys."""
    point_count = len(order)
    if point_count == 0:
        empty = np.empty(0, dtype=keys.dtype)
        return empty, np.empty(0, dtype=np.int64)
    cell_boundaries = np.empty(point_count, dtype=np.bool_)
    cell_boundaries[0] = True
    for start in range(0, point_count - 1, _INDEX_CHUNK):
        stop = min(start + _INDEX_CHUNK, point_count - 1)
        cell_boundaries[start + 1 : stop + 1] = keys[order[start + 1 : stop + 1]] != keys[order[start:stop]]
    cell_starts = np.flatnonzero(cell_boundaries)
    return keys[order[cell_starts]], cell_starts


def _build_voxel_index(points: np.ndarray, cell_size: float):
    origin = points.min(axis=0)
    keys, dims = _keys_chunked(points, origin, cell_size)
    order = np.argsort(keys, kind="quicksort")
    cell_keys, cell_starts = _unique_runs(keys, order)
    del keys
    order, cell_starts = _compact_ids(len(points), order, cell_starts)
    return origin, dims, cell_keys, cell_starts, order


class VoxelHashGrid:
    """Uniform-grid spatial index for fixed-radius neighbour queries.

    ``cell_size`` should be of the order of the query radius: queries
    scan the 27 (or more) cells overlapping the query ball.
    """

    def __init__(self, points: np.ndarray, cell_size: float):
        points = _as_xyz(points)
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        self.points = points
        self.cell_size = float(cell_size)
        (
            self.origin,
            self.dims,
            self._cell_keys,
            self._cell_starts,
            self._order,
        ) = _build_voxel_index(points, self.cell_size)

    @classmethod
    def from_arrays(
        cls,
        points: np.ndarray,
        *,
        cell_size: float,
        origin: np.ndarray,
        dims: np.ndarray,
        cell_keys: np.ndarray,
        cell_starts: np.ndarray,
        order: np.ndarray,
        validate_range: bool = True,
    ) -> "VoxelHashGrid":
        """Rebuild from arrays produced by [`index_arrays`][cloudet.core.neighbors.VoxelHashGrid.index_arrays] (no re-index).

        ``validate_range`` scans every index; skip it when loading a trusted
        cache so a 60 M-point memmap is not read twice.
        """
        points = _as_xyz(points)
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")
        order = np.asarray(order).reshape(-1)
        if order.dtype.kind not in "iu":
            raise ValueError("order must be integer")
        if len(order) != len(points):
            raise ValueError("order length must match number of points")
        origin = np.asarray(origin, dtype=np.float64).reshape(3)
        dims = np.asarray(dims, dtype=np.int64).reshape(3)
        cell_keys = np.asarray(cell_keys).reshape(-1)
        cell_starts = np.asarray(cell_starts).reshape(-1)
        if len(cell_keys) != len(cell_starts):
            raise ValueError("cell_keys and cell_starts length mismatch")
        if validate_range and order.size:
            if int(order.min()) < 0 or int(order.max()) >= len(points):
                raise ValueError("order contains out-of-range indices")
            if not np.allclose(origin, points.min(axis=0)):
                raise ValueError("cached origin does not match points")
        grid = cls.__new__(cls)
        grid.points = points
        grid.cell_size = float(cell_size)
        grid.origin = origin
        grid.dims = dims
        grid._cell_keys = cell_keys
        grid._cell_starts = cell_starts
        grid._order = order
        return grid

    def index_arrays(self) -> dict:
        """Arrays needed to persist this index (points themselves are omitted)."""
        return {
            "cell_size": float(self.cell_size),
            "origin": np.asarray(self.origin, dtype=np.float64),
            "dims": np.asarray(self.dims, dtype=np.int64),
            "cell_keys": np.asarray(self._cell_keys),
            "cell_starts": np.asarray(self._cell_starts),
            "order": np.asarray(self._order),
        }

    @classmethod
    def cell_size_for_radius(cls, radius_mm: float) -> float:
        """Grid resolution matched to the neighbour query radius."""
        return max(float(radius_mm), 1.0)

    def _radius_indices_slabbed(
        self, center: np.ndarray, radius: float, lower_cell: np.ndarray, upper_cell: np.ndarray
    ) -> np.ndarray:
        """Walk the query AABB in slabs so we never meshgrid huge cell blocks."""
        center = np.asarray(center, dtype=np.float64).reshape(3)
        squared_radius = float(radius) * float(radius)
        span = upper_cell - lower_cell + 1
        axis = int(np.argmax(span))
        parts: list[np.ndarray] = []
        cross_section_cells = float(np.prod(span) / max(int(span[axis]), 1))
        step = max(1, int(_MAX_QUERY_CELLS // max(cross_section_cells, 1.0)))
        for slab_start in range(int(lower_cell[axis]), int(upper_cell[axis]) + 1, step):
            slab_end = min(slab_start + step - 1, int(upper_cell[axis]))
            slab_lower = lower_cell.copy()
            slab_upper = upper_cell.copy()
            slab_lower[axis] = slab_start
            slab_upper[axis] = slab_end
            candidates = self._collect_cell_candidates(slab_lower, slab_upper)
            if len(candidates) == 0:
                continue
            keep = self._within_radius(candidates, center, squared_radius)
            if keep.size:
                parts.append(keep)
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(parts)

    def _within_radius(self, candidates, center, squared_radius):
        """Filter cell candidates against the sphere without changing their order."""
        candidate_points = np.asarray(self.points[candidates], dtype=np.float64)
        squared_distances = np.einsum(
            "ij,ij->i", candidate_points - center, candidate_points - center, optimize=True,
        )
        return candidates[squared_distances <= squared_radius]

    def _collect_cell_candidates(
        self, lower_cell: np.ndarray, upper_cell: np.ndarray
    ) -> np.ndarray:
        axes = [np.arange(lower, upper + 1, dtype=np.int64)
                for lower, upper in zip(lower_cell, upper_cell)]
        cell_x, cell_y, cell_z = np.meshgrid(*axes, indexing="ij")
        keys = ((cell_x * self.dims[1] + cell_y) * self.dims[2] + cell_z).ravel()
        cell_indices = np.searchsorted(self._cell_keys, keys)
        in_range = cell_indices < len(self._cell_keys)
        cell_indices = cell_indices[in_range]
        keys = keys[in_range]
        match = self._cell_keys[cell_indices] == keys
        cell_indices = cell_indices[match]
        if len(cell_indices) == 0:
            return np.empty(0, dtype=np.int64)
        chunks = [
            self._order[self._cell_starts[cell_index] : (
                self._cell_starts[cell_index + 1]
                if cell_index + 1 < len(self._cell_starts)
                else len(self._order)
            )]
            for cell_index in cell_indices
        ]
        return np.concatenate(chunks)

    def radius_indices(self, center, radius: float) -> np.ndarray:
        """Indices of all points within ``radius`` of ``center``."""
        center = np.asarray(center, dtype=np.float64)
        radius = float(radius)
        lower_cell = np.floor((center - radius - self.origin) / self.cell_size).astype(np.int64)
        upper_cell = np.floor((center + radius - self.origin) / self.cell_size).astype(np.int64)
        lower_cell = np.maximum(lower_cell, 0)
        upper_cell = np.minimum(upper_cell, self.dims - 1)
        if np.any(upper_cell < lower_cell):
            return np.empty(0, dtype=np.int64)

        cell_count = int(np.prod(upper_cell - lower_cell + 1))
        if cell_count > _MAX_QUERY_CELLS:
            # Never allocate ``(N, 3)`` against the full survey cloud.
            return self._radius_indices_slabbed(center, radius, lower_cell, upper_cell)

        candidates = self._collect_cell_candidates(lower_cell, upper_cell)
        if len(candidates) == 0:
            return candidates
        return self._within_radius(candidates, center, radius * radius)


def depth_layers_along_ray(
    points: np.ndarray,
    origin,
    direction,
    *,
    cylinder_radius_mm: float = 3.0,
    gap_mm: float | None = None,
    min_gap_mm: float = 8.0,
    min_points: int = 15,
) -> list[dict]:
    """Cluster points near a camera ray into depth layers (front → back).

    Return the frontmost seed, mean depth and point count for each layer.
    With no explicit gap, let the cloud's spacing along the ray set the
    threshold so oblique surfaces do not produce spurious layers.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return []
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0 or not np.isfinite(norm):
        return []
    direction = direction / norm

    relative = points - origin
    depths = relative @ direction
    radial = np.linalg.norm(relative - depths[:, None] * direction, axis=1)
    keep = (depths > 0.0) & (radial <= float(cylinder_radius_mm))
    if not np.any(keep):
        return []

    depths = depths[keep]
    samples = points[keep]
    order = np.argsort(depths)
    depths = depths[order]
    samples = samples[order]

    if gap_mm is None:
        steps = np.diff(depths)
        # The median step describes sampling within a surface; a void between
        # surfaces is an order of magnitude larger and survives the median.
        typical = float(np.median(steps)) if len(steps) else 0.0
        threshold = max(float(min_gap_mm), 10.0 * typical)
    else:
        threshold = float(gap_mm)
    return _depth_layers(depths, samples, threshold, min_points)


def _depth_layers(depths, points, threshold, min_points) -> list[dict]:
    """Summarize each contiguous run of depths separated by a gap."""
    layers: list[dict] = []
    start = 0
    for end in range(1, len(depths) + 1):
        gap = end == len(depths) or (depths[end] - depths[end - 1]) > threshold
        if not gap:
            continue
        layer_depths = depths[start:end]
        seed = points[start]
        start = end
        if len(layer_depths) < int(min_points):
            continue
        layers.append(
            {
                "seed": np.asarray(seed, dtype=np.float64),
                "depth_mm": float(layer_depths.mean()),
                "n_points": int(len(layer_depths)),
            }
        )
    return layers
