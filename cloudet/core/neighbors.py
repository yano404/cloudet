"""Find nearby scan points and separate layers along a camera ray."""

from __future__ import annotations

from math import prod

import numpy as np


__all__ = [
    "VoxelHashGrid",
    "voxel_downsample_indices",
    "display_indices",
    "display_xyz",
    "resolve_display_backend",
    "points_along_ray",
    "depth_layers_along_ray",
]


from cloudet.core.point_display import (
    display_indices,
    display_xyz,
    resolve_display_backend,
    voxel_downsample_indices,
)
from cloudet.core.point_distances import points_within_radius
from cloudet.core.se3 import transform_rows
from cloudet.core.voxel_index import (
    VoxelCoordinatesOutOfRange, floor_voxel_coordinates, pack_voxel_coordinates, packed_voxel_strides,
    voxel_coordinates,
)

_INDEX_CHUNK = 1_000_000  # Rows per pass when constructing the cell index.
_MAX_QUERY_CELLS = 8_000  # Above this threshold, read the bounding box in slabs.
_RAY_CHUNK = 32_768  # Bound the temporary placed points and perpendicular components.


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
    if not point_count:
        return np.empty(0, dtype=np.int64), np.ones(3, dtype=np.int64)
    try:
        last_cell = voxel_coordinates(points.max(axis=0)[None, :], cell_size, origin=origin)[0]
    except VoxelCoordinatesOutOfRange:
        return None, None
    dimensions = tuple(int(coordinate) + 1 for coordinate in last_cell)
    strides = packed_voxel_strides(dimensions)
    if strides is None:
        return None, None
    keys = np.empty(point_count, dtype=np.int64)
    for start in range(0, point_count, _INDEX_CHUNK):
        chunk = points[start : start + _INDEX_CHUNK]
        # The extrema certify the representable range before any chunk is cast.
        cells = floor_voxel_coordinates(chunk, cell_size, origin=origin).astype(np.int64)
        keys[start : start + len(chunk)] = pack_voxel_coordinates(cells.T, strides)
    return keys, np.asarray(dimensions, dtype=np.int64)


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
    origin = np.asarray(points.min(axis=0), dtype=np.float64) if len(points) else np.zeros(3)
    keys, dims = _keys_chunked(points, origin, cell_size)
    if keys is None:
        return origin, None, None, None, None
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
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        self.points = points
        self.cell_size = float(cell_size)
        (
            self.origin,
            self.dims,
            self._cell_keys,
            self._cell_starts,
            self._order,
        ) = _build_voxel_index(points, self.cell_size)
        self._strides = None if self.dims is None else packed_voxel_strides(self.dims)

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
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        order = np.asarray(order).reshape(-1)
        if order.dtype.kind not in "iu":
            raise ValueError("order must be integer")
        if len(order) != len(points):
            raise ValueError("order length must match number of points")
        origin = np.asarray(origin, dtype=np.float64).reshape(3)
        dims = np.asarray(dims).reshape(3)
        strides = packed_voxel_strides(dims) if dims.dtype.kind in "iu" else None
        if strides is None:
            raise ValueError("cached dimensions cannot be represented by the voxel index")
        dims = dims.astype(np.int64, copy=False)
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
        grid._strides = strides
        return grid

    @property
    def cacheable(self) -> bool:
        """Whether there is a packed index to save separately from the points."""
        return self._strides is not None

    def index_arrays(self) -> dict | None:
        """Return the persistable index arrays when the voxel box fits."""
        if not self.cacheable:
            return None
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
        span = upper_cell - lower_cell + 1
        axis = int(np.argmax(span))
        parts: list[np.ndarray] = []
        cross_section_cells = prod(int(width) for index, width in enumerate(span) if index != axis)
        if cross_section_cells > _MAX_QUERY_CELLS:
            return self._radius_indices_direct(center, radius)
        step = _MAX_QUERY_CELLS // cross_section_cells
        for slab_start in range(int(lower_cell[axis]), int(upper_cell[axis]) + 1, step):
            slab_end = min(slab_start + step - 1, int(upper_cell[axis]))
            slab_lower = lower_cell.copy()
            slab_upper = upper_cell.copy()
            slab_lower[axis] = slab_start
            slab_upper[axis] = slab_end
            candidates = self._collect_cell_candidates(slab_lower, slab_upper)
            if len(candidates) == 0:
                continue
            keep = points_within_radius(self.points, center, radius, candidates)
            if keep.size:
                parts.append(keep)
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(parts)

    def _radius_indices_direct(self, center, radius):
        """Test occupied points in bounded chunks when enumerating cells is unsuitable."""
        return points_within_radius(self.points, center, radius, self._order)

    def _collect_cell_candidates(
        self, lower_cell: np.ndarray, upper_cell: np.ndarray
    ) -> np.ndarray:
        axes = [np.arange(lower, upper + 1, dtype=np.int64)
                for lower, upper in zip(lower_cell, upper_cell)]
        cell_x, cell_y, cell_z = np.meshgrid(*axes, indexing="ij")
        keys = pack_voxel_coordinates((cell_x, cell_y, cell_z), self._strides).ravel()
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
        center = np.asarray(center, dtype=np.float64).reshape(3)
        radius = float(radius)
        if radius < 0 or not len(self.points):
            return np.empty(0, dtype=np.int64)
        if not np.isfinite(radius) or not np.isfinite(center).all():
            raise ValueError("Query centre and radius must be finite")
        if not self.cacheable:
            return self._radius_indices_direct(center, radius)
        # Round the candidate bounds outward. Only the distance test decides membership.
        with np.errstate(over="ignore"):
            reach = np.nextafter(radius, np.inf)
            corners = np.stack([np.nextafter(center - reach, -np.inf), np.nextafter(center + reach, np.inf)])
        lower, upper = floor_voxel_coordinates(corners, self.cell_size, origin=self.origin)
        if np.any(lower >= (1 << 63)) or np.any(upper < 0):
            return np.empty(0, dtype=np.int64)
        lower_cell = np.maximum(lower, 0).astype(np.int64)
        upper_cell = self.dims - 1
        representable = upper < (1 << 63)
        upper_cell[representable] = np.minimum(upper_cell[representable], upper[representable].astype(np.int64))
        if np.any(upper_cell < lower_cell):
            return np.empty(0, dtype=np.int64)

        cell_count = prod(map(int, upper_cell - lower_cell + 1))
        if cell_count > max(_MAX_QUERY_CELLS, 4 * len(self.points)):
            return self._radius_indices_direct(center, radius)
        if cell_count > _MAX_QUERY_CELLS:
            # Never allocate ``(N, 3)`` against the full survey cloud.
            return self._radius_indices_slabbed(center, radius, lower_cell, upper_cell)

        candidates = self._collect_cell_candidates(lower_cell, upper_cell)
        if len(candidates) == 0:
            return candidates
        return points_within_radius(self.points, center, radius, candidates)


def points_along_ray(points, origin, direction, radius, *, placement=None):
    """Return world points inside the forward ray cylinder and their depths."""
    points = np.asarray(points)
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(direction))
    if norm == 0.0 or not np.isfinite(norm) or not len(points):
        return np.empty((0, 3)), np.empty(0)
    direction = direction / norm
    samples, depths = [], []
    for start in range(0, len(points), _RAY_CHUNK):
        batch = np.asarray(points[start:start + _RAY_CHUNK], dtype=np.float64)
        if placement is not None:
            batch = transform_rows(placement, batch)
        perpendicular = batch - origin
        depth = perpendicular @ direction
        for axis in range(3):
            perpendicular[:, axis] -= depth * direction[axis]
        radial = np.sqrt(np.einsum("ij,ij->i", perpendicular, perpendicular))
        keep = (depth > 0.) & (radial <= radius)
        if keep.any():
            samples.append(batch[keep])
            depths.append(depth[keep])
    if not samples:
        return np.empty((0, 3)), np.empty(0)
    if len(samples) == 1:
        return samples[0], depths[0]
    return np.concatenate(samples), np.concatenate(depths)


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
    samples, depths = points_along_ray(points, origin, direction, float(cylinder_radius_mm))
    if not len(samples):
        return []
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
