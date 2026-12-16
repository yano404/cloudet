"""Read and cache scan points around a selected face."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import NamedTuple
import numpy as np
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import read_ply_xyz_in_box
from cloudet.surfaces.constants import (
    CROP_CHUNK_POINTS,
    GAP_CUBE_MM as CUBE_MM,
    MAX_BLOCK_CROP_BYTES,
    MAX_BLOCK_CROP_POINTS,
    MAX_CACHED_CROP_BYTES,
    MAX_CACHED_POINTS,
    PICK_SLAB_MM,
    SOURCE_CROP_CHUNK_POINTS,
)
from cloudet.data.constants import REVIEW_BAND_MM as BAND_MM
from cloudet.data.block_cache import Blocks, load_blocks
from cloudet.data.files import FileVersion
from cloudet.data.scans import scan_cloud_path
from cloudet.core.se3 import untransform_rows


class _CropSource(NamedTuple):
    path: Path
    version: FileVersion


class _CropKey(NamedTuple):
    scan: str
    source: _CropSource
    centre: tuple[float, ...]
    size_mm: float
    placement: bytes


@dataclass(frozen=True)
class FaceSlab:
    """A bounded band with two tangents and a normal in the registered frame."""

    origin: np.ndarray | tuple[float, float, float]
    normal: np.ndarray | tuple[float, float, float]
    axes: np.ndarray | tuple[np.ndarray, np.ndarray]
    spans: tuple[tuple[float, float], tuple[float, float]]
    band_mm: float


@dataclass(frozen=True)
class SlabBlockRead:
    """Read the band from cached blocks, optionally at source precision or a regular sample."""

    blocks: Blocks
    exact: bool = False
    sample_step: int | None = None


@dataclass(frozen=True)
class Crop:
    """A local copy of scan points with their original vertex indices and offset."""

    scan: str
    centre: np.ndarray  # registered frame
    cube_mm: float
    points: np.ndarray  # original float64 coordinates or float32 offsets for approximate readers
    index: np.ndarray  # their vertex numbers in the source cloud (the acquisition order)
    source: _CropSource | None = None
    T: np.ndarray | None = None  # the transform the cube was placed with
    offset: np.ndarray | None = field(default_factory=lambda: np.zeros(3))  # None for original coordinates
    via: str = "file"  # "blocks": read from the block cache; "file": through the source cloud

    def exported(self) -> np.ndarray:
        """The points in the cloud's own frame (float64)."""
        exported_points = self.points.astype(np.float64)
        if self.offset is not None:
            exported_points += self.offset
        return exported_points

    def registered(self, T: np.ndarray) -> np.ndarray:
        """Return the scan points in the registered frame for the given pose."""
        exported_points = self.points if self.offset is None else self.exported()
        registered_points = exported_points @ T[:3, :3].T
        registered_points += T[:3, 3]
        return registered_points

    def holds(self, x) -> bool:
        """Whether a pick at x keeps its face well inside: within the cube's central half."""
        return bool(np.all(np.abs(np.asarray(x, dtype=np.float64) - self.centre) <= self.cube_mm / 4.0))

    def covers(self, lo, hi) -> bool:
        """Whether the box [lo, hi] (registered frame) lies inside the cube."""
        half = self.cube_mm / 2.0
        return bool(np.all(np.asarray(lo) >= self.centre - half) and np.all(np.asarray(hi) <= self.centre + half))

    @property
    def nbytes(self) -> int:
        """Bytes retained for vertices and their original row numbers."""
        return self.points.nbytes + self.index.nbytes


def _identity(path: Path) -> _CropSource:
    resolved = Path(path).resolve(strict=True)
    return _CropSource(resolved, FileVersion.from_stat(resolved.stat()))


def _require_same_source(expected, current):
    if expected != current:
        raise CalculationRefused(f"{expected.path.name}: scan points changed while reading the selected region.")


@dataclass(frozen=True)
class _PlacedCropCube:
    """Locate the same cube in the registered and exported coordinate frames."""

    rotation: np.ndarray
    translation: np.ndarray
    centre: np.ndarray
    exported_centre: np.ndarray
    half: float
    exported_radius: float
    offset: np.ndarray

    @classmethod
    def from_placement(cls, transform, centre, cube_mm):
        """Prepare the cube and its relative coordinate origin for reading."""
        rotation, translation = transform[:3, :3], transform[:3, 3]
        centre = np.asarray(centre, dtype=np.float64)
        half = cube_mm / 2.0
        exported_centre = rotation.T @ (centre - translation)
        return cls(rotation, translation, centre, exported_centre, half, half * np.sqrt(3.0),
                   np.round(exported_centre))

    def exported_extent(self):
        """Return the half-widths of the axis-aligned box surrounding the cube."""
        return np.abs(self.rotation).T @ np.full(3, self.half)

    def contains_exported(self, points):
        """Select the exported points whose placements are within the cube."""
        # A box around the sphere rules out points before the full transform.
        near = np.all(np.abs(points - self.exported_centre) <= self.exported_radius, axis=1)
        if near.any():
            placed = points[near] @ self.rotation.T + self.translation
            near[near] = np.all(np.abs(placed - self.centre) <= self.half, axis=1)
        return near


def _source_crop(source, transform, blocks, corners, keep, check_active, *, slab_plane=None):
    """Use an outward candidate box for blocks, then test each original vertex."""
    def select(vertices):
        if check_active is not None:
            check_active()
        return keep(vertices)

    if blocks is None:
        points, indices = read_ply_xyz_in_box(source.path, select, chunk=SOURCE_CROP_CHUNK_POINTS)
        return points, indices, "file"

    translation = transform[:3, 3]
    exported = np.linalg.solve(transform[:3, :3], (corners - translation).T).T
    scale = max(np.max(np.abs(exported)), np.max(np.abs(corners)), np.max(np.abs(translation)), blocks.block_mm)
    # The inverse box is a candidate filter. Allow for rounding in the short chains of
    # float64 products, additions and subtractions of the rigid placement and region axes.
    pad = 32 * np.spacing(scale)
    lower = np.nextafter(exported.min(axis=0) - pad, -np.inf)
    upper = np.nextafter(exported.max(axis=0) + pad, np.inf)
    positions = blocks.positions(lower, upper)
    if slab_plane is not None and len(positions):
        origin, normal, band = slab_plane
        half = blocks.block_mm / 2.0
        centres = (blocks.corner(positions) + half) @ transform[:3, :3].T + translation
        reach = half * np.abs(transform[:3, :3].T @ normal).sum()
        positions = positions[np.abs((centres - origin) @ normal) <= band + reach + pad]
    points, indices = blocks.source_points(positions, select, chunk=SOURCE_CROP_CHUNK_POINTS)
    return points, indices, "blocks"


def read_crop(path: str | Path, scan: str, T: np.ndarray, centre, cube_mm: float = CUBE_MM, *, blocks=None,
              exact_blocks: bool = False, check_active=None) -> Crop:
    """Read the registered cube, optionally retaining original coordinates from blocks or PLY."""

    source = _identity(path)
    transform = np.asarray(T, dtype=np.float64)
    cube = _PlacedCropCube.from_placement(transform, centre, cube_mm)
    offset = cube.offset

    if exact_blocks:
        corners = cube.centre + np.array(list(product((-cube.half, cube.half), repeat=3)))

        def inside(vertices):
            placed = vertices @ cube.rotation.T
            placed += cube.translation
            placed -= cube.centre
            np.abs(placed, out=placed)
            return np.all(placed <= cube.half, axis=1)

        points, vertex_indices, via = _source_crop(source, transform, blocks, corners, inside, check_active)
        offset = None
    elif blocks is not None:
        exported_extent = cube.exported_extent()
        block_points, vertex_indices = blocks.read(
            cube.exported_centre - exported_extent, cube.exported_centre + exported_extent, cube.offset,
        )
        # the cube test in float32 about the cube's centre (it only decides in or out: 0.1 µm does not matter)
        row_rotation = cube.rotation.T.astype(np.float32)
        centre_from_offset = (cube.exported_centre - cube.offset).astype(np.float32)
        keep = np.zeros(len(block_points), dtype=bool)
        for start in range(0, len(block_points), CROP_CHUNK_POINTS):
            placed = (block_points[start:start + CROP_CHUNK_POINTS] - centre_from_offset) @ row_rotation
            np.abs(placed, out=placed)
            keep[start:start + CROP_CHUNK_POINTS] = placed.max(axis=1) <= cube.half
        points, vertex_indices, via = block_points[keep], vertex_indices[keep], "blocks"
    else:
        exported_points, vertex_indices = read_ply_xyz_in_box(source.path, cube.contains_exported)
        points, via = (exported_points - cube.offset).astype(np.float32), "file"
    _require_same_source(source, _identity(path))
    vertex_indices = np.asarray(vertex_indices)
    index_type = np.int32 if len(vertex_indices) and vertex_indices.max() < 2**31 else np.int64
    return Crop(
        scan, cube.centre, float(cube_mm), points, vertex_indices.astype(index_type, copy=False),
        source, transform.copy(), offset, via,
    )


def read_slab(path: str | Path, scan: str, transform: np.ndarray, slab: FaceSlab, *,
              block_read: SlabBlockRead | None = None, exact: bool = False, check_active=None) -> Crop:
    """Read points in the band from intersecting blocks or directly from the source file."""

    source = _identity(path)
    transform = np.asarray(transform, dtype=np.float64)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    origin, normal, axis_u, axis_v = (
        np.asarray(axis, dtype=np.float64) for axis in (slab.origin, slab.normal, *slab.axes)
    )
    u_bounds, v_bounds = slab.spans
    band_mm = slab.band_mm
    blocks = None if block_read is None else block_read.blocks
    exact = exact or (block_read is not None and block_read.exact)
    sample_step = None if block_read is None else block_read.sample_step
    corners = np.array([
        origin + along_u * axis_u + along_v * axis_v + height * normal
        for along_u in u_bounds for along_v in v_bounds for height in (-band_mm, band_mm)
    ])
    exported_normal, exported_origin = rotation.T @ normal, rotation.T @ (origin - translation)
    exported_u, exported_v = rotation.T @ axis_u, rotation.T @ axis_v
    offset = np.round(exported_origin)
    relative_origin = (exported_origin - offset).astype(np.float32)
    exported_basis = np.c_[exported_u, exported_v, exported_normal].astype(np.float32)

    def inside(relative_points):
        return inside_slab((np.asarray(relative_points, dtype=np.float32) - relative_origin) @ exported_basis)

    def inside_slab(projected):
        along_u, along_v, height = projected.T
        return (
            (np.abs(height) <= band_mm)
            & (along_u >= u_bounds[0]) & (along_u <= u_bounds[1])
            & (along_v >= v_bounds[0]) & (along_v <= v_bounds[1])
        )

    if exact and sample_step is None:
        basis = np.c_[axis_u, axis_v, normal]
        local_corners = np.array(list(product(u_bounds, v_bounds, (-band_mm, band_mm))))
        corners = origin + np.linalg.solve(basis.T, local_corners.T).T

        def inside_source(vertices):
            placed = vertices @ rotation.T
            placed += translation
            placed -= origin
            return inside_slab(placed @ basis)

        points, vertex_indices, via = _source_crop(source, transform, blocks, corners, inside_source, check_active,
                                                   slab_plane=(origin, normal, band_mm))
        offset = None
    elif blocks is not None:
        exported_corners = untransform_rows(transform, corners)  # the cloud's frame
        # Allow for the sampled slab test's float32 products before the approximate test itself.
        pad = 8 * np.finfo(np.float32).eps * np.max(np.abs(exported_corners - offset)) if exact else 0
        block_positions = blocks.positions(exported_corners.min(axis=0) - pad, exported_corners.max(axis=0) + pad)
        if len(block_positions):
            half = blocks.block_mm / 2.0
            centre = blocks.corner(block_positions) + half
            reach = half * np.abs(exported_normal).sum() + band_mm + pad
            block_positions = block_positions[np.abs((centre - exported_origin) @ exported_normal) <= reach]
        if sample_step is not None:
            vertices, sampled_indices = blocks.sample_points(block_positions, sample_step)
            keep = inside(vertices - offset)
            points, vertex_indices, offset = vertices[keep], sampled_indices[keep], np.zeros(3)
        else:
            relative_points, vertex_indices = blocks.read_positions(block_positions, offset)
            keep = np.zeros(len(relative_points), dtype=bool)
            for start in range(0, len(relative_points), CROP_CHUNK_POINTS):
                keep[start:start + CROP_CHUNK_POINTS] = inside(relative_points[start:start + CROP_CHUNK_POINTS])
            points, vertex_indices = relative_points[keep], vertex_indices[keep]
        via = "blocks"
    else:
        xyz, vertex_indices = read_ply_xyz_in_box(source.path, lambda xyz: inside(xyz - offset))
        points, vertex_indices, via = (xyz - offset).astype(np.float32), np.asarray(vertex_indices), "file"
    _require_same_source(source, _identity(path))
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    return Crop(
        scan, (lower + upper) / 2.0, float(np.max(upper - lower)), points, vertex_indices.astype(np.int64, copy=False),
        source, transform.copy(), offset, via,
    )


def read_face_slab(path: str | Path, scan: str, T: np.ndarray, face, blocks, *, band_mm: float = BAND_MM,
                   exact: bool = False, check_active=None) -> Crop:
    """From a scan's block cache, only its points that may be on the face: in the blocks the face's plane
    passes through, within ±(band + 0.5 mm) of P and over the range's box (widened by a bin). What
    :func:`band_points` takes from them is what it takes from a whole crop."""
    bin_mm = face.bin_mm
    span_u = (face.bins_i.min() * bin_mm - bin_mm, (face.bins_i.max() + 1) * bin_mm + bin_mm)
    span_v = (face.bins_j.min() * bin_mm - bin_mm, (face.bins_j.max() + 1) * bin_mm + bin_mm)
    slab = FaceSlab(face.origin, face.n, (face.u, face.v), (span_u, span_v), band_mm + 0.5)
    return read_slab(path, scan, T, slab, block_read=SlabBlockRead(blocks), exact=exact, check_active=check_active)


def prepare_pick_slab(root, scan, transform, face, seed, *, cube_mm=CUBE_MM, band_mm=PICK_SLAB_MM, cache):
    """Resolve the immutable scan inputs before the worker reads its slab."""
    path = cache.crop_source(root, scan)
    source = _identity(path)
    blocks = cache.blocks_for(root, scan, path)
    relative = np.asarray(seed, dtype=np.float64) - face.origin
    centre_u, centre_v = float(relative @ face.u), float(relative @ face.v)
    half = cube_mm / 2.0
    span_u = centre_u - half, centre_u + half
    span_v = centre_v - half, centre_v + half
    geometry = FaceSlab(face.origin, face.n, (face.u, face.v), (span_u, span_v), band_mm)
    block_read = None if blocks is None else SlabBlockRead(blocks)

    def slab():
        crop = read_slab(path, scan, transform, geometry, block_read=block_read, exact=cache.exact_blocks,
                         check_active=cache.require_active_point_request)
        _require_same_source(source, crop.source)
        return crop

    return slab


class CropCache:
    """Crops of the scans' source clouds around picks. A crop is reused only when it was read from the
    same file version with the same transform, and its cube holds what is asked: a pick's
    central half (S) or a face's whole box (another scan). Reusable analysis crops are limited by
    vertex count and bytes, even during a computation. Approximate readers keep in-use crops.
    It reads existing blocks unless the caller supplies a block preparation function.
    Not thread-safe: one reader at a time."""

    def __init__(self, max_points: int = MAX_CACHED_POINTS, *, use_blocks: bool = True,
                 max_block_points: int = MAX_BLOCK_CROP_POINTS, exact_blocks: bool = False, prepare_blocks=None,
                 cancelled=None, read_blocks=None, cloud_paths=None,
                 max_bytes: int = MAX_CACHED_CROP_BYTES, max_block_bytes: int = MAX_BLOCK_CROP_BYTES):
        self.max_points = int(max_points)
        self.max_block_points = int(max_block_points)
        self.max_bytes = int(max_bytes)
        self.max_block_bytes = int(max_block_bytes)
        self.use_blocks = bool(use_blocks)  # read through each scan's block cache when it has a valid one
        self.exact_blocks = exact_blocks
        self._mapped_blocks = {}
        self._prepare_blocks = prepare_blocks
        self._read_blocks = load_blocks if read_blocks is None else read_blocks
        self._cloud_paths = cloud_paths
        self._cancelled = cancelled or (lambda: False)
        self._crops: OrderedDict[_CropKey, Crop] = OrderedDict()
        self._in_use: set[_CropKey] = set()

    def begin(self) -> None:
        """A new computation: nothing is in use yet."""
        self._in_use = set()

    def require_active_point_request(self):
        """Stop the current point request before further reads or fitting."""
        if self._cancelled():
            raise InterruptedError("Review was cancelled")

    def crop_source(self, root, scan):
        """Use the source path captured for the calculation when supplied."""
        return scan_cloud_path(Path(root), scan) if self._cloud_paths is None else self._cloud_paths[scan]

    def blocks_for(self, root, scan, path):
        """Find a scan's cache, reusing its mapped generation within an exact Review."""
        self.require_active_point_request()
        if not self.use_blocks:
            return None
        source = _identity(path)
        key = Path(root), scan
        mapped = self._mapped_blocks.get(key) if self.exact_blocks else None
        if mapped is not None and mapped[0] == source:
            return mapped[1]
        blocks = self._read_blocks(root, scan, source.path)
        if self.exact_blocks and blocks is None and self._prepare_blocks is not None:
            blocks = self._prepare_blocks(root, scan, source.path)
        self.require_active_point_request()
        _require_same_source(source, _identity(path))
        if self.exact_blocks:
            self._mapped_blocks[key] = source, blocks
        return blocks

    def get(self, root: str | Path, scan: str, T: np.ndarray, x=None, cube_mm: float = CUBE_MM, *, need=None) -> Crop:
        """The crop of ``scan`` holding a pick at ``x`` (central half) or the box ``need`` = (lo, hi)."""

        self.require_active_point_request()
        path = self.crop_source(root, scan)
        source = _identity(path)
        transform = np.asarray(T, dtype=np.float64)
        for key, cached_crop in self._crops.items():
            if (cached_crop.scan == scan and cached_crop.source == source and cached_crop.T is not None
                    and (np.array_equal(cached_crop.T, transform) if self.exact_blocks
                         else np.allclose(cached_crop.T, transform, atol=1e-12, rtol=0))
                    and (cached_crop.covers(*need) if need is not None
                         else cached_crop.cube_mm >= cube_mm and cached_crop.holds(x))):
                self._crops.move_to_end(key)
                self._in_use.add(key)
                return cached_crop
        blocks = self.blocks_for(root, scan, path)
        if need is not None:  # the box (with blocks: only it, they are cheap to read again; else a cube to reuse)
            lower, upper = (np.asarray(v, dtype=np.float64) for v in need)
            span = float(np.max(upper - lower)) + 10.0
            narrow = blocks is not None and not self.exact_blocks
            centre, size = (lower + upper) / 2.0, (span if narrow else max(cube_mm, span))
        else:
            centre, size = np.asarray(x, dtype=np.float64), cube_mm
        self.require_active_point_request()
        crop = read_crop(path, scan, transform, centre, size, blocks=blocks, exact_blocks=self.exact_blocks,
                         check_active=self.require_active_point_request)
        _require_same_source(source, crop.source)
        self.require_active_point_request()
        if self.exact_blocks and (
            len(crop.points) > self.max_points or crop.nbytes > self.max_bytes
            or (crop.via == "blocks" and (len(crop.points) > self.max_block_points or crop.nbytes > self.max_block_bytes))
        ):
            return crop
        key = _CropKey(scan, source, tuple(np.round(crop.centre, 3)), size, transform.tobytes())
        self._crops[key] = crop
        self._in_use.add(key)
        self._evict()
        return crop

    def _evict(self) -> None:
        """Keep recent crops within their point budgets, retaining in-use approximate crops."""
        def prune(keys, point_cap, byte_cap):
            points = sum(len(self._crops[key].points) for key in keys)
            used_bytes = sum(self._crops[key].nbytes for key in keys)
            for key in keys:
                if points <= point_cap and (not self.exact_blocks or used_bytes <= byte_cap):
                    break
                if self.exact_blocks or key not in self._in_use:
                    removed = self._crops.pop(key)
                    self._in_use.discard(key)
                    points -= len(removed.points)
                    used_bytes -= removed.nbytes

        prune([key for key, crop in self._crops.items() if crop.via == "blocks"],
              self.max_block_points, self.max_block_bytes)
        prune(list(self._crops), self.max_points, self.max_bytes)

    def get_face(self, root: str | Path, scan: str, T: np.ndarray, face, cube_mm: float = CUBE_MM, *,
                 band_mm: float = BAND_MM) -> Crop:
        """Another scan's points for a face: from its block cache, the face's slab only (read each
        time: cheap, and not held); without one, the crop holding the face's whole box (:meth:`get`)."""
        path = self.crop_source(root, scan)
        source = _identity(path)
        blocks = self.blocks_for(root, scan, path)
        if blocks is None:
            return self.get(root, scan, T, cube_mm=cube_mm, need=face.box(band_mm))
        self.require_active_point_request()
        crop = read_face_slab(path, scan, T, face, blocks, band_mm=band_mm, exact=self.exact_blocks,
                              check_active=self.require_active_point_request)
        _require_same_source(source, crop.source)
        self.require_active_point_request()
        return crop

    def sizes(self) -> dict:
        """Return point counts by scan and approximate centre for diagnostics."""
        return {
            f"{crop.scan}@{np.round(crop.centre).astype(int).tolist()}": int(len(crop.points))
            for crop in self._crops.values()
        }

    def points(self) -> int:
        """Count points retained in reusable crops."""
        return int(sum(len(crop.points) for crop in self._crops.values()))

    def nbytes(self) -> int:
        """Count bytes used by retained coordinates and vertex indices."""
        return int(sum(crop.nbytes for crop in self._crops.values()))

    def clear(self) -> None:
        """Release cached crops and mapped blocks."""
        self._crops.clear()
        self._mapped_blocks.clear()
        self._in_use = set()
