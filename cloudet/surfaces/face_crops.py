"""Read and cache scan points around a selected face."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
import numpy as np
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plyio import read_ply_xyz_in_box
from cloudet.surfaces.constants import (
    CROP_CHUNK_POINTS,
    GAP_CUBE_MM as CUBE_MM,
    MAX_BLOCK_CROP_POINTS,
    MAX_CACHED_POINTS,
    PICK_SLAB_MM,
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
    points: np.ndarray  # float32, the cloud's own (exported) frame, relative to ``offset``
    index: np.ndarray  # their vertex numbers in the source cloud (the acquisition order)
    source: _CropSource | None = None
    T: np.ndarray | None = None  # the transform the cube was placed with
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mm, exported frame
    via: str = "file"  # "blocks": read from the block cache; "file": through the source cloud

    def exported(self) -> np.ndarray:
        """The points in the cloud's own frame (float64)."""
        exported_points = self.points.astype(np.float64)
        exported_points += self.offset
        return exported_points

    def registered(self, T: np.ndarray) -> np.ndarray:
        """Return the scan points in the registered frame for the given pose."""
        registered_points = self.exported() @ T[:3, :3].T
        registered_points += T[:3, 3]
        return registered_points

    def holds(self, x) -> bool:
        """Whether a pick at x keeps its face well inside: within the cube's central half."""
        return bool(np.all(np.abs(np.asarray(x, dtype=np.float64) - self.centre) <= self.cube_mm / 4.0))

    def covers(self, lo, hi) -> bool:
        """Whether the box [lo, hi] (registered frame) lies inside the cube."""
        half = self.cube_mm / 2.0
        return bool(np.all(np.asarray(lo) >= self.centre - half) and np.all(np.asarray(hi) <= self.centre + half))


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


def _exact_cube(blocks, cube):
    extent = cube.exported_extent()
    lower = np.nextafter(cube.exported_centre - extent, -np.inf)
    upper = np.nextafter(cube.exported_centre + extent, np.inf)
    positions = blocks.positions(lower, upper)
    block_half = blocks.block_mm / 2.0
    exported_centres = blocks.corner(positions) + block_half
    centres = exported_centres @ cube.rotation.T + cube.translation
    block_extent = np.abs(cube.rotation) @ np.full(3, block_half)
    # Only skip the point test when even the farthest block corner is strictly inside.
    rounding = np.spacing(max(np.max(np.abs(cube.centre)), cube.half)) * 8
    covered = np.all(np.abs(centres - cube.centre) + block_extent < cube.half - rounding, axis=1)
    covered &= np.all(np.abs(exported_centres - cube.exported_centre) + block_half < cube.exported_radius, axis=1)
    return blocks.source_points(positions, cube.contains_exported, cube.offset, chunk=CROP_CHUNK_POINTS,
                                interior=positions[covered])


def read_crop(path: str | Path, scan: str, T: np.ndarray, centre, cube_mm: float = CUBE_MM, *, blocks=None,
              exact_blocks: bool = False) -> Crop:
    """A scan's source points in the cube about ``centre`` (registered frame): from the scan's block
    cache (``blocks``: only the blocks meeting the cube) or through the whole file in chunks. Kept as
    float32 relative to the cube's centre in the cloud's frame (0.06 µm at 1 m)."""

    source = _identity(path)
    transform = np.asarray(T, dtype=np.float64)
    cube = _PlacedCropCube.from_placement(transform, centre, cube_mm)

    if blocks is not None and exact_blocks:
        relative_points, vertex_indices = _exact_cube(blocks, cube)
        via = "blocks"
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
        relative_points, vertex_indices, via = block_points[keep], vertex_indices[keep], "blocks"
    else:
        exported_points, vertex_indices = read_ply_xyz_in_box(source.path, cube.contains_exported)
        relative_points, via = (exported_points - cube.offset).astype(np.float32), "file"
    _require_same_source(source, _identity(path))
    vertex_indices = np.asarray(vertex_indices)
    index_type = np.int32 if len(vertex_indices) and vertex_indices.max() < 2**31 else np.int64
    return Crop(
        scan, cube.centre, float(cube_mm), relative_points, vertex_indices.astype(index_type),
        source, transform.copy(), cube.offset, via,
    )


def read_slab(path: str | Path, scan: str, transform: np.ndarray, slab: FaceSlab, *,
              block_read: SlabBlockRead | None = None) -> Crop:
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
    exact_blocks = block_read is not None and block_read.exact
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
        along_u, along_v, height = ((np.asarray(relative_points, dtype=np.float32) - relative_origin) @ exported_basis).T
        return (
            (np.abs(height) <= band_mm)
            & (along_u >= u_bounds[0]) & (along_u <= u_bounds[1])
            & (along_v >= v_bounds[0]) & (along_v <= v_bounds[1])
        )

    if blocks is not None:
        exported_corners = untransform_rows(transform, corners)  # the cloud's frame
        # The slab test rounds the relative coordinates and does three float32 products.
        pad = 8 * np.finfo(np.float32).eps * np.max(np.abs(exported_corners - offset)) if exact_blocks else 0
        block_positions = blocks.positions(exported_corners.min(axis=0) - pad, exported_corners.max(axis=0) + pad)
        if len(block_positions):
            half = blocks.block_mm / 2.0
            centre = blocks.corner(block_positions) + half
            reach = half * np.abs(exported_normal).sum() + band_mm + pad
            block_positions = block_positions[np.abs((centre - exported_origin) @ exported_normal) <= reach]
    if sample_step is not None:
        vertices, sampled_indices = blocks.sample_points(block_positions, sample_step)
        keep = inside(vertices - offset)
        points, vertex_indices, offset, via = vertices[keep], sampled_indices[keep], np.zeros(3), "blocks"
    elif blocks is not None and exact_blocks:
        points, vertex_indices = blocks.source_points(
            block_positions, lambda xyz: inside(xyz - offset), offset, chunk=CROP_CHUNK_POINTS,
        )
        via = "blocks"
    elif blocks is not None:
        relative_points, vertex_indices = blocks.read_positions(block_positions, offset)
        keep = np.zeros(len(relative_points), dtype=bool)
        for start in range(0, len(relative_points), CROP_CHUNK_POINTS):
            keep[start:start + CROP_CHUNK_POINTS] = inside(relative_points[start:start + CROP_CHUNK_POINTS])
        points, vertex_indices, via = relative_points[keep], np.asarray(vertex_indices[keep]), "blocks"
    else:
        xyz, vertex_indices = read_ply_xyz_in_box(source.path, lambda xyz: inside(xyz - offset))
        points, vertex_indices, via = (xyz - offset).astype(np.float32), np.asarray(vertex_indices), "file"
    _require_same_source(source, _identity(path))
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    return Crop(
        scan, (lower + upper) / 2.0, float(np.max(upper - lower)), points, vertex_indices.astype(np.int64),
        source, transform.copy(), offset, via,
    )


def read_face_slab(path: str | Path, scan: str, T: np.ndarray, face, blocks, *, band_mm: float = BAND_MM) -> Crop:
    """From a scan's block cache, only its points that may be on the face: in the blocks the face's plane
    passes through, within ±(band + 0.5 mm) of P and over the range's box (widened by a bin). What
    :func:`band_points` takes from them is what it takes from a whole crop."""
    bin_mm = face.bin_mm
    span_u = (face.bins_i.min() * bin_mm - bin_mm, (face.bins_i.max() + 1) * bin_mm + bin_mm)
    span_v = (face.bins_j.min() * bin_mm - bin_mm, (face.bins_j.max() + 1) * bin_mm + bin_mm)
    slab = FaceSlab(face.origin, face.n, (face.u, face.v), (span_u, span_v), band_mm + 0.5)
    return read_slab(path, scan, T, slab, block_read=SlabBlockRead(blocks))


def prepare_pick_slab(root, scan, transform, face, seed, *, cube_mm=CUBE_MM, band_mm=PICK_SLAB_MM, cache):
    """Resolve the immutable scan inputs before the worker reads its slab."""
    path = cache.crop_source(root, scan)
    source = _identity(path)
    blocks = cache.blocks_for(root, scan, path)
    exact = cache._uses_source_crops(blocks)
    relative = np.asarray(seed, dtype=np.float64) - face.origin
    centre_u, centre_v = float(relative @ face.u), float(relative @ face.v)
    half = cube_mm / 2.0
    span_u = centre_u - half, centre_u + half
    span_v = centre_v - half, centre_v + half
    geometry = FaceSlab(face.origin, face.n, (face.u, face.v), (span_u, span_v), band_mm)
    block_read = None if blocks is None else SlabBlockRead(blocks, exact=exact)

    def slab():
        crop = read_slab(path, scan, transform, geometry, block_read=block_read)
        _require_same_source(source, crop.source)
        return crop

    return slab


class CropCache:
    """Crops of the scans' source clouds around picks. A crop is reused only when it was read from the
    same file version with the same transform, and its cube holds what is asked: a pick's
    central half (S) or a face's whole box (another scan). The crops the current computation uses
    (since :meth:`begin`) are never dropped; others go oldest first when all together hold more than
    ``max_points``. For exact reads the block crop limit also applies during a computation.
    It reads existing blocks unless the caller supplies a block preparation function.
    Not thread-safe: one reader at a time."""

    def __init__(self, max_points: int = MAX_CACHED_POINTS, *, use_blocks: bool = True,
                 max_block_points: int = MAX_BLOCK_CROP_POINTS, exact_blocks: bool = False, prepare_blocks=None,
                 cancelled=None, read_blocks=load_blocks, cloud_paths=None):
        self.max_points = int(max_points)
        self.max_block_points = int(max_block_points)
        self.use_blocks = bool(use_blocks)  # read through each scan's block cache when it has a valid one
        self.exact_blocks = exact_blocks
        self._mapped_blocks = {}
        self._prepare_blocks = prepare_blocks
        self._read_blocks = read_blocks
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

    def _uses_source_crops(self, blocks):
        return blocks is not None and self.exact_blocks and blocks.uses_source_crops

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
                    and np.allclose(cached_crop.T, transform, atol=1e-12, rtol=0)
                    and (cached_crop.covers(*need) if need is not None
                         else cached_crop.cube_mm >= cube_mm and cached_crop.holds(x))):
                self._crops.move_to_end(key)
                self._in_use.add(key)
                return cached_crop
        blocks = self.blocks_for(root, scan, path)
        exact = self._uses_source_crops(blocks)
        if need is not None:  # the box (with blocks: only it, they are cheap to read again; else a cube to reuse)
            lower, upper = (np.asarray(v, dtype=np.float64) for v in need)
            span = float(np.max(upper - lower)) + 10.0
            narrow = blocks is not None and not exact
            centre, size = (lower + upper) / 2.0, (span if narrow else max(cube_mm, span))
        else:
            centre, size = np.asarray(x, dtype=np.float64), cube_mm
        self.require_active_point_request()
        crop = read_crop(path, scan, transform, centre, size, blocks=blocks, exact_blocks=exact)
        _require_same_source(source, crop.source)
        self.require_active_point_request()
        if exact and len(crop.points) > self.max_block_points:
            return crop
        key = _CropKey(scan, source, tuple(np.round(crop.centre, 3)), size, transform.tobytes())
        self._crops[key] = crop
        self._in_use.add(key)
        self._evict()
        return crop

    def _evict(self) -> None:
        """Keep recent crops within their point budgets, retaining in-use approximate crops."""
        def total(via=None):
            return sum(len(crop.points) for crop in self._crops.values() if via is None or crop.via == via)

        # Exact readers keep their own working crop while the reusable copies are bounded.
        for oldest in [key for key, crop in self._crops.items() if crop.via == "blocks"
                    and (self.exact_blocks or key not in self._in_use)]:
            if total("blocks") <= self.max_block_points:
                break
            del self._crops[oldest]
        for oldest in [key for key in self._crops if key not in self._in_use]:
            if total() <= self.max_points:
                break
            del self._crops[oldest]

    def get_face(self, root: str | Path, scan: str, T: np.ndarray, face, cube_mm: float = CUBE_MM, *,
                 band_mm: float = BAND_MM) -> Crop:
        """Another scan's points for a face: from its block cache, the face's slab only (read each
        time: cheap, and not held); without one, the crop holding the face's whole box (:meth:`get`)."""
        path = self.crop_source(root, scan)
        source = _identity(path)
        blocks = self.blocks_for(root, scan, path)
        if blocks is None or self._uses_source_crops(blocks):
            return self.get(root, scan, T, cube_mm=cube_mm, need=face.box(band_mm))
        self.require_active_point_request()
        crop = read_face_slab(path, scan, T, face, blocks, band_mm=band_mm)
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
        return int(sum(crop.points.nbytes + crop.index.nbytes for crop in self._crops.values()))

    def clear(self) -> None:
        """Release cached crops and mapped blocks."""
        self._crops.clear()
        self._mapped_blocks.clear()
        self._in_use = set()
