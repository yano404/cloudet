"""Locate connected scan surfaces with sparse points before reading their full resolution."""

from dataclasses import dataclass, replace
from math import degrees

import numpy as np

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.calculation_errors import CalculationRefused, SurfaceExtractionRefused
from cloudet.core.se3 import transform_rows
from cloudet.data.scans import scan_cloud_path
from cloudet.surfaces.constants import GAP_EDGE_MM, GAP_MAX_CUBE_MM, PICK_SLAB_MM
from cloudet.surfaces.face_crops import read_slab
from cloudet.surfaces.face_sampling import pick_face, scan_region


MAX_SAMPLE_POINTS = 140_000  # Per-scan search sample, independent of display resolution.
SAMPLE_CELL_MM = 12.0  # Sparse connectivity uses larger cells than the full-resolution pick.
MIN_SAMPLE_NEIGHBOURS = 12  # Minimum local support before a full-resolution read.


@dataclass(frozen=True)
class _FaceSlab:
    origin: np.ndarray
    normal: np.ndarray
    axes: np.ndarray
    spans: tuple
    band_mm: float

    def expanded(self, face, seed):
        """Extend only the sides of the band reached by the connected face."""
        lower, upper = np.asarray(self.spans).T
        basis = np.stack((face.u, face.v, face.n))
        tangent = face.uvh @ (basis @ self.axes.T) + (face.origin - self.origin) @ self.axes.T
        centre = (seed - self.origin) @ self.axes.T
        half_extent = GAP_MAX_CUBE_MM / 2
        width = upper - lower
        next_lower = np.where(tangent.min(axis=0) - lower <= GAP_EDGE_MM,
                              np.minimum(lower, np.maximum(centre - half_extent, lower - width)), lower)
        next_upper = np.where(upper - tangent.max(axis=0) <= GAP_EDGE_MM,
                              np.maximum(upper, np.minimum(centre + half_extent, upper + width)), upper)
        spans = tuple(zip(next_lower, next_upper))
        return None if spans == self.spans else replace(self, spans=spans)


class CoarseFaceSearch:
    """Search within the spatial blocks near a face, then refine with original vertices."""

    def __init__(self, root, transforms, detection, crops):
        self.root = root
        self.transforms = transforms
        self.crops = crops
        self.scans = {}
        self.reference_samples = {}
        self.detection = detection
        self.sample_detection = replace(detection, min_neighbor_points=MIN_SAMPLE_NEIGHBOURS,
                                        min_local_inliers=MIN_SAMPLE_NEIGHBOURS // 2,
                                        local_radius_mm=max(SAMPLE_CELL_MM * 2, detection.local_radius_mm),
                                        cell_size_mm=max(SAMPLE_CELL_MM, detection.cell_size_mm),
                                        min_points_per_cell=1)

    def _scan(self, scan):
        if scan not in self.scans:
            try:
                source = scan_cloud_path(self.root, scan)
                blocks = self.crops.blocks_for(self.root, scan, source)
            except FileNotFoundError as error:
                raise SurfaceExtractionRefused("the scan's original points are missing") from error
            except CalculationRefused as error:
                raise SurfaceExtractionRefused(str(error)) from error
            if blocks is None:
                raise SurfaceExtractionRefused("the scan's point blocks are not ready")
            self.scans[scan] = source, blocks, self.transforms[scan]
        return self.scans[scan]

    @staticmethod
    def _sample_step(blocks):
        return max(1, (blocks.n_points + MAX_SAMPLE_POINTS - 1) // MAX_SAMPLE_POINTS)

    def _read_slab(self, scan, slab, *, sample_step=None):
        self.crops.require_active_point_request()
        source, blocks, transform = self._scan(scan)
        return read_slab(source, scan, transform, slab.origin, slab.normal, *slab.axes,
                         *slab.spans, slab.band_mm, blocks, exact_blocks=True, sample_step=sample_step)

    def _photo_footprint(self, scan, seed, band_mm):
        _, blocks, transform = self._scan(scan)
        extent = GAP_MAX_CUBE_MM / 2
        slab = _FaceSlab(seed.centre, seed.normal, seed.axes, ((-extent, extent),) * 2, max(band_mm, PICK_SLAB_MM))
        crop = self._read_slab(scan, slab, sample_step=self._sample_step(blocks))
        points = crop.registered(transform)
        candidate = seed.candidate(scan, points, band_mm)
        if candidate is None:
            return None
        region = pick_face(points, crop.index, candidate.point, candidate.direction, candidate.up,
                           self.sample_detection, scan=scan)
        return region, candidate.point, region.uvh[:, :2], True

    def refine_local_photo(self, scan, seed, band_mm, angle_mrad):
        """Try original points in the photo footprint when sparse search missed it."""
        _, _, transform = self._scan(scan)
        tangent = (seed.points - seed.centre) @ seed.axes.T
        margin = max(SAMPLE_CELL_MM, self.detection.local_radius_mm)
        span = tuple(zip(tangent.min(axis=0) - margin, tangent.max(axis=0) + margin))
        slab = _FaceSlab(seed.centre, seed.normal, seed.axes, span, max(band_mm, PICK_SLAB_MM))
        crop = self._read_slab(scan, slab)
        points = crop.registered(transform)
        candidate = seed.candidate(scan, points, band_mm)
        if candidate is None:
            return None
        return self._grow_photo(seed, (band_mm, angle_mrad), candidate.point, slab, crop)

    def _reference_footprint(self, scan, reference, band_mm, angle_mrad):
        if scan not in self.reference_samples:
            _, blocks, transform = self._scan(scan)
            step = self._sample_step(blocks)
            rows = slice(step // 2, None, step)
            self.reference_samples[scan] = transform_rows(transform, blocks.xyz[rows]), blocks.index[rows]
        points, indices = self.reference_samples[scan]
        region = scan_region(reference, points, indices, reference.seed, self.sample_detection, scan=scan,
                             same_mm=band_mm, same_deg=degrees(angle_mrad * 1e-3))
        return reference, reference.to_world(*region.uvh.T).mean(axis=0), region.uvh[:, :2], False

    def refine_surface(self, scan, seed, band_mm, angle_mrad, previous):
        """Try the photogrammetry footprint and every available reference footprint."""
        self._scan(scan)
        failure = None
        try:
            footprint = self._photo_footprint(scan, seed, band_mm)
            result = None if footprint is None else self._refine_footprint(scan, seed, band_mm, angle_mrad, footprint)
            if result is not None and len(result[1].index) >= MIN_SURFACE_POINTS:
                return result
        except SurfaceExtractionRefused as error:
            failure = error
        for reference in sorted(previous, key=lambda face: (-face.n_points, face.scan)):
            try:
                footprint = self._reference_footprint(scan, reference, band_mm, angle_mrad)
                result = self._refine_footprint(scan, seed, band_mm, angle_mrad, footprint)
                if len(result[1].index) >= MIN_SURFACE_POINTS:
                    return result
            except SurfaceExtractionRefused as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure
        return None

    def _refine_footprint(self, scan, seed, band_mm, angle_mrad, footprint):
        surface, point, uv, from_photo = footprint
        margin = max(SAMPLE_CELL_MM, self.detection.local_radius_mm)
        lower, upper = uv.min(axis=0) - margin, uv.max(axis=0) + margin
        slab = _FaceSlab(surface.origin, surface.n, np.stack((surface.u, surface.v)),
                         tuple(zip(lower, upper)), PICK_SLAB_MM)
        crop = self._read_slab(scan, slab)
        if from_photo:
            return self._grow_photo(seed, (band_mm, angle_mrad), point, slab, crop)
        transform = self.transforms[scan]
        region = scan_region(surface, crop.registered(transform), crop.index, point, self.detection, scan=scan,
                             same_mm=band_mm, same_deg=degrees(angle_mrad * 1e-3))
        return surface, region

    def _grow_photo(self, seed, tolerance, point, slab, crop):
        scan = crop.scan
        transform = self.transforms[scan]
        region = None
        while True:
            self.crops.require_active_point_request()
            try:
                exact = pick_face(crop.registered(transform), crop.index, point, -seed.normal, seed.axes[1],
                                  self.detection, scan=scan)
            except SurfaceExtractionRefused:
                if region is None:
                    raise
                break
            if len(exact.index) < MIN_SURFACE_POINTS or not seed.agrees(exact, *tolerance):
                break
            region = exact
            larger = slab.expanded(region, point)
            if larger is None:
                break
            slab = larger
            crop = self._read_slab(scan, slab)
        return (region, region) if region is not None else None
