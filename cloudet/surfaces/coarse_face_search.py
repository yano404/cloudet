"""Locate connected scan surfaces with sparse points before reading their full resolution."""

from dataclasses import replace
from math import degrees

import numpy as np

from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.core.calculation_errors import CalculationRefused, SurfaceExtractionRefused
from cloudet.core.se3 import transform_rows
from cloudet.data.scans import scan_cloud_path
from cloudet.surfaces.constants import GAP_MAX_CUBE_MM, PICK_SLAB_MM
from cloudet.surfaces.face_crops import read_slab
from cloudet.surfaces.face_sampling import pick_face, scan_region


MAX_SAMPLE_POINTS = 140_000  # Per-scan search sample, independent of display resolution.
SAMPLE_CELL_MM = 12.0  # Sparse connectivity uses larger cells than the full-resolution pick.
MIN_SAMPLE_NEIGHBOURS = 12  # Minimum local support before a full-resolution read.


class CoarseFaceSearch:
    """Keep one bounded, positioned search sample from each scan for this Find."""

    def __init__(self, root, transforms, detection, crops):
        self.root = root
        self.transforms = transforms
        self.crops = crops
        self.scans = {}
        self.detection = detection
        self.sample_detection = replace(detection, min_neighbor_points=MIN_SAMPLE_NEIGHBOURS,
                                        min_local_inliers=MIN_SAMPLE_NEIGHBOURS // 2,
                                        local_radius_mm=max(SAMPLE_CELL_MM * 2, detection.local_radius_mm),
                                        cell_size_mm=max(SAMPLE_CELL_MM, detection.cell_size_mm),
                                        min_points_per_cell=1)

    def _sample_scan(self, scan):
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
            stride = max(1, (blocks.n_points + MAX_SAMPLE_POINTS - 1) // MAX_SAMPLE_POINTS)
            sample_rows = slice(stride // 2, None, stride)
            transform = self.transforms[scan]
            points = transform_rows(transform, blocks.xyz[sample_rows])
            self.scans[scan] = source, blocks, transform, points, blocks.index[sample_rows]
        return self.scans[scan]

    def _photo_footprint(self, scan, seed, band_mm):
        _, _, _, points, indices = self.scans[scan]
        candidate = seed.candidate(scan, points, band_mm)
        if candidate is None:
            return None
        relative = points - seed.centre
        nearby = ((np.abs(relative @ seed.normal) <= PICK_SLAB_MM)
                  & (np.max(np.abs(relative @ seed.axes.T), axis=1) <= GAP_MAX_CUBE_MM / 2))
        region = pick_face(points[nearby], indices[nearby], candidate.point, candidate.direction, candidate.up,
                           self.sample_detection, scan=scan)
        return region, candidate.point, region.uvh[:, :2], True

    def _reference_footprint(self, scan, reference, band_mm, angle_mrad):
        _, _, _, points, indices = self.scans[scan]
        region = scan_region(reference, points, indices, reference.seed, self.sample_detection, scan=scan,
                             same_mm=band_mm, same_deg=degrees(angle_mrad * 1e-3))
        return reference, reference.to_world(*region.uvh.T).mean(axis=0), region.uvh[:, :2], False

    def refine_surface(self, scan, seed, band_mm, angle_mrad, previous):
        """Try the photogrammetry footprint and every available reference footprint."""
        self._sample_scan(scan)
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
        source, blocks, transform, _, _ = self.scans[scan]
        crop = read_slab(source, scan, transform, surface.origin, surface.n, surface.u, surface.v,
                         (lower[0], upper[0]), (lower[1], upper[1]), PICK_SLAB_MM, blocks, exact_blocks=True)
        if not from_photo:
            region = scan_region(surface, crop.registered(transform), crop.index, point, self.detection, scan=scan,
                                 same_mm=band_mm, same_deg=degrees(angle_mrad * 1e-3))
            return surface, region
        exact = pick_face(crop.registered(transform), crop.index, point, -seed.normal, seed.axes[1],
                          self.detection, scan=scan)
        return (exact, exact) if seed.agrees(exact, band_mm, angle_mrad) else None
