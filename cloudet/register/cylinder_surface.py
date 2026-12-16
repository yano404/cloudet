"""Compare the radial heights of two scans on a fitted cylinder."""

from __future__ import annotations

import numpy as np
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.constants import GAUSSIAN_MAD_SCALE
from cloudet.data.constants import REVIEW_BAND_MM
from cloudet.surfaces import face_crops
from cloudet.register.constants import (
    CYLINDER_CROP_PADDING_MM,
    CYLINDER_NORMAL_CELL_MM,
    CYLINDER_NORMAL_MIN_POINTS,
    CYLINDER_NORMAL_RMS_MM,
    CYLINDER_NORMAL_TOLERANCE_DEG,
    CYLINDER_REVIEW_MARGIN_MM,
)
from cloudet.surfaces.constants import GAP_BIN_MM, GAP_CUBE_MM, GAP_MIN_POINTS
from cloudet.register.face_comparison import compare_scans
from cloudet.surfaces.face_sampling import OverlapFaceSamples
from cloudet.core.local_planes import voxel_key
from cloudet.register.overlap_faces import cell_planes


class CylinderSamplesUnavailable(CalculationRefused):
    """The chosen band lacks enough comparable cylinder points."""


def _radial_surface(points, axis_point, axis, *, cell_mm: float = CYLINDER_NORMAL_CELL_MM,
                    max_deg: float = CYLINDER_NORMAL_TOLERANCE_DEG, max_rms_mm: float = CYLINDER_NORMAL_RMS_MM):
    """Keep points in planar cells whose normals are radial to the cylinder."""
    if not len(points):
        return np.zeros(0, bool)
    keys, centres, normals, rms, counts = cell_planes(points, cell_mm)
    from_axis_point = centres - axis_point
    radial = from_axis_point - np.outer(from_axis_point @ axis, axis)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    faces_out = (
        (rms <= max_rms_mm) & (counts >= CYLINDER_NORMAL_MIN_POINTS)
        & (np.abs(np.einsum("ij,ij->i", normals, radial)) >= np.cos(np.radians(max_deg)))
    )
    point_cells = np.searchsorted(keys, voxel_key(np.floor(points / cell_mm).astype(np.int64)))
    return faces_out[point_cells]


def cylinder_review(root, look, f, transforms, *, band_mm: float = REVIEW_BAND_MM, bin_mm: float = GAP_BIN_MM,
                    progress=None, cache=None):
    """Unroll the two scans around a cylinder face and compare their radial heights.

    The plane-based uncertainty model is inapplicable to these radial differences.
    """
    axis, axis_point, radius, anchor, support_points = _registered_cylinder(look.found, f, transforms[look.target])
    anchor_offset = anchor - axis_point
    anchor_height = float(anchor_offset @ axis)
    radial_axis = anchor_offset - anchor_height * axis
    radial_axis /= np.linalg.norm(radial_axis)
    tangent_axis = np.cross(axis, radial_axis)

    def unroll(points):
        from_axis_point = points - axis_point
        axial_distance = from_axis_point @ axis - anchor_height
        radial_offsets = from_axis_point - np.outer(from_axis_point @ axis, axis)
        radii = np.linalg.norm(radial_offsets, axis=1)
        angles = np.arctan2(radial_offsets @ tangent_axis, radial_offsets @ radial_axis)
        return np.c_[radius * angles, axial_distance, radii - radius]

    if not len(support_points):
        raise CylinderSamplesUnavailable("No cylinder face points were available for Review.")
    unrolled_support = unroll(support_points)
    lower_bounds = unrolled_support[:, :2].min(axis=0) - CYLINDER_REVIEW_MARGIN_MM
    upper_bounds = unrolled_support[:, :2].max(axis=0) + CYLINDER_REVIEW_MARGIN_MM
    centre = support_points.mean(axis=0)
    cube_mm = float(min(GAP_CUBE_MM, 2.0 * np.max(np.ptp(support_points, axis=0)) + CYLINDER_CROP_PADDING_MM))
    cache = face_crops.CropCache(exact_blocks=True) if cache is None else cache
    samples = {}
    for scan_id in (look.target, look.source):
        if progress is not None:
            progress(f"reading {scan_id} around the cylinder ...")
        path = cache.crop_source(root, scan_id)
        blocks = cache.blocks_for(root, scan_id, path)
        options = {"blocks": blocks, "exact_blocks": True} if blocks is not None and blocks.has_source_coordinates else {}
        crop = face_crops.read_crop(path, scan_id, transforms[scan_id], centre, cube_mm, **options)
        registered_points = crop.registered(transforms[scan_id])
        unrolled_points = unroll(registered_points)
        keep = (
            (np.abs(unrolled_points[:, 2]) <= band_mm)
            & np.all(unrolled_points[:, :2] >= lower_bounds, axis=1)
            & np.all(unrolled_points[:, :2] <= upper_bounds, axis=1)
        )
        keep[keep] = _radial_surface(registered_points[keep], axis_point, axis)
        samples[scan_id] = (unrolled_points[keep], np.flatnonzero(keep), "band", None)
    bins = _cylinder_bins((sample[0] for sample in samples.values()), bin_mm)
    target_samples = samples[look.target][0]
    target_heights = target_samples[:, 2]
    mad_um = (
        float(GAUSSIAN_MAD_SCALE * np.median(np.abs(target_heights - np.median(target_heights)))) * 1e3
        if len(target_samples) else 0.0
    )
    face = OverlapFaceSamples(
        scan=look.target, seed=anchor, origin=anchor, n=radial_axis, u=tangent_axis, v=axis,
        bin_mm=bin_mm, n_points=len(target_samples), mad_um=mad_um, beyond=False,
        bins_i=bins[:, 0], bins_j=bins[:, 1], h=np.full(len(bins), np.nan),
        uvh=target_samples, index=np.arange(len(target_samples)), surface="cylinder", radius_mm=radius,
        band_mm=band_mm,
    )
    face, gaps = compare_scans(face, samples, pose=None)
    if not any(gap.has.any() for gap in gaps.values()):
        raise CylinderSamplesUnavailable("No cylinder bins have enough points from both scans. Check the face band.")

    def to_world(u, v):
        angle = u / radius
        radial = np.cos(angle) * radial_axis + np.sin(angle) * tangent_axis
        return axis_point + (v + anchor_height) * axis + radius * radial

    return face, gaps, to_world


def _registered_cylinder(found, face, transform):
    """Place the fitted cylinder and its support points in the review frame."""
    rotation, translation = transform[:3, :3], transform[:3, 3]
    axis = rotation @ np.asarray(face.normal, float)
    axis_point = rotation @ np.asarray(face.axis_point, float) + translation
    radius = float(face.radius_mm)
    index = found.faces.index(face)
    points = found.points[found.labels == index] @ rotation.T + translation
    anchor = rotation @ np.asarray(face.anchor, float) + translation
    return axis, axis_point, radius, anchor, points


def _cylinder_bins(samples, bin_mm):
    """Keep unrolled bins with enough nearby points for a surface comparison."""
    points = np.vstack(list(samples))
    coordinates = np.floor(points[:, :2] / bin_mm).astype(np.int64)
    bins, counts = np.unique(coordinates, axis=0, return_counts=True)
    bins = bins[counts >= GAP_MIN_POINTS]
    if not len(bins):
        raise CylinderSamplesUnavailable("No cylinder bins contain enough points for Review. Check the face band.")
    return bins
