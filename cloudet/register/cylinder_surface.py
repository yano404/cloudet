"""Cylinder surface."""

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


def _radial_surface(X, p, a, *, cell_mm: float = CYLINDER_NORMAL_CELL_MM,
                    max_deg: float = CYLINDER_NORMAL_TOLERANCE_DEG, max_rms_mm: float = CYLINDER_NORMAL_RMS_MM):
    """Whether each point's 10 mm cell is planar and faces out from the axis (p, a) within ``max_deg``: the
    cylinder's own points, not a wall or flange it meets (a plane's band keeps its points the same way)."""
    if not len(X):
        return np.zeros(0, bool)
    keys, c, n, rms, cnt = cell_planes(X, cell_mm)
    d = c - p
    radial = d - np.outer(d @ a, a)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    ok = ((rms <= max_rms_mm) & (cnt >= CYLINDER_NORMAL_MIN_POINTS)
          & (np.abs(np.einsum("ij,ij->i", n, radial)) >= np.cos(np.radians(max_deg))))
    pos = np.searchsorted(keys, voxel_key(np.floor(X / cell_mm).astype(np.int64)))
    return ok[pos]


def cylinder_review(root, look, f, transforms, *, band_mm: float = REVIEW_BAND_MM, bin_mm: float = GAP_BIN_MM,
                    progress=None, cache=None):
    """Unroll the two scans around a cylinder face and compare their radial heights.

    The plane-based uncertainty model is inapplicable to these radial differences.
    """
    a, p, r, anchor, own = _registered_cylinder(look.found, f, transforms[look.target])
    d0 = anchor - p
    v0 = float(d0 @ a)
    e1 = d0 - v0 * a
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)

    def uvh(P):
        d = P - p
        v = d @ a - v0
        q = d - np.outer(d @ a, a)
        rho = np.linalg.norm(q, axis=1)
        th = np.arctan2(q @ e2, q @ e1)
        return np.c_[r * th, v, rho - r]

    if not len(own):
        raise CylinderSamplesUnavailable("No cylinder face points were available for Review.")
    U = uvh(own)
    lo = U[:, :2].min(axis=0) - CYLINDER_REVIEW_MARGIN_MM
    hi = U[:, :2].max(axis=0) + CYLINDER_REVIEW_MARGIN_MM
    centre = own.mean(axis=0)
    cube = float(min(GAP_CUBE_MM, 2.0 * np.max(np.ptp(own, axis=0)) + CYLINDER_CROP_PADDING_MM))
    cache = face_crops.CropCache(exact_blocks=True) if cache is None else cache
    seen = {}
    for s in (look.target, look.source):
        if progress is not None:
            progress(f"reading {s} around the cylinder ...")
        path = cache.crop_source(root, s)
        blocks = cache.blocks_for(root, s, path)
        options = {"blocks": blocks, "exact_blocks": True} if blocks is not None and blocks.has_source_coordinates else {}
        crop = face_crops.read_crop(path, s, transforms[s], centre, cube, **options)
        X = crop.registered(transforms[s])
        Q = uvh(X)
        keep = (np.abs(Q[:, 2]) <= band_mm) & np.all(Q[:, :2] >= lo, axis=1) & np.all(Q[:, :2] <= hi, axis=1)
        keep[keep] = _radial_surface(X[keep], p, a)  # its local surface faces out from the axis (not a flange)
        seen[s] = (Q[keep], np.flatnonzero(keep), "band", None)
    bins = _cylinder_bins((sample[0] for sample in seen.values()), bin_mm)
    ut = seen[look.target][0]
    mad = float(GAUSSIAN_MAD_SCALE * np.median(np.abs(ut[:, 2] - np.median(ut[:, 2])))) * 1e3 if len(ut) else 0.0
    face = OverlapFaceSamples(scan=look.target, seed=anchor, origin=anchor, n=e1, u=e2, v=a, bin_mm=bin_mm, n_points=len(ut),
                mad_um=mad, beyond=False, bins_i=bins[:, 0], bins_j=bins[:, 1], h=np.full(len(bins), np.nan),
                uvh=ut, index=np.arange(len(ut)), surface="cylinder", radius_mm=r)
    face, gaps = compare_scans(face, seen, pose=None)
    if not any(gap.has.any() for gap in gaps.values()):
        raise CylinderSamplesUnavailable("No cylinder bins have enough points from both scans. Check the face band.")

    def to_world(u, v):
        th = u / r
        return p + (v + v0) * a + r * (np.cos(th) * e1 + np.sin(th) * e2)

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
