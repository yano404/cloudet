"""Measure source-to-target residuals over the ICP overlap cells."""

from __future__ import annotations

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.local_planes import voxel_key
from cloudet.core.se3 import transform_rows
from cloudet.data.files import content_digest
from cloudet.data.operations.operation_results import operation_result_key
from cloudet.data.scans import load_scans
from cloudet.register.constants import (
    OVERLAP_CELL_MM,
    RESIDUAL_ADMISSION_MM,
    RESIDUAL_COMPARISON_MM,
    RESIDUAL_CROP_PADDING_MM,
    RESIDUAL_MIN_COMPARISON_POINTS,
    RESIDUAL_MIN_PLANE_POINTS,
    RESIDUAL_PLANE_RMS_MM,
)
from cloudet.register.overlap_cache import OVERLAP_POINTS_CHANGED, overlap_point_files, read_overlap_points
from cloudet.register.overlap_faces import named_faces


def _normal_at(face, point):
    """Orient along the outward radius of a cylinder or the face normal."""
    if face.kind == "cylinder":
        axis = np.asarray(face.axis, float)
        offset = np.asarray(point, float) - np.asarray(face.axis_point, float)
        radial = offset - (offset @ axis) * axis
        length = np.linalg.norm(radial)
        if length > 0:
            return radial / length
    return np.asarray(face.normal, float)


def _cell_points(points, lower, upper):
    """Find the points inside the crop and their voxel keys."""
    indices = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
    return indices, voxel_key(np.floor(points[indices] / OVERLAP_CELL_MM).astype(np.int64))


def _reference_planes(face, cell_keys, points, positions):
    """Fit and orient a plane for each adequately sampled target cell."""
    cell_count = len(cell_keys)
    centres = np.zeros((cell_count, 3))
    normals = np.zeros((cell_count, 3))
    planar = np.zeros(cell_count, bool)
    order = np.argsort(positions, kind="stable")
    limits = np.searchsorted(positions[order], np.arange(cell_count + 1))
    for cell_index in range(cell_count):
        local_points = points[order[limits[cell_index]:limits[cell_index + 1]]]
        if len(local_points) < RESIDUAL_MIN_PLANE_POINTS:
            continue
        centre = local_points.mean(axis=0)
        # Separate arrays keep BLAS from taking the symmetric product path,
        # which can round differently even for identical offsets.
        eigenvalues, eigenvectors = np.linalg.eigh((local_points - centre).T @ (local_points - centre))
        normal = eigenvectors[:, 0]
        if normal @ _normal_at(face, centre) < 0:
            normal = -normal
        centres[cell_index] = centre
        normals[cell_index] = normal
        rms = np.sqrt(max(eigenvalues[0], 0.0) / len(local_points))
        planar[cell_index] = rms <= RESIDUAL_PLANE_RMS_MM
    return centres, normals, planar


class OverlapResidual:
    """Measure one face's signed median separation with the same source points."""

    def __init__(self, source_points, target_points, icp, found, face_index):
        face = found.faces[face_index]
        face_points = found.points[found.labels == face_index]
        cells = np.unique(np.floor(face_points / OVERLAP_CELL_MM).astype(np.int64), axis=0)
        cell_keys = np.sort(voxel_key(cells))
        lower = cells.min(axis=0) * OVERLAP_CELL_MM - RESIDUAL_CROP_PADDING_MM
        upper = (cells.max(axis=0) + 1) * OVERLAP_CELL_MM + RESIDUAL_CROP_PADDING_MM

        target_indices, target_keys = _cell_points(target_points, lower, upper)
        in_face = np.isin(target_keys, cell_keys)
        target_cells = np.searchsorted(cell_keys, target_keys[in_face])
        centres, normals, planar = _reference_planes(face, cell_keys, target_points[target_indices[in_face]],
                                                     target_cells)
        placed = transform_rows(np.asarray(icp, float), source_points)
        source_indices, source_keys = _cell_points(placed, lower, upper)
        cell_indices = np.clip(np.searchsorted(cell_keys, source_keys), 0, len(cell_keys) - 1)
        matched = (cell_keys[cell_indices] == source_keys) & planar[cell_indices]
        source_indices, cell_indices = source_indices[matched], cell_indices[matched]
        distances = np.einsum("ij,ij->i", placed[source_indices] - centres[cell_indices], normals[cell_indices])
        admitted = np.abs(distances) <= RESIDUAL_ADMISSION_MM
        self.source_points = source_points[source_indices[admitted]]
        self.cell_indices = cell_indices[admitted]
        self.centres = centres
        self.normals = normals

    def median_um(self, placement) -> float | None:
        """Return the median near the target plane in the given placement."""
        if not len(self.source_points):
            return None
        placed = transform_rows(np.asarray(placement, float), self.source_points)
        distances = np.einsum("ij,ij->i", placed - self.centres[self.cell_indices], self.normals[self.cell_indices])
        near = np.abs(distances) <= RESIDUAL_COMPARISON_MM
        if near.sum() < RESIDUAL_MIN_COMPARISON_POINTS:
            return None
        return float(np.median(distances[near]) * 1e3)


# Increment when the local point-to-plane residual calculation changes.
RESIDUAL_CALCULATION_VERSION = 1


def face_residual_key(look, face_index: int, placement, voxel_mm: float) -> str:
    """Identify the reference patch, point files and placements used by the residual."""
    face = look.found.faces[face_index]
    points = look.found.points[look.found.labels == face_index]
    values = {"voxel_mm": float(voxel_mm), "kind": face.kind, "normal": np.asarray(face.normal).tolist()}
    if face.kind == "cylinder":
        values["axis"] = np.asarray(face.axis).tolist()
        values["axis_point"] = np.asarray(face.axis_point).tolist()
    inputs = {"clouds": look.source_version, "points": content_digest(np.round(points, 4).tobytes()),
              "overlap": content_digest(np.round(np.asarray(look.icp, float), 9).tobytes()),
              "placement": content_digest(np.round(np.asarray(placement, float), 9).tobytes())}
    return operation_result_key("register.overlap.residual", values, inputs, targets=(look.source, look.target),
                                calculation_version=RESIDUAL_CALCULATION_VERSION)


def residual_source_version(root, scans, look, voxel_mm):
    """Identify the point evidence available for an already selected overlap."""
    if scans is None:
        return None
    try:
        return overlap_point_files(root, scans, (look.source, look.target), voxel_mm).version
    except (KeyError, OSError):
        return None


def _require_residual_sources(root, scans, look, voxel_mm):
    if look.source_version is None or residual_source_version(root, scans, look, voxel_mm) != look.source_version:
        raise CalculationRefused(OVERLAP_POINTS_CHANGED)


def measure_face_residuals(root, look, transforms, voxel_mm, cache, clouds, cancelled=None, only=None):
    """Return each requested face's median residual under the solution and ICP."""
    scans = load_scans(root)
    _require_residual_sources(root, scans, look, voxel_mm)
    current_cache, current_clouds = dict(cache), dict(clouds)
    found = look.found
    shown_faces = named_faces(found)
    joint = None
    if look.source in transforms and look.target in transforms:
        joint = np.linalg.inv(np.asarray(transforms[look.target], float)) @ np.asarray(transforms[look.source], float)
    residuals = {}
    for named_index, face in enumerate(shown_faces):
        if cancelled is not None and cancelled():
            break
        if only is not None and named_index not in only:
            continue
        face_index = found.faces.index(face)
        placements = (joint, look.icp)
        keys = (face_residual_key(look, face_index, joint, voxel_mm) if joint is not None else None,
                face_residual_key(look, face_index, look.icp, voxel_mm))
        if any(key is not None and key not in current_cache for key in keys):
            cloud_keys = [(scan, voxel_mm, look.source_version) for scan in (look.source, look.target)]
            for cloud_key in cloud_keys:
                if cloud_key not in current_clouds:
                    scan = scans.get(cloud_key[0])
                    available = read_overlap_points(root, scan, voxel_mm)
                    if available.points is None:
                        raise ValueError(available.problem)
                    current_clouds[cloud_key] = available.points
            source_points, target_points = (current_clouds[cloud_key] for cloud_key in cloud_keys)
            try:
                measure = OverlapResidual(source_points, target_points, look.icp, found, face_index)
            except (ValueError, IndexError):
                residuals[named_index] = None, None
                continue
            for key, placement in zip(keys, placements):
                if key is not None and key not in current_cache:
                    current_cache[key] = measure.median_um(placement)
        residuals[named_index] = tuple(current_cache.get(key) if key is not None else None for key in keys)
    _require_residual_sources(root, load_scans(root), look, voxel_mm)
    cache.update(current_cache)
    clouds.update(current_clouds)
    return residuals
