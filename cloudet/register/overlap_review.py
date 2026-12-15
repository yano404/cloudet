"""Find overlap surfaces and calculate Review in a specified placement.

Open the crop and surface readers only when an overlap or a face is requested for Review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.core.plane_geometry import plane_uv_basis
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.data.cache_paths import registration_points_paths
from cloudet.data.constants import REVIEW_BAND_MM
from cloudet.data.files import FileVersion, content_digest
from cloudet.data.input_versions import file_states_version
from cloudet.data.operations.operation_results import operation_result_key
from cloudet.data.scans import resolve_cloud_path

from cloudet.register.cylinder_surface import cylinder_review
from cloudet.register.face_gap import FaceGapFit
from cloudet.register.overlap_cache import read_overlap_points
from cloudet.register.overlap_faces import LABELS, FacesFound, OverlapFaceOptions, named_faces, overlap_faces

@dataclass
class OverlapLook:
    source: str
    target: str
    icp: np.ndarray  # source → target's exported frame
    found: object  # FacesFound (points in the target's exported frame)
    why: str = ""  # why no points / faces
    has_thinned_clouds: bool = True
    source_version: str | None = None
    cloud_sources: tuple = ()
    needs_compute: bool = False


@dataclass(frozen=True)
class OverlapGeometry:
    """The estimated placement of two scan clouds in the target's frame."""

    source: str
    target: str
    transform: np.ndarray

    @classmethod
    def from_overlap(cls, record):
        """Use the same geometry from a saved overlap as from a fit edge."""
        return cls(record.source, record.target, record.result.transform)


def _cloud_records(root, scan, voxel_mm):
    paths = (resolve_cloud_path(root, scan), *registration_points_paths(root, scan.id, voxel_mm))
    return tuple((path.resolve(), FileVersion.at_path(path)) for path in paths)


# Increment when the selection of patches over the two point clouds changes.
OVERLAP_FACE_CALCULATION_VERSION = 1


def _face_inputs(root, scans, geometry, params):
    pair = (geometry.source, geometry.target)
    files = tuple(_cloud_records(root, scans.get(scan), params.voxel_mm) for scan in pair)
    inputs = {"clouds": file_states_version(item for group in files for item in group),
              "transform": content_digest(np.asarray(geometry.transform, float).tobytes())}
    values = {"voxel_mm": float(params.voxel_mm), "overlap_mm": float(params.overlap_mm)}
    key = operation_result_key("register.overlap.faces", values, inputs, targets=pair,
                               calculation_version=OVERLAP_FACE_CALCULATION_VERSION)
    return key, files


def face_key(root, scans, geometry, params):
    """Identify the placement, thinning and input point files for the shown patches."""
    key, _ = _face_inputs(root, scans, geometry, params)
    return key


def look_at_overlap(root: str | Path, params, scans, rec, cache: dict | None = None) -> OverlapLook:
    """The ICP points and their faces, in the target scan's exported frame."""
    return shared_overlap_faces(root, params, scans, OverlapGeometry.from_overlap(rec), cache)


def shared_overlap_faces(root, params, scans, geometry, cache, *, cloud_read=None):
    """Find the ICP faces for Positions or Pre-check, sharing only verified inputs."""
    key, (source_files, target_files) = _face_inputs(root, scans, geometry, params)
    result = None if cache is None else cache.get(key)
    if result is not None:
        return result
    cloud_read = cloud_read or (lambda scan, _files: read_overlap_points(root, scan, params.voxel_mm))
    source, target = geometry.source, geometry.target
    transform = np.asarray(geometry.transform, float)
    first = cloud_read(scans.get(source), source_files)
    second = cloud_read(scans.get(target), target_files)
    missing = [result for result in (first, second) if result.points is None]
    if missing:
        problem = next((result for result in missing if not result.needs_compute), missing[0])
        return OverlapLook(source, target, transform, FacesFound([], 0), problem.problem,
                           has_thinned_clouds=False, needs_compute=problem.needs_compute)
    found = overlap_faces(first.points, second.points, transform,
                          options=OverlapFaceOptions(overlap_mm=float(params.overlap_mm)))
    why = "" if found.faces else "no planar patch among the ICP's points"
    if face_key(root, scans, geometry, params) != key:
        raise CalculationRefused("The overlap point files changed. Choose the overlap again.")
    version = file_states_version((*source_files, *target_files))
    result = OverlapLook(source, target, transform, found, why, source_version=version,
                         cloud_sources=(source_files[0], target_files[0]))
    if cache is not None:
        cache[key] = result
    return result



_REVIEW_CALCULATION_VERSION = 1


@dataclass(frozen=True)
class ReviewRules:
    """Project values read by a plane or cylinder comparison."""

    review_band_mm: float
    same_plane_mm: float | None = None
    same_plane_deg: float | None = None
    fit: FaceGapFit | None = None

    @classmethod
    def for_surface(cls, settings, surface, compute_backend):
        """Keep only values that enter this surface's measurement."""
        rules = settings.rules
        if surface == "cylinder":
            return cls(rules.review_band_mm)
        return cls(rules.review_band_mm, rules.same_plane_mm, rules.same_plane_deg,
                   FaceGapFit.from_settings(settings, compute_backend))


def review_result_key(look, selection, rules, backend, inputs):
    """Reuse Review only for the same selected geometry and calculation values."""
    index, placement = selection
    face = named_faces(look.found)[index]
    geometry = {
        "selection": [index, placement],
        "normal": list(map(float, face.normal)), "centroid": list(map(float, face.centroid)),
        "surface": face.kind, "radius": None if face.radius_mm is None else float(face.radius_mm),
        "axis": None if face.axis_point is None else list(map(float, face.axis_point)),
        "limits": asdict(rules), "backend": backend,
        "overlap": content_digest(np.asarray(look.icp, float).tobytes()),
    }
    return operation_result_key("register.review", geometry, inputs, calculation_version=_REVIEW_CALCULATION_VERSION,
                                targets=(look.source, look.target))

def _placements(look, placement, T_reg):
    Tt = np.asarray(T_reg[look.target], float)
    transforms = {s: np.asarray(T_reg[s], float) for s in (look.source, look.target)}
    if placement == "alone":
        transforms[look.source] = Tt @ look.icp
    return Tt, transforms


def review_start_message(root, look, face_index, placement, *, surface="plane"):
    """Tell the operator when Review will read the source files without blocks."""
    from cloudet.data.block_cache import has_source_blocks
    message = f"Reviewing face {LABELS[face_index]} ({placement}) …"
    missing = [scan for scan in (look.source, look.target)
               if not has_source_blocks(root, scan, exact=surface == "cylinder")]
    if missing:
        message += f" Reading the point files for {', '.join(missing)}."
    return message


def face_review(root: str | Path, look: OverlapLook, face_index: int, placement: str, snapshot,
                progress=None, *, values=None, prepare_blocks=None, cancelled=None, compute_backend=None,
                cloud_paths=None):
    """The Review of face ``face_index`` (of the faces shown) of the overlap: (Face, {scan: Gap}, to_world) —
    ``to_world(u, v)`` a point of the face in the registered frame. A plane: face_gap_project, the target scan the seed and the source compared with it. A cylinder: its two scans' radial
    differences on the cylinder unrolled (:func:`cylinder_review`). ``placement``: "joint" (both scans as the
    solution in the pose snapshot places them) or "alone" (the source placed by this overlap's ICP onto the target as the
    solution places it). A curved face is not reviewed (ValueError)."""
    from cloudet.surfaces.face_crops import CropCache
    from cloudet.surfaces.face_collection import FaceSeed, RegionOptions
    from cloudet.register.face_gap import FaceGapOptions, ReviewPlacement, face_gap_project

    f = named_faces(look.found)[face_index]
    Tt, transforms = _placements(look, placement, snapshot.pose.transforms)
    band_mm = REVIEW_BAND_MM if values is None else values.review_band_mm
    cache = CropCache(exact_blocks=True, prepare_blocks=prepare_blocks, cancelled=cancelled, cloud_paths=cloud_paths)
    if f.kind == "cylinder":
        return cylinder_review(root, look, f, transforms, band_mm=band_mm, progress=progress, cache=cache)
    if f.kind != "plane":
        raise CalculationRefused("not for this surface: its shape is not told (a plane or a cylinder is reviewed)")
    k = look.found.faces.index(f)
    on = look.found.points[look.found.labels == k]  # the pick: the face's ICP point nearest its middle
    c = np.asarray(f.centroid, float)
    c = on[int(np.argmin(np.sum((on - c) ** 2, axis=1)))] if len(on) else c
    x = transform_point(Tt, c)
    n = rotate_vector(Tt, np.asarray(f.normal, float))
    up, _ = plane_uv_basis(n, normalized=True)
    regions = RegionOptions(band_mm=band_mm) if values is None else RegionOptions(
        band_mm=band_mm, same_face=(values.same_plane_mm, values.same_plane_deg),
    )
    options = FaceGapOptions(regions=regions, compute_backend=compute_backend,
                             fit=values.fit if isinstance(values, ReviewRules) else None)
    placed = (ReviewPlacement(transforms, None) if placement == "alone" else
              ReviewPlacement(snapshot.pose.transforms, snapshot.pose))
    face, gaps, _info = face_gap_project(root, FaceSeed(look.target, x, -n, up), [look.source],
                                        cache=cache, progress=progress, options=options, placement=placed)
    return face, gaps, lambda u, v: face.to_world(u, v)
