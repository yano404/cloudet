"""Find surfaces under the pointer and collect one from the visible scans."""

from dataclasses import dataclass
from functools import partial
from math import degrees

import numpy as np

from cloudet.core.se3 import transform_rows, untransform_rows
from cloudet.data.block_cache import load_blocks, prepare_source_blocks
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.core.depth_pick import depth_search_radius, pick_depth_layers
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_solution import SurveySolution, identify_adjustment
from cloudet.surfaces.constants import GAP_CUBE_MM, GAP_MAX_CUBE_MM, GAP_SCREEN_MIN
from cloudet.surfaces.face_collection import FaceSeed, RegionOptions, collect_face_regions
from cloudet.surfaces.face_crops import CropCache
from cloudet.surfaces.face_sampling import OverlapFaceSamples


@dataclass(frozen=True, eq=False)
class RaySurface:
    """The seed of one surface, in the displayed frame, and the scan it came from."""

    scan: str
    seed: np.ndarray


@dataclass(frozen=True, eq=False)
class PickedSurface:
    """The scans of a selected face and the adjustment that placed them."""

    face: OverlapFaceSamples
    solution: SurveySolution
    compute_backend: str | None = None
    point_files: AcquisitionScans | None = None


def _points_near_ray(points, matrix, origin, direction, radius):
    local_origin = untransform_rows(matrix, np.asarray(origin).reshape(1, 3))[0]
    local_direction = direction @ matrix[:3, :3]
    difference = points - local_origin
    depth = difference @ local_direction
    distance_squared = np.einsum("ij,ij->i", difference, difference) - depth ** 2
    nearby = (depth > 0) & (distance_squared <= radius ** 2)
    return transform_rows(matrix, points[nearby])


def find_ray_surfaces(display, transforms, origin, direction, radius_mm):
    """Use already displayed points to locate the candidate surfaces in depth order."""
    reach = depth_search_radius(radius_mm)
    candidates = {scan: _points_near_ray(points, transforms[scan], origin, direction, reach)
                  for scan, points in display.items() if scan in transforms}
    if not any(len(points) for points in candidates.values()):
        return ()
    points = np.concatenate(tuple(candidates.values()))
    layers = pick_depth_layers(points, None, origin, direction, radius_mm)
    boundaries = np.cumsum([len(part) for part in candidates.values()])
    scans = tuple(candidates)
    surfaces = []
    for layer in layers:
        closest = np.argmin(np.sum((points - layer.seed) ** 2, axis=1))
        scan = scans[boundaries.searchsorted(closest, side="right")]
        surfaces.append(RaySurface(scan, layer.seed))
    return tuple(surfaces)


def _require_blocks(root, scan, path, *, cancelled):
    blocks = prepare_source_blocks(root, scan, path, hash_source=False, cancelled=cancelled)
    if blocks is None:
        raise InvalidMeasurement(f"{scan}: point blocks are not ready. Try the Pick again when they are available.")
    return blocks


def collect_pick(project, surface, visible, display, direction, up, *, cancelled, compute_backend=None):
    """Gather the whole connected face using nearby blocks of each visible scan."""
    with project_reader(project), capture_reads() as reads:
        snapshot = read_project_pose_snapshot(project)
        solution = identify_adjustment(project, "", snapshot.registration, reads)
        point_files = AcquisitionScans.capture_placed_files(project, load_scans(project), visible)
    settings = load_settings(project)
    crops = surface_crops(cancelled)
    seed = FaceSeed(surface.scan, surface.seed, direction, up)
    face = collect_connected_surface(project, seed, visible, snapshot.pose.transforms, settings, crops,
                                    display=display, compute_backend=compute_backend)
    point_files.verify_cloud_versions("Pick")
    return PickedSurface(face, solution, compute_backend, point_files)


def surface_crops(cancelled):
    """Reuse original scan crops and prepare missing point blocks when needed."""
    return CropCache(
        exact_blocks=True, read_blocks=partial(load_blocks, exact=True, hash_source=False),
        prepare_blocks=partial(_require_blocks, cancelled=cancelled), cancelled=cancelled,
    )


def collect_connected_surface(project, seed, visible, transforms, settings, crops, *, display=None,
                              compute_backend=None):
    """Grow one seed across the eligible scans with the same rules as a pointer Pick."""
    if seed.scan not in transforms:
        raise InvalidMeasurement("The selected scan has no saved placement.")
    rules = settings.rules
    detection = settings.detection if compute_backend is None else settings.detection.on_device(compute_backend)
    tolerance = rules.pick_same_face_mm, degrees(rules.pick_angle_mrad * 1e-3)
    shown = None if display is None else {
        scan: transform_rows(transforms[scan], points) for scan, points in display.items() if scan in transforms
    }
    size = GAP_CUBE_MM
    while True:
        crops.begin()
        options = RegionOptions(cube_mm=size, display=shown, screen_min=GAP_SCREEN_MIN,
                                band_mm=rules.pick_same_face_mm, same_face=tolerance)
        collected = collect_face_regions(
            project, seed, visible, transforms=transforms, detection=detection, cache=crops, options=options,
        )
        if not collected.face.beyond or size * 2 > GAP_MAX_CUBE_MM:
            return collected.face
        size *= 2
