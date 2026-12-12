"""Make a face-on residual map using the points in its saved estimate."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from cloudet.core.residual_maps import residual_uv_map
from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.object_storage import load_objects
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry
from cloudet.measure.face_block_fit import BLOCK_WIDTH_MM
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_source_points import points_digest, read_source_points
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.review_sources import review_sources
from cloudet.measure.survey_solution import identify_adjustment


RESIDUAL_CELLS_PER_BLOCK = 8  # Display finer detail inside the uncertainty grid.
MAX_HIGHLIGHT_POINTS = 12_000  # Preserve coverage without adding a second full cloud to the view.


@dataclass(frozen=True)
class ReviewPoints:
    """A source's display points in the scene and in the residual map's chart."""

    xyz: np.ndarray
    uv: np.ndarray
    count: int


@dataclass(frozen=True)
class FaceResiduals:
    """Signed residuals in millimetres, binned in the plane's tangent chart."""

    mean_mm: np.ndarray
    u_edges_mm: np.ndarray
    v_edges_mm: np.ndarray
    block_mm: float
    scan_points: dict[int, ReviewPoints]
    photo_points: dict[str, ReviewPoints]
    has_scan_residuals: bool
    point_residuals_mm: np.ndarray


def _source_requests(record, face_id, comparisons):
    samples = [row for row in record.body["point_samples"] if row["face"] == face_id]
    scan_sources = [source for source in comparisons if source.scan is not None]
    if [row["source"] for row in samples] != [source.comparison.label for source in scan_sources]:
        raise InvalidMeasurement("The face's saved sources are unavailable.")
    wanted = defaultdict(lambda: defaultdict(deque))
    for source, sample in zip(scan_sources, samples):
        wanted[source.scan, sample["source"]][sample["sha256_points"]].append(source.index)
    return wanted


def _scan_points(project, face, snapshot, wanted, reads):
    scans = load_scans(project)
    if scans is None:
        raise InvalidMeasurement("The face's saved scans are unavailable.")
    clouds = {scan.id: resolve_cloud_path(project, scan) for scan in scans.enabled()}
    transforms = snapshot.pose.transforms
    points = {}
    for source in face.sources:
        digests = wanted.get((source.scan, source.label()))
        if not digests or source.scan not in transforms:
            continue
        local = read_source_points(project, source, clouds, reads)
        matches = digests.get(points_digest(local))
        if matches:
            points[matches.popleft()] = transform_rows(transforms[source.scan], local)
    if any(indices for digests in wanted.values() for indices in digests.values()):
        raise InvalidMeasurement("The face's points changed. Measure the face again.")
    return points


def _photo_points(project, snapshot, names):
    if not names:
        return {}
    similarity = (snapshot.registration.get("photogrammetry") or {}).get("similarity")
    photos = load_photogrammetry(project)
    if photos is None or similarity is None:
        return {}
    coordinates = resolve_adjusted_photogrammetry(photos, snapshot, similarity).coordinates()
    return {name: coordinates[name][None, :] for name in names if name in coordinates}


def _saved_points(project, record, face_id):
    comparisons = review_sources(record, face_id)
    wanted = _source_requests(record, face_id, comparisons)
    photo_names = [point.name for source in comparisons for point in source.comparison.points]
    with project_reader(project), capture_reads() as reads:
        suffix = record.solution.suffix or ""
        snapshot = read_project_pose_snapshot(project, suffix)
        if identify_adjustment(project, suffix, snapshot.registration, reads) != record.solution:
            raise InvalidMeasurement("The adjustment changed. Measure the face again.")
        objects = load_objects(project)
        if objects is None:
            raise InvalidMeasurement("The face's saved sources are unavailable.")
        face = next((face for _, face in measured_faces(project, record.solution.identity, objects, only=face_id, snapshot=snapshot)
                     if face.id == face_id), None)
        if face is None:
            raise InvalidMeasurement("The face was removed.")
        scan_points = _scan_points(project, face, snapshot, wanted, reads) if wanted else {}
        photo_points = _photo_points(project, snapshot, tuple(dict.fromkeys((*photo_names, *face.photo))))
    return scan_points, photo_points


def _review_points(points, grid):
    step = (len(points) + MAX_HIGHLIGHT_POINTS - 1) // MAX_HIGHLIGHT_POINTS
    sample = points[::step].copy()
    uv = (sample - grid["center"]) @ np.column_stack((grid["u_axis"], grid["v_axis"]))
    return ReviewPoints(sample, uv, len(points))


def read_face_residuals(project, record, face_id) -> FaceResiduals | None:
    """Read and project one fitted face without refitting or saving the survey."""
    if not record.is_current:
        raise InvalidMeasurement("The recorded fit has earlier inputs.")
    face = record.face(face_id)
    if face is None or face.plane is None or face.chart is None:
        return None
    scans, photos = _saved_points(project, record, face_id)
    points = tuple((scans or photos).values())
    if not points:
        return None
    chart = face.chart
    grid = residual_uv_map(np.concatenate(points), face.plane, bin_size_mm=BLOCK_WIDTH_MM / RESIDUAL_CELLS_PER_BLOCK,
                           u_axis=chart.axes[:, 0], v_axis=chart.axes[:, 1], center=chart.origin)
    mean = grid["mean"] if scans else np.full_like(grid["mean"], np.nan)
    return FaceResiduals(mean, grid["u_edges"], grid["v_edges"], BLOCK_WIDTH_MM,
                         {index: _review_points(xyz, grid) for index, xyz in scans.items()},
                         {name: _review_points(xyz, grid) for name, xyz in photos.items()}, bool(scans), grid['r'])
