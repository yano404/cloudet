"""Make a face-on residual map using the points in its saved estimate."""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from cloudet.core.residual_maps import ResidualMapFrame, ResidualMapOptions, residual_uv_map
from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry
from cloudet.measure.compute_backend import measure_compute_backend
from cloudet.core.block_plane_fit import BLOCK_WIDTH_MM, SURFACE_CELL_MM
from cloudet.measure.face_inputs import measured_faces
from cloudet.measure.face_source_points import load_fit_points, points_digest
from cloudet.measure.measure_records import RecordedFace
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.review_sources import review_sources
from cloudet.data.object_faces import SourceIdentity
from cloudet.measure.survey_solution import identify_adjustment


RESIDUAL_CELL_MM = SURFACE_CELL_MM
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
    source_keys: dict[int, tuple[SourceIdentity, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidualField:
    """All face residuals and their bins, without a display sample."""

    mean_mm: np.ndarray
    u_edges_mm: np.ndarray
    v_edges_mm: np.ndarray
    point_residuals_mm: np.ndarray


@dataclass(frozen=True)
class FaceSamples:
    """The verified full scan and photo inputs of one fitted face."""

    fitted: RecordedFace
    scans: dict[int, np.ndarray]
    photos: dict[str, np.ndarray]
    source_keys: dict[int, tuple[SourceIdentity, ...]]

    def residual_field(self):
        """Bin signed distances in the same local coordinates as the saved fit."""
        points = tuple((self.scans or self.photos).values())
        chart = self.fitted.chart
        grid = residual_uv_map(
            np.concatenate(points),
            self.fitted.plane,
            options=ResidualMapOptions(bin_size_mm=RESIDUAL_CELL_MM),
            frame=ResidualMapFrame(u_axis=chart.axes[:, 0], v_axis=chart.axes[:, 1], center=chart.origin),
            compute_backend=measure_compute_backend(),
        )
        mean = grid["mean"] if self.scans else np.full_like(grid["mean"], np.nan)
        return ResidualField(mean, grid["u_edges"], grid["v_edges"], grid["r"])


def _source_requests(record, face_id, comparisons):
    samples = [row for row in record.body["point_samples"] if row["face"] == face_id]
    scan_sources = [source for source in comparisons if source.scan is not None]
    if [row["source"] for row in samples] != [source.comparison.label for source in scan_sources]:
        raise InvalidMeasurement("The face's saved sources are unavailable.")
    wanted = defaultdict(lambda: defaultdict(deque))
    for source, sample in zip(scan_sources, samples):
        key = frozenset(source.members) if source.members else sample["source"]
        wanted[source.scan, key][sample["sha256_points"]].append(source.index)
    return wanted


def _scan_points(project, face, snapshot, wanted, reads):
    scans = load_scans(project)
    if scans is None:
        raise InvalidMeasurement("The face's saved scans are unavailable.")
    clouds = {scan.id: resolve_cloud_path(project, scan) for scan in scans.enabled()}
    transforms = snapshot.pose.transforms
    points, keys = {}, {}
    sources = [source for source in face.sources if source.scan in transforms]
    combined = any(isinstance(key, frozenset) for _, key in wanted)
    for sample in load_fit_points(project, sources, clouds, reads, lambda _source, _error: None, combine=combined):
        identities = sample.identities
        key = frozenset(identities) if len(identities) > 1 else sample.fit_label
        digests = wanted.get((sample.source_scan, key), {})
        matches = digests.get(points_digest(sample.points))
        if matches:
            index = matches.popleft()
            points[index] = transform_rows(transforms[sample.source_scan], sample.points)
            keys[index] = identities
    if any(indices for digests in wanted.values() for indices in digests.values()):
        raise InvalidMeasurement("The face's points changed. Measure the face again.")
    return points, keys


def _photo_points(project, snapshot, names):
    if not names:
        return {}
    adjusted = resolve_adjusted_photogrammetry(project, snapshot)
    if adjusted is None:
        return {}
    coordinates = adjusted.coordinates()
    return {name: coordinates[name][None, :] for name in names if name in coordinates}


def _saved_points(project, record, face_id, catalogue):
    comparisons = review_sources(record, face_id)
    wanted = _source_requests(record, face_id, comparisons)
    photo_names = [point.name for source in comparisons for point in source.comparison.points]
    with project_reader(project), capture_reads() as reads:
        suffix = record.solution.suffix or ""
        snapshot = read_project_pose_snapshot(project, suffix)
        if identify_adjustment(project, suffix, snapshot.registration) != record.solution:
            raise InvalidMeasurement("The adjustment changed. Measure the face again.")
        objects = load_objects(project) if catalogue is None else catalogue
        if objects is None:
            raise InvalidMeasurement("The face's saved sources are unavailable.")
        face = next((face for _, face in measured_faces(project, record.solution.identity, objects, only=face_id, snapshot=snapshot)
                     if face.id == face_id), None)
        if face is None:
            raise InvalidMeasurement("The face was removed.")
        scan_points, keys = _scan_points(project, face, snapshot, wanted, reads) if wanted else ({}, {})
        photo_points = _photo_points(project, snapshot, tuple(dict.fromkeys((*photo_names, *face.photo))))
    return scan_points, photo_points, keys


def _review_points(points, frame):
    step = (len(points) + MAX_HIGHLIGHT_POINTS - 1) // MAX_HIGHLIGHT_POINTS
    sample = points[::step].copy()
    return ReviewPoints(sample, frame.project(sample), len(points))


def read_face_samples(project, record, face_id, *, catalogue=None) -> FaceSamples | None:
    """Read every verified point of a fitted face without changing the survey."""
    if not record.is_current:
        raise InvalidMeasurement("The recorded fit has earlier inputs.")
    face = record.face(face_id)
    if face is None or face.plane is None or face.chart is None:
        return None
    scans, photos, keys = _saved_points(project, record, face_id, catalogue)
    return FaceSamples(face, scans, photos, keys) if scans or photos else None


def read_face_residuals(project, record, face_id, *, catalogue=None) -> FaceResiduals | None:
    """Build the full residual field and sample only the displayed point sets."""
    samples = read_face_samples(project, record, face_id, catalogue=catalogue)
    if samples is None:
        return None
    frame = samples.fitted.selection_frame
    field = samples.residual_field()
    return FaceResiduals(field.mean_mm, field.u_edges_mm, field.v_edges_mm, BLOCK_WIDTH_MM,
                         {index: _review_points(xyz, frame) for index, xyz in samples.scans.items()},
                         {name: _review_points(xyz, frame) for name, xyz in samples.photos.items()},
                         bool(samples.scans), field.point_residuals_mm, samples.source_keys)
