"""Make a face-on residual map using the points in its saved estimate."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from cloudet.core.residual_maps import residual_uv_map
from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.objects import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.measure.face_block_fit import BLOCK_WIDTH_MM
from cloudet.measure.face_source_points import points_digest, read_source_points
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_solution import identify_adjustment


RESIDUAL_CELLS_PER_BLOCK = 8  # Display finer detail inside the uncertainty grid.


@dataclass(frozen=True)
class FaceResiduals:
    """Signed residuals in millimetres, binned in the plane's tangent chart."""

    mean_mm: np.ndarray
    u_edges_mm: np.ndarray
    v_edges_mm: np.ndarray
    block_mm: float


def _saved_points(project, record, face_id):
    samples = defaultdict(Counter)
    for row in record.body["point_samples"]:
        if row["face"] == face_id:
            samples[row["source"]][row["sha256_points"]] += 1
    if not samples:
        return ()
    with project_reader(project), capture_reads() as reads:
        suffix = record.solution.suffix or ""
        snapshot = read_project_pose_snapshot(project, suffix)
        if identify_adjustment(project, suffix, snapshot.registration, reads) != record.solution:
            raise InvalidMeasurement("The adjustment changed. Measure the face again.")
        objects = load_objects(project)
        scans = load_scans(project)
        if objects is None or scans is None:
            raise InvalidMeasurement("The face's saved sources are unavailable.")
        try:
            sources = objects.face(face_id).sources
        except KeyError as error:
            raise InvalidMeasurement("The face was removed.") from error
        clouds = {scan.id: resolve_cloud_path(project, scan) for scan in scans.enabled()}
        transforms = snapshot.pose.transforms
        points = []
        for source in sources:
            label = source.label()
            if label not in samples or source.scan not in transforms:
                continue
            local = read_source_points(project, source, clouds, reads)
            digest = points_digest(local)
            if samples[label][digest] == 0:
                raise InvalidMeasurement("The face's points changed. Measure the face again.")
            samples[label][digest] -= 1
            points.append(transform_rows(transforms[source.scan], local))
        if any(counts.total() for counts in samples.values()):
            raise InvalidMeasurement("The face's sources changed. Measure the face again.")
    return tuple(points)


def read_face_residuals(project, record, face_id) -> FaceResiduals | None:
    """Read and project one fitted face without refitting or saving the survey."""
    if not record.is_current:
        raise InvalidMeasurement("The recorded fit has earlier inputs.")
    face = record.face(face_id)
    if face is None or face.plane is None or face.chart is None:
        return None
    points = _saved_points(project, record, face_id)
    if not points:
        return None
    chart = face.chart
    grid = residual_uv_map(np.concatenate(points), face.plane, bin_size_mm=BLOCK_WIDTH_MM / RESIDUAL_CELLS_PER_BLOCK,
                           u_axis=chart.axes[:, 0], v_axis=chart.axes[:, 1], center=chart.origin)
    return FaceResiduals(grid["mean"], grid["u_edges"], grid["v_edges"], BLOCK_WIDTH_MM)
