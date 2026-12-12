"""Find original scan vertices in a selected part of a measured face."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads
from cloudet.data.object_faces import Source
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.measure.face_source_points import read_source_points, source_vertex_numbers
from cloudet.measure.acquisition_inputs import placed_photo_points
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.survey_solution import identify_adjustment


@dataclass(frozen=True)
class PointSelection:
    """Original vertices and the assigned photo points inside a selection."""

    sources: tuple[Source, ...]
    photogrammetry: tuple[str, ...]


def select_point_rows(root, record, face, contains):
    """Translate a predicate on the fitted face's local (u, v) to saved point numbers."""
    fitted = record.face(face.id)
    if fitted is None or not record.is_current or fitted.chart is None:
        raise InvalidMeasurement("Measure the face before choosing part of it.")
    chart = fitted.chart
    with capture_reads() as reads:
        scans = load_scans(root)
        snapshot = read_project_pose_snapshot(root, record.solution.suffix or "", scans=scans)
        if identify_adjustment(root, record.solution.suffix or "", snapshot.registration, reads) != record.solution:
            raise InvalidMeasurement("The adjustment has changed. Choose the part again.")
        transforms = snapshot.pose.transforms
        clouds = {scan.id: resolve_cloud_path(root, scan) for scan in scans.enabled()}
        placed = placed_photo_points(root, snapshot)
        sources = defaultdict(list)
        for source in face.sources:
            if source.scan not in transforms:
                continue
            coordinates = transform_rows(transforms[source.scan], read_source_points(root, source, clouds, reads))
            rows = source_vertex_numbers(root, source, reads)
            region = contains((coordinates - chart.origin) @ chart.axes)
            if np.any(region):
                sources[source.scan].append(rows[region])
    names = tuple(name for name in face.photo if name in placed and name not in face.excluded_photo
                  and contains(((placed[name] - chart.origin) @ chart.axes)[None, :])[0])
    return PointSelection(tuple(Source("pick", scan, region=np.concatenate(parts)) for scan, parts in sources.items()),
                          names)


def rectangle_contains(bounds):
    """Use the same closed rectangle for scan vertices and photo coordinates."""
    first, second, lower, upper = bounds
    low = np.sort((first, second)), np.sort((lower, upper))
    minimum = np.array([low[0][0], low[1][0]])
    maximum = np.array([low[0][1], low[1][1]])
    return lambda uv: np.all((uv >= minimum) & (uv <= maximum), axis=1)
