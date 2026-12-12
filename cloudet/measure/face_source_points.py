"""Read the immutable point rows attached to one measured face source."""

from io import BytesIO

import numpy as np

from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.mark_planes.files import read_plane_record
from cloudet.data.mark_planes.paths import planes_dir
from cloudet.data.layout import scan_dir
from cloudet.measure.measurement_errors import InvalidMeasurement


def read_source_points(root, source, clouds, records):
    """Read the selected original scan points and check Mark references."""
    if source.kind == "mark":
        return _mark_points(root, source, records)
    if source.region is None:
        raise InvalidMeasurement("Pick has no vertex indices. Pick the face again.")
    cloud = clouds.get(source.scan)
    if cloud is None:
        raise InvalidMeasurement(f"scan {source.scan!r} is not available for this Pick")
    try:
        return read_ply_xyz_rows(cloud, source.region)
    except IndexError as error:
        raise InvalidMeasurement(str(error)) from error


def points_digest(points):
    """Identify the numeric point rows used by the plane fit."""
    return content_digest(memoryview(np.ascontiguousarray(points, dtype="<f8")).cast("B"))


def source_vertex_numbers(root, source, records):
    """Return the original vertices that determine one assigned source."""
    if source.kind == "pick":
        if source.region is None:
            raise InvalidMeasurement("Pick has no vertex indices. Pick the face again.")
        return source.region
    _, rows, indices = _mark_rows(root, source, records)
    return indices[rows]


def _mark_region(root, source, records):
    folder = planes_dir(scan_dir(root, source.scan))
    plane = read_plane_record(folder, source.plane_id)
    digest = content_digest(records[plane.source.resolve()])
    if source.fingerprint and source.fingerprint != digest:
        raise InvalidMeasurement("Mark plane changed after assignment. Check the assignment in Mark.")
    inliers_path = plane.inliers.get(("plane", None))
    if plane.ply is None or plane.indices is None or inliers_path is None:
        raise InvalidMeasurement("Mark plane has no saved inlier points")
    try:
        inliers = np.load(BytesIO(read_bytes(inliers_path)), allow_pickle=False)
        indices = np.load(BytesIO(read_bytes(plane.indices)), allow_pickle=False)
    except (ValueError, EOFError) as error:
        raise InvalidMeasurement(str(error)) from error
    return plane, inliers, indices


def _mark_rows(root, source, records):
    plane, inliers, indices = _mark_region(root, source, records)
    rows = np.flatnonzero(np.isin(indices, inliers))
    if len(rows) != len(np.unique(inliers)):
        raise InvalidMeasurement("Mark plane inliers do not match its point indices")
    if source.region is not None:
        rows = rows[np.isin(indices[rows], source.region)]
        if len(rows) != len(source.region):
            raise InvalidMeasurement("Saved face vertices no longer belong to this Mark plane.")
    return plane, rows, indices


def _mark_points(root, source, records):
    plane, rows, _ = _mark_rows(root, source, records)
    return read_ply_xyz_rows(plane.ply, rows)
