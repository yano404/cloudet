"""Read the immutable point rows attached to one measured face source."""

from io import BytesIO

import numpy as np

from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.data.files import content_digest, read_bytes
from cloudet.data.group_files import read_group
from cloudet.measure.fitted_face_inputs import scan_groups_dir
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


def _mark_points(root, source, records):
    folder = scan_groups_dir(root, source.scan, "register")
    group = read_group(folder, source.group_id)
    digest = content_digest(records[group.source.resolve()])
    if source.fingerprint and source.fingerprint != digest:
        raise InvalidMeasurement("Mark face changed after assignment. Check the assignment in Mark.")
    inliers_path = group.inliers.get(("planes", source.plane_index))
    if group.ply is None or group.indices is None or inliers_path is None:
        raise InvalidMeasurement("Mark face has no saved inlier points")
    try:
        inliers = np.load(BytesIO(read_bytes(inliers_path)), allow_pickle=False)
        indices = np.load(BytesIO(read_bytes(group.indices)), allow_pickle=False)
    except (ValueError, EOFError) as error:
        raise InvalidMeasurement(str(error)) from error
    rows = np.flatnonzero(np.isin(indices, inliers))
    if len(rows) != len(np.unique(inliers)):
        raise InvalidMeasurement("Mark face inliers do not match the group point indices")
    return read_ply_xyz_rows(group.ply, rows)
