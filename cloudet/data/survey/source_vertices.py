"""Read the original scan vertices that belong to a saved face source."""

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.files import content_digest
from cloudet.data.formats import MARK_PLANE
from cloudet.data.layout import scan_dir
from cloudet.data.mark_planes.paths import PLANE_CONVERSION_ORIGIN, planes_dir
from cloudet.data.mark_planes.reader import read_plane_inlier_region, read_plane_record
from cloudet.data.records import original_record_digest


class FaceSourceUnavailable(CalculationRefused):
    """The saved source no longer provides its specified vertices."""


def recorded_source_vertices(root, source, records):
    """Read original scan rows, validating their saved Mark source when present."""
    if source.kind == "pick":
        if source.region is None:
            raise FaceSourceUnavailable("Pick has no vertex indices. Pick the face again.")
        return source.region
    _, rows, indices = mark_source_rows(root, source, records)
    return indices[rows]


def mark_source_rows(root, source, records):
    """Return the rows in the Mark plane and their indices in the source scan."""
    plane, mask, indices = _mark_region(root, source, records)
    rows = np.flatnonzero(mask)
    if len(np.unique(indices[rows])) != len(rows):
        raise FaceSourceUnavailable("Mark plane has repeated inlier vertex numbers.")
    if source.region is not None:
        rows = rows[np.isin(indices[rows], source.region)]
        if len(rows) != len(source.region):
            raise FaceSourceUnavailable("Saved face vertices no longer belong to this Mark plane.")
    return plane, rows, indices


def _mark_region(root, source, records):
    folder = planes_dir(scan_dir(root, source.scan))
    try:
        plane = read_plane_record(folder, source.plane_id)
    except (ValueError, EOFError) as error:
        raise FaceSourceUnavailable(str(error)) from error
    contents = records[plane.source.resolve()]
    if source.fingerprint and source.fingerprint != content_digest(contents):
        original = original_record_digest(plane.source, MARK_PLANE, contents, PLANE_CONVERSION_ORIGIN)
        if source.fingerprint != original:
            raise FaceSourceUnavailable("Mark plane changed after assignment. Check the assignment in Mark.")
    try:
        region = read_plane_inlier_region(plane)
    except (ValueError, IndexError, EOFError) as error:
        raise FaceSourceUnavailable(str(error)) from error
    if plane.ply is None or region is None:
        raise FaceSourceUnavailable("Mark plane has no saved inlier points")
    indices, mask = region
    return plane, mask, indices
