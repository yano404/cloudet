"""Read the immutable point rows attached to one measured face source."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.data.files import content_digest
from cloudet.data.object_faces import Source, SourceIdentity
from cloudet.data.survey.source_vertices import FaceSourceUnavailable, mark_source_rows, recorded_source_vertices
from cloudet.data.survey.measurement_errors import InvalidMeasurement


def read_source_points(root, source, clouds, records):
    """Read the selected original scan points and check Mark references."""
    cloud, rows, _ = _source_coordinates(root, source, clouds, records)
    return _read_vertices(cloud, rows)


@dataclass(frozen=True)
class FaceFitPoints:
    """One fit's original vertex rows and the assigned sources contributing them."""

    sources: tuple[Source, ...]
    vertices: np.ndarray
    points: np.ndarray

    @property
    def source_scan(self):
        """The scan that supplied these vertices."""
        return self.sources[0].scan

    @property
    def fit_label(self):
        """Name all assigned sources represented by this fit."""
        return " + ".join(source.label() for source in self.sources)

    @property
    def identities(self):
        """Identify every assignment represented by these points."""
        return tuple(SourceIdentity.attached(source) for source in self.sources)


def load_fit_points(root, sources, clouds, records, on_error, *, combine=True):
    """Read each assignment, uniting overlap when the recorded fit calls for it."""
    samples = []
    for source in sources:
        try:
            cloud, rows, vertices = _source_coordinates(root, source, clouds, records)
            samples.append(FaceFitPoints((source,), vertices, _read_vertices(cloud, rows)))
        except (OSError, InvalidMeasurement) as error:
            on_error(source, error)
    return _combined_samples(samples) if combine else samples


def _combined_samples(samples):
    groups = []
    for sample in samples:
        overlapping = {
            index for index, group in enumerate(groups)
            if group[0].source_scan == sample.source_scan and any(np.intersect1d(member.vertices, sample.vertices).size for member in group)
        }
        if not overlapping:
            groups.append([sample])
            continue
        joined = [sample, *(member for index in sorted(overlapping) for member in groups[index])]
        first = min(overlapping)
        groups = [group for index, group in enumerate(groups) if index not in overlapping]
        groups.insert(first, joined)

    return [members[0] if len(members) == 1 else _union_points(members) for members in groups]


def _union_points(samples):
    ordered = sorted(samples, key=lambda sample: (sample.fit_label, sample.sources[0].plane_id or 0))
    vertices, positions = np.unique(np.concatenate([sample.vertices for sample in ordered]), return_index=True)
    points = np.concatenate([sample.points for sample in ordered])[positions]
    sources = tuple(sample.sources[0] for sample in ordered)
    return FaceFitPoints(sources, vertices, points)


def _source_coordinates(root, source, clouds, records):
    if source.kind == "mark":
        try:
            plane, rows, indices = mark_source_rows(root, source, records)
        except FaceSourceUnavailable as error:
            raise InvalidMeasurement(str(error)) from error
        return plane.ply, rows, indices[rows]
    if source.region is None:
        raise InvalidMeasurement("Pick has no vertex indices. Pick the face again.")
    cloud = clouds.get(source.scan)
    if cloud is None:
        raise InvalidMeasurement(f"scan {source.scan!r} is not available for this Pick")
    return cloud, source.region, source.region


def _read_vertices(cloud, rows):
    try:
        return read_ply_xyz_rows(cloud, rows)
    except IndexError as error:
        raise InvalidMeasurement(str(error)) from error


def points_digest(points):
    """Identify the numeric point rows used by the plane fit."""
    return content_digest(memoryview(np.ascontiguousarray(points, dtype="<f8")).cast("B"))


def source_vertex_numbers(root, source, records):
    """Return the original vertices that determine one assigned source."""
    try:
        return recorded_source_vertices(root, source, records)
    except FaceSourceUnavailable as error:
        raise InvalidMeasurement(str(error)) from error
