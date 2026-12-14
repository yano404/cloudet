"""Resolve measured photo points and their saved joint errors in the adjustment frame."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.calculation_values import (
    FITTED_PHOTO_INPUT_VERSION, VALUE_VERSION, calculation_input_version, fitted_photo_input_version,
)
from cloudet.data.files import capture_reads, content_digest, read_bytes
from cloudet.data.formats import PHOTOGRAMMETRY
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path
from cloudet.data.record_backups import backup_contents
from cloudet.data.records import record_backup_paths
from cloudet.data.registration_files import photogrammetry_placement, registration_identity, registration_provenance
from cloudet.data.solution_catalogue import saved_solution_identity, solution_for_registration
from cloudet.data.solutions import load_solution_entry
from cloudet.data.pose_files import PoseSnapshot
from cloudet.measure.measurement_errors import InvalidMeasurement


@dataclass(frozen=True)
class AdjustedPhotoErrors:
    """One fitted photo point's saved errors in the measured frame."""

    covariance: np.ndarray
    pose_cross: np.ndarray


@dataclass(frozen=True)
class AdjustedPhotoPoint:
    """A measured point, its placed coordinate, and its saved errors if used."""

    observation: PhotoPoint
    placed_xyz: np.ndarray
    fitted: AdjustedPhotoErrors | None


@dataclass(frozen=True)
class AdjustedPhotogrammetry:
    """Placed photo points with the full correlated blocks from their adjustment."""

    observations: PhotoSet
    points: dict[str, AdjustedPhotoPoint]
    linear: np.ndarray
    fitted_names: tuple[str, ...]
    fitted_covariance: np.ndarray | None
    fitted_cross: np.ndarray | None

    def coordinates(self):
        """Return the placed point coordinates indexed by the measured names."""
        return {name: point.placed_xyz for name, point in self.points.items()}


def resolve_adjusted_photogrammetry(project, snapshot: PoseSnapshot) -> AdjustedPhotogrammetry | None:
    """Place current photo points only after verifying the fitted observations."""
    placement = photogrammetry_placement(snapshot.registration)
    if placement is None:
        return None
    path = photogrammetry_path(project)
    try:
        contents = read_bytes(path)
    except FileNotFoundError:
        return None
    photos = load_photogrammetry(project, contents=contents)
    linear, translation = placement
    names = snapshot.photo_names
    if names:
        _verify_fitted_photos(project, snapshot, photos, contents)
    covariance, cross = snapshot.photo_covariance, snapshot.photo_cross
    fitted = {}
    if covariance is not None and cross is not None:
        for index, name in enumerate(names):
            columns = slice(3 * index, 3 * index + 3)
            fitted[name] = AdjustedPhotoErrors(covariance[columns, columns], cross[:, columns])
    points = {
        point.name: AdjustedPhotoPoint(point, linear @ np.asarray(point.xyz, dtype=np.float64) + translation,
                                       fitted.get(point.name))
        for point in photos.points
    }
    return AdjustedPhotogrammetry(photos, points, linear, names, covariance, cross)


def _verify_fitted_photos(project, snapshot, photos, contents):
    fitted_version = snapshot.registration.get(FITTED_PHOTO_INPUT_VERSION)
    if fitted_version is not None:
        if fitted_photo_input_version(photos, snapshot.photo_names) != fitted_version:
            raise InvalidMeasurement("Photo observations used by this adjustment changed. Adjust again.")
        return
    path = photogrammetry_path(project)
    relative = path.relative_to(project).as_posix()
    expected = _saved_photo_version(project, snapshot, relative)
    if not expected:
        raise InvalidMeasurement("The adjustment does not record the photo observations it used. Adjust again.")
    if _matches_version(project, relative, contents, expected):
        return
    for backup in record_backup_paths(path):
        if not backup.is_file():
            continue
        previous = read_bytes(backup)
        archived = backup_contents(backup, PHOTOGRAMMETRY, original=previous)
        saved = archived if expected.startswith(VALUE_VERSION) else previous
        if _matches_version(project, relative, saved, expected):
            original = load_photogrammetry(project, contents=archived)
            if _same_fitted_observations(original, photos, snapshot.photo_names):
                return
    raise InvalidMeasurement("Photo observations used by this adjustment changed. Adjust again.")


def _saved_photo_version(project, snapshot, relative):
    versions = snapshot.registration.get("observation_versions") or {}
    if relative in versions:
        return versions[relative]
    for entry in registration_provenance(project, snapshot.name):
        if entry["path"] == relative and entry.get("present", True):
            return entry["digest"]
    return _catalogued_photo_version(project, snapshot, relative)


def _catalogued_photo_version(project, snapshot, relative):
    name = snapshot.name
    if not name:
        with capture_reads(isolated=True):
            name = solution_for_registration(project, snapshot.registration)
    entry = load_solution_entry(project, name)
    if entry is None:
        return None
    identity = registration_identity(project, snapshot.registration, snapshot.name)
    if saved_solution_identity(project, entry) != identity:
        return None
    version = entry.inputs.get("photogrammetry", {})
    return version.get("sha256") if version.get("path") == relative else None


def _matches_version(project, relative, contents, expected):
    if expected.startswith(VALUE_VERSION):
        return calculation_input_version(project, relative, contents) == expected
    return content_digest(contents) == expected


def _same_fitted_observations(original, current, names):
    for name in names:
        before, after = original.get(name), current.get(name)
        if before is None or after is None or _fitted_observation_values(before, original) != _fitted_observation_values(after, current):
            return False
    return True


def _fitted_observation_values(point, photos):
    inherited = photos.sigma_mm if point.sigma_mm is None and point.covariance is None else None
    return point.use, point.xyz, point.sigma_mm, point.covariance, inherited
