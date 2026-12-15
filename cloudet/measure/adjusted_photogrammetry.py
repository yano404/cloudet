"""Resolve measured photo points and their saved joint errors in the adjustment frame."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.calculation_values import FITTED_PHOTO_INPUT_VERSION, fitted_photo_input_version
from cloudet.data.files import read_bytes
from cloudet.data.photogrammetry import PhotoPoint, PhotoSet, load_photogrammetry, photogrammetry_path
from cloudet.data.registration_files import photogrammetry_placement
from cloudet.data.pose_files import PoseSnapshot
from cloudet.data.survey.measurement_errors import InvalidMeasurement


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
        _verify_fitted_photos(snapshot, photos)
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


def _verify_fitted_photos(snapshot, photos):
    fitted_version = snapshot.registration.get(FITTED_PHOTO_INPUT_VERSION)
    if fitted_version is None:
        raise InvalidMeasurement("The adjustment's fitted photo inputs are unavailable. Run cloudet migrate or Adjust again.")
    if fitted_photo_input_version(photos, snapshot.photo_names) != fitted_version:
        raise InvalidMeasurement("Photo observations used by this adjustment changed. Adjust again.")
