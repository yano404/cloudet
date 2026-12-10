"""Resolve measured photo points and their saved joint errors in the adjustment frame."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.photogrammetry import PhotoPoint, PhotoSet
from cloudet.data.pose_files import PoseSnapshot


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

    points: dict[str, AdjustedPhotoPoint]
    linear: np.ndarray
    fitted_names: tuple[str, ...]
    fitted_covariance: np.ndarray | None
    fitted_cross: np.ndarray | None

    def coordinates(self):
        """Return the placed point coordinates indexed by the measured names."""
        return {name: point.placed_xyz for name, point in self.points.items()}


def resolve_adjusted_photogrammetry(photos: PhotoSet, snapshot: PoseSnapshot, similarity: dict) -> AdjustedPhotogrammetry:
    """Place the measured points and identify those included in the saved adjustment."""
    linear = float(similarity.get("scale", 1.0)) * np.asarray(similarity["rotation"], dtype=np.float64)
    translation = np.asarray(similarity["translation"], dtype=np.float64)
    names = snapshot.photo_names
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
    return AdjustedPhotogrammetry(points, linear, names, covariance, cross)
