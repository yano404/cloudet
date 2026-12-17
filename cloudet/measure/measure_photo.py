"""Resolve photographic points and estimate one plane from their correlated observations."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.core.plane import fit_plane_lsq
from cloudet.data.object_faces import unique_photo_names
from cloudet.data.photo_matches import current_matches
from cloudet.measure.constants import DEFAULT_THICKNESS_MM, DEFAULT_THICKNESS_SIGMA_MM
from cloudet.core.block_plane_fit import FaceChart
from cloudet.measure.face_covariance import FaceSourceEstimate, shared_face_errors
from cloudet.measure.sticker_orientation import object_outward, sticker_outward


@dataclass(frozen=True)
class PhotoMeasurements:
    """All resolved points in the solution's frame, with their raw measurement errors."""

    points: dict
    linear: np.ndarray
    covariance: np.ndarray
    columns: dict
    disabled: frozenset
    matches: object
    markers: object


def survey_photo_inputs(snapshot, adjusted, faces, settings, matches, markers):
    """Use the saved pose/point covariance and add independent points outside the adjustment."""
    registration = snapshot.registration
    pose = snapshot.pose
    in_photo_frame = (registration.get("reference") or {}).get("kind") == "photogrammetry"
    if not in_photo_frame:
        return None, shared_face_errors(pose, np.zeros((0, 0)), np.zeros((len(pose.covariance), 0)), {})

    if adjusted is None:
        raise InvalidMeasurement("the photogrammetry solution is missing its photo points or frame")
    if snapshot.photo_cross is None and pose.scan_columns:
        raise InvalidMeasurement("the solution is missing its pose–photo covariance. Adjust again.")
    points = adjusted.coordinates()
    disabled = frozenset(name for name, point in adjusted.points.items() if not point.observation.use)
    assigned = {name for face in faces for name in face.photo if name in points and name not in disabled}
    observed = adjusted.fitted_names
    names = (*observed, *sorted(assigned - set(observed)))
    columns = {name: 3 * index for index, name in enumerate(names)}
    covariance = np.zeros((3 * len(names), 3 * len(names)))
    cross = np.zeros((len(pose.covariance), len(covariance)))
    fitted_size = 3 * len(observed)
    if fitted_size:
        covariance[:fitted_size, :fitted_size] = adjusted.fitted_covariance
        cross[:, :fitted_size] = adjusted.fitted_cross
    for name in names[len(observed):]:
        col = columns[name]
        covariance[col:col + 3, col:col + 3] = (
            adjusted.observations.covariance_of(adjusted.points[name].observation, settings.photogrammetry_sigma_mm))
    shared = shared_face_errors(pose, covariance, cross, columns)
    matches = current_matches(matches, adjusted.observations, markers)
    return PhotoMeasurements(points, adjusted.linear, covariance, columns, disabled, matches, markers), shared


@dataclass(frozen=True)
class PhotoPlane:
    """Photo plane in its initial chart, derived from the points without the sticker thickness."""

    names: tuple[str, ...]
    points: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    center_jacobian: np.ndarray
    normal_jacobian: np.ndarray
    thickness_direction: np.ndarray
    linear: np.ndarray


def _fit_heights(chart, points, covariance, rotation):
    relative = points - chart.origin
    design = np.column_stack((np.ones(len(points)), relative @ chart.axes))
    normal_in_photo = chart.normal @ rotation
    height_matrix = np.kron(np.eye(len(points)), normal_in_photo)
    height_covariance = height_matrix @ covariance @ height_matrix.T
    weights_design = np.linalg.solve(height_covariance, design)
    information = design.T @ weights_design
    gain = np.linalg.solve(information, weights_design.T)
    heights = relative @ chart.normal
    value = gain @ heights
    residuals = heights - design @ value
    weighted_residuals = np.linalg.solve(height_covariance, residuals)
    # A point moves both in height and within the plane. The latter also moves its design row.
    slope_normal = (chart.normal - chart.axes @ value[1:]) @ rotation
    tangent = np.vstack((np.zeros(3), chart.axes.T @ rotation))
    tangent_response = np.linalg.solve(information, tangent)
    derivative = np.hstack([np.outer(gain[:, index], slope_normal) +
                            tangent_response * weighted_residuals[index]
                            for index in range(len(points))])
    return value, derivative


def fit_photo_plane(face, photo, transforms, owner=None, *, compute_backend="auto"):
    """Fit the retained photo points and apply the known sticker correction."""
    names = tuple(name for name in unique_photo_names(face.photo)
                  if name not in face.excluded_photo and name not in photo.disabled)
    missing = sorted(set(names) - photo.points.keys())
    if missing:
        raise InvalidMeasurement("missing photogrammetry point " + ", ".join(missing))
    if len(names) < 3:
        raise InvalidMeasurement("fewer than three retained photogrammetry points")
    points = np.array([photo.points[name] for name in names])
    reference = fit_plane_lsq(points, compute_backend=compute_backend)
    chart = FaceChart.at(points.mean(axis=0), reference.normal)
    columns = [photo.columns[name] + axis for name in names for axis in range(3)]
    covariance = photo.covariance[np.ix_(columns, columns)]
    try:
        value, derivative = _fit_heights(chart, points, covariance, photo.linear)
    except np.linalg.LinAlgError as error:
        raise InvalidMeasurement(str(error)) from error
    normal_raw = chart.normal - chart.axes @ value[1:]
    norm = np.linalg.norm(normal_raw)
    normal = normal_raw / norm
    normal_jacobian = -(np.eye(3) - np.outer(normal, normal)) @ chart.axes @ derivative[1:] / norm
    center = chart.origin + value[0] * chart.normal
    outward = sticker_outward(names, transforms, photo.matches, photo.markers)
    if outward is None and owner is not None:
        owner_points = {name for assigned in owner.faces for name in assigned.photo
                        if name not in assigned.excluded_photo and name not in photo.disabled}
        outward = object_outward(names, owner_points, photo.points)
    if outward is None:
        raise InvalidMeasurement("the direction of the photogrammetry sticker thickness is unknown")
    direction = np.sign(outward @ normal)
    if direction == 0:
        raise InvalidMeasurement("the photogrammetry sticker thickness has no normal direction")
    thickness = direction * DEFAULT_THICKNESS_MM
    center_jacobian = np.outer(chart.normal, derivative[0]) - thickness * normal_jacobian
    return PhotoPlane(names, points, center - thickness * normal, normal, center_jacobian,
                      normal_jacobian, direction * normal, photo.linear)


def photo_source(plane, chart, shared):
    """Re-express the photo plane in the face's chart and keep its pose correlations."""
    value, by_center, by_normal = chart.projection(plane.center, plane.normal)
    jacobian = np.zeros((3, shared.size))
    columns = [shared.photo_columns[name] + axis for name in plane.names for axis in range(3)]
    jacobian[:, columns] = by_center @ plane.center_jacobian + by_normal @ plane.normal_jacobian
    thickness = by_center @ plane.thickness_direction
    return FaceSourceEstimate("photogrammetry", None, value, jacobian, np.zeros((3, 3)),
                              np.outer(thickness, thickness) * DEFAULT_THICKNESS_SIGMA_MM ** 2,
                              point_review=plane)
