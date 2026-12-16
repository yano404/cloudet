"""Correlated combination of source planes and decomposition of their uncertainty."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import block_diag

from cloudet.core.conditional_covariance import conditional_covariance
from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE, MICRORADIANS_PER_RADIAN
from cloudet.core.covariance_numerics import (
    DerivativeComposition, compose_derivatives, prepare_derivative_composition, propagate_covariance, propagate_variances,
)
from cloudet.data.object_faces import SourceIdentity
from cloudet.data.pose_files import validate_covariance
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.core.block_plane_fit import FaceChart

RANK_TOLERANCE = 1e-10  # Relative tolerance after putting height and slope on comparable scales.
FACE_COMPONENTS = ("combined", "connection", "fit", "photogrammetry", "assumed_error")


def face_standard_errors(covariance):
    """Return height uncertainty in µm and tangent tilt uncertainties in µrad."""
    if covariance is None:
        return None
    height, tilt_u, tilt_v = np.sqrt(np.maximum(np.diag(covariance), 0))
    return (height * MICROMETRES_PER_MILLIMETRE,
            tilt_u * MICRORADIANS_PER_RADIAN, tilt_v * MICRORADIANS_PER_RADIAN)


@dataclass(frozen=True)
class SharedFaceErrors:
    """Conditional pose covariance and the response to the raw photo errors."""

    connection: np.ndarray
    photo_covariance: np.ndarray
    photo_to_pose: np.ndarray
    scan_columns: dict
    photo_columns: dict

    @property
    def size(self):
        """Return the number of pose and photo coordinates in the shared layout."""
        return len(self.connection) + len(self.photo_covariance)


@dataclass(frozen=True)
class SharedErrorResponse:
    """A response and the original covariance for the same selected coordinates."""

    derivative: np.ndarray
    covariance: np.ndarray
    composition: DerivativeComposition | None = None


def shared_face_errors(pose, photo_covariance, photo_cross, photo_columns):
    """Separate the pose covariance conditional on the photo measurements from their shared effect."""
    pose_columns = sorted({start + axis for start in pose.scan_columns.values() for axis in range(6)})
    pose_covariance = pose.covariance[np.ix_(pose_columns, pose_columns)]
    pose_photo_cross = photo_cross[pose_columns]
    photo_to_pose, connection = conditional_covariance(
        pose_covariance, pose_photo_cross, photo_covariance, "conditional pose covariance", validate=validate_covariance,
    )
    return SharedFaceErrors(connection, photo_covariance, photo_to_pose,
                            {scan: pose_columns.index(column) for scan, column in pose.scan_columns.items()},
                            {name: len(pose_columns) + column for name, column in photo_columns.items()})


@dataclass(frozen=True)
class FaceSourceEstimate:
    """A source on the common face chart and its response to one shared input vector."""

    label: str
    scan: str | None
    value: np.ndarray
    derivative: np.ndarray
    fit: np.ndarray | None
    photo_noise: np.ndarray
    blocks: int | None = None
    point_review: object = None
    outline: np.ndarray | None = None
    members: tuple[SourceIdentity, ...] = ()


@dataclass(frozen=True)
class MeasuredFace:
    """Face estimate and the independent and shared errors used to obtain it."""

    face_id: str
    name: str
    chart: FaceChart | None
    sources: tuple[FaceSourceEstimate, ...]
    warnings: tuple[str, ...]
    assumed_error_mm: float | None = None
    value: np.ndarray | None = None
    derivative: np.ndarray | None = None
    covariance: dict | None = None
    gain: np.ndarray | None = None
    source_joint_covariance: np.ndarray | None = None


def _source_covariance(sources, shared):
    """Joint covariance of all source heights and slopes, including off-diagonal blocks."""
    jacobian = np.vstack([source.derivative for source in sources])
    connection, photo = project_shared_errors(jacobian, shared, "source combination")
    independent = block_diag(*[source.fit + source.photo_noise for source in sources])
    return connection + photo + independent


def project_shared_errors(derivative, shared, location, *, per_row=False):
    """Propagate pose errors and the composed response to the original photo errors."""
    pose, photo_derivative, pose_columns, response = _shared_responses(derivative, shared)
    has_response = np.any(response)

    def photo_response(rows):
        return compose_derivatives(pose[rows][:, pose_columns], response, f"{location} photo response",
                                   direct=photo_derivative[rows])

    if per_row:
        connection = propagate_variances(pose, shared.connection, f"{location} connection")
        photo = propagate_variances(photo_derivative, shared.photo_covariance, f"{location} photogrammetry",
                                    derivative_rows=photo_response if has_response else None)
    else:
        connection = project_selected_covariance(pose, shared.connection, f"{location} connection")
        response_to_photo = photo_response(slice(None)) if has_response else photo_derivative
        photo = project_selected_covariance(response_to_photo, shared.photo_covariance, f"{location} photogrammetry")
    return connection, photo


def shared_error_basis(derivative, shared, location):
    """Keep the composed response and its original covariance for each error source."""
    pose, photo, pose_columns, response = _shared_responses(derivative, shared)
    connection = SharedErrorResponse(*_select_covariance(pose, shared.connection))
    if np.any(response):
        composition, columns = prepare_derivative_composition(
            pose[:, pose_columns], response, photo, f"{location} photo response",
        )
        photogrammetry = SharedErrorResponse(composition.value, shared.photo_covariance[np.ix_(columns, columns)],
                                             composition)
    else:
        photogrammetry = SharedErrorResponse(*_select_covariance(photo, shared.photo_covariance))
    return connection, photogrammetry


def _shared_responses(derivative, shared):
    pose_size = len(shared.connection)
    pose = derivative[:, :pose_size]
    photo_derivative = derivative[:, pose_size:]
    pose_columns = np.flatnonzero(np.any(pose, axis=0))
    return pose, photo_derivative, pose_columns, shared.photo_to_pose[pose_columns]


def _select_covariance(derivative, covariance):
    columns = np.flatnonzero(np.any(derivative, axis=0))
    return derivative[:, columns], covariance[np.ix_(columns, columns)]


def project_selected_covariance(derivative, covariance, location):
    """Project only coordinates with nonzero responses to the output."""
    selected_derivative, selected_covariance = _select_covariance(derivative, covariance)
    return propagate_covariance(selected_derivative, selected_covariance, location)


def covariance_parts_of_source(source, shared):
    """Each source's height and slope covariance in the reported face chart."""
    connection, photo = project_shared_errors(source.derivative, shared, source.label)
    photo = photo + source.photo_noise
    total = None if source.fit is None else connection + photo + source.fit
    return dict(combined=total, connection=connection, fit=source.fit, photogrammetry=photo)


def _shared_gain(covariance, values):
    """Fit one common value, retaining exact constraints when the covariance is singular."""
    variances = np.diag(covariance).reshape(-1, 3)
    scales = np.sqrt(np.maximum(variances.max(axis=0), 0))
    scales[scales == 0] = 1
    source_scales = np.tile(scales, len(variances))
    scaled_covariance = covariance / np.outer(source_scales, source_scales)
    eigenvalues, directions = np.linalg.eigh((scaled_covariance + scaled_covariance.T) / 2)
    threshold = RANK_TOLERANCE * max(1, eigenvalues[-1])
    if eigenvalues[0] < -threshold:
        raise InvalidMeasurement("source covariance is not positive semidefinite")

    design = np.tile(np.eye(3), (len(variances), 1))
    noisy = eigenvalues > threshold
    whitening = directions[:, noisy].T / np.sqrt(eigenvalues[noisy, None])
    exact_directions = directions[:, ~noisy].T
    constraint = exact_directions @ design
    left_vectors, singular_values, right_vectors = np.linalg.svd(constraint, full_matrices=True)
    rank = np.count_nonzero(singular_values > RANK_TOLERANCE)
    particular = (right_vectors[:rank].T / singular_values[:rank]) @ left_vectors[:, :rank].T @ exact_directions
    free_directions = right_vectors[rank:].T
    remaining = np.eye(len(values)) - design @ particular
    gain = particular + free_directions @ np.linalg.pinv(whitening @ design @ free_directions) @ whitening @ remaining
    exact_residuals = exact_directions @ (np.eye(len(values)) - design @ gain) @ (values / source_scales)
    if np.max(np.abs(exact_residuals), initial=0) > RANK_TOLERANCE:
        raise InvalidMeasurement("exact source constraints disagree")
    return gain * scales[:, None] / source_scales


def combine_face(face, chart, sources, warnings, shared):
    """Estimate a common plane and carry each covariance part through the same gain."""
    result = MeasuredFace(face.id, face.name, chart, tuple(sources), tuple(warnings), face.assumed_error_mm)
    if not sources or any(source.fit is None for source in sources):
        return result
    values = np.concatenate([source.value for source in sources])
    try:
        source_joint = _source_covariance(sources, shared)
        gain = _shared_gain(source_joint, values)
    except InvalidMeasurement as error:
        return replace(result, warnings=(*result.warnings, str(error)))
    derivative = gain @ np.vstack([source.derivative for source in sources])
    fit = propagate_covariance(gain, block_diag(*[source.fit for source in sources]), f"{face.name} fit")
    photo_noise = propagate_covariance(gain, block_diag(*[source.photo_noise for source in sources]),
                                       f"{face.name} independent photogrammetry")
    connection, photo = project_shared_errors(derivative, shared, face.name)
    assumed_error = face.assumed_error_mm
    covariance = {
        "connection": connection,
        "fit": fit,
        "photogrammetry": photo + photo_noise,
        "assumed_error": np.diag([0 if assumed_error is None else assumed_error ** 2, 0., 0.]),
    }
    covariance["combined"] = sum(covariance.values())
    return replace(result, value=gain @ values, derivative=derivative, covariance=covariance, gain=gain,
                   source_joint_covariance=source_joint)
