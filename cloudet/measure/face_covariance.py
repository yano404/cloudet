"""Correlated combination of source planes and decomposition of their uncertainty."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import block_diag

from cloudet.core.constants import MICROMETRES_PER_MILLIMETRE, MICRORADIANS_PER_RADIAN
from cloudet.data.object_faces import SourceIdentity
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
    """Covariance of pose twists and raw photo points, in one common layout."""

    connection: np.ndarray
    photogrammetry: np.ndarray
    scan_columns: dict
    photo_columns: dict

    @property
    def size(self):
        return len(self.connection)

    @property
    def combined(self):
        return self.connection + self.photogrammetry


def shared_face_errors(pose, photo_covariance, photo_cross, photo_columns):
    """Separate the pose covariance conditional on the photo measurements from their shared effect."""
    columns = sorted({start + axis for start in pose.scan_columns.values() for axis in range(6)})
    pose_covariance = pose.covariance[np.ix_(columns, columns)]
    cross = photo_cross[columns]
    # The saved cross covariance is with photo measurement errors, not independent draws.
    # The conditional pose covariance and the covariance predicted by those errors sum to the original.
    predicted = cross @ np.linalg.solve(photo_covariance, cross.T) if len(photo_covariance) else pose_covariance * 0
    connection = block_diag(pose_covariance - predicted, np.zeros_like(photo_covariance))
    photogrammetry = np.block([[predicted, cross], [cross.T, photo_covariance]])
    return SharedFaceErrors((connection + connection.T) / 2, (photogrammetry + photogrammetry.T) / 2,
                            {scan: columns.index(column) for scan, column in pose.scan_columns.items()},
                            {name: len(columns) + column for name, column in photo_columns.items()})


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
    independent_photo_covariance: np.ndarray | None = None


def _source_covariance(sources, shared):
    """Joint covariance of all source heights and slopes, including off-diagonal blocks."""
    jacobian = np.vstack([source.derivative for source in sources])
    independent = block_diag(*[source.fit + source.photo_noise for source in sources])
    return jacobian @ shared.combined @ jacobian.T + independent


def covariance_parts_of_source(source, shared):
    """Each source's height and slope covariance in the reported face chart."""
    jacobian = source.derivative
    connection = jacobian @ shared.connection @ jacobian.T
    photo = jacobian @ shared.photogrammetry @ jacobian.T + source.photo_noise
    total = None if source.fit is None else connection + photo + source.fit
    return dict(combined=total, connection=connection, fit=source.fit, photogrammetry=photo)


def _shared_gain(covariance, values):
    """Fit one common value, retaining exact constraints when the covariance is singular."""
    variances = np.diag(covariance).reshape(-1, 3)
    scales = np.sqrt(np.maximum(variances.max(axis=0), 0))
    scales[scales == 0] = 1
    scales_all = np.tile(scales, len(variances))
    scaled = covariance / np.outer(scales_all, scales_all)
    eig, directions = np.linalg.eigh((scaled + scaled.T) / 2)
    threshold = RANK_TOLERANCE * max(1, eig[-1])
    if eig[0] < -threshold:
        raise InvalidMeasurement("source covariance is not positive semidefinite")

    design = np.tile(np.eye(3), (len(variances), 1))
    noisy = eig > threshold
    whiten = directions[:, noisy].T / np.sqrt(eig[noisy, None])
    exact = directions[:, ~noisy].T
    constraint = exact @ design
    left, singular, right = np.linalg.svd(constraint, full_matrices=True)
    rank = np.count_nonzero(singular > RANK_TOLERANCE)
    particular = (right[:rank].T / singular[:rank]) @ left[:, :rank].T @ exact
    free = right[rank:].T
    residue = np.eye(len(values)) - design @ particular
    gain = particular + free @ np.linalg.pinv(whiten @ design @ free) @ whiten @ residue
    if np.max(np.abs(exact @ (np.eye(len(values)) - design @ gain) @ (values / scales_all)), initial=0) > RANK_TOLERANCE:
        raise InvalidMeasurement("exact source constraints disagree")
    return gain * scales[:, None] / scales_all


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
    fit = gain @ block_diag(*[source.fit for source in sources]) @ gain.T
    photo_noise = gain @ block_diag(*[source.photo_noise for source in sources]) @ gain.T
    error = face.assumed_error_mm
    covariance = {
        "connection": derivative @ shared.connection @ derivative.T,
        "fit": fit,
        "photogrammetry": derivative @ shared.photogrammetry @ derivative.T + photo_noise,
        "assumed_error": np.diag([0 if error is None else error ** 2, 0., 0.]),
    }
    covariance["combined"] = sum(covariance.values())
    return replace(result, value=gain @ values, derivative=derivative, covariance=covariance, gain=gain,
                   source_joint_covariance=source_joint, independent_photo_covariance=photo_noise)



def assembly_covariance_parts(faces, shared):
    """Combine the fitted faces' shared responses and independent covariance parts."""
    derivative = np.vstack([face.derivative for face in faces])
    parts = {
        "connection": derivative @ shared.connection @ derivative.T,
        "fit": block_diag(*[face.covariance["fit"] for face in faces]),
        "photogrammetry": (derivative @ shared.photogrammetry @ derivative.T
                           + block_diag(*[face.independent_photo_covariance for face in faces])),
    }
    if any(face.assumed_error_mm is not None for face in faces):
        parts["assumed_error"] = block_diag(*[face.covariance["assumed_error"] for face in faces])
    return parts
