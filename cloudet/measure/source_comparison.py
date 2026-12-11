"""Compare each observed source to the face it helps estimate."""

from dataclasses import dataclass
from enum import Enum
from math import erfc, sqrt

import numpy as np
from scipy.stats import chi2

from cloudet.measure.constants import DEFAULT_THICKNESS_MM, DEFAULT_THICKNESS_SIGMA_MM
from cloudet.measure.face_covariance import RANK_TOLERANCE

SIGNIFICANCE = 0.05  # Flag discrepancies with a two-sided probability below five percent.


class Investigation(Enum):
    """Places to investigate an unexpected source difference."""

    PHOTO_POINTS = "Review the flagged photo points before excluding or moving them."
    PHOTO_ASSIGNMENTS = "Review the photo assignments and the face boundaries."
    REGIONS = "Check the regions and assignments. If the regions differ, split the face with Pick."
    REGISTER = "Open {scan} in Register and check this face's assignment."

    def message(self, scan=None):
        """Use the same wording in saved records and the command-line report."""
        return self.value.format(scan=scan)


def investigation_from_record(advice, scan):
    """Interpret a recorded investigation while preserving the stored wording."""
    return next((reason for reason in Investigation if advice == reason.message(scan)), None)


@dataclass(frozen=True)
class PhotoPointComparison:
    name: str
    difference_mm: float
    sigma_mm: float
    p: float | None

    @property
    def disagrees(self):
        """Whether the photo point differs significantly from its face."""
        return _flagged(self.p)


@dataclass(frozen=True)
class SourceComparison:
    label: str
    difference_mm: float | None = None
    sigma_mm: float | None = None
    position_p: float | None = None
    tilt_mrad: tuple | None = None
    tilt_sigma_mrad: tuple | None = None
    tilt_p: float | None = None
    advice: str = ""
    points: tuple[PhotoPointComparison, ...] = ()

    @property
    def disagrees(self):
        """Whether either prediction test or a photo point flags this source."""
        return _flagged(self.position_p) or _flagged(self.tilt_p) or any(point.disagrees for point in self.points)


def _two_sided(difference, sigma):
    if sigma == 0:
        return None
    return erfc(abs(difference) / (sqrt(2) * sigma))


def _tilt_probability(difference, covariance):
    eigenvalues, directions = np.linalg.eigh((covariance + covariance.T) / 2)
    keep = eigenvalues > max(0, eigenvalues[-1]) * RANK_TOLERANCE
    if not keep.any():
        return None
    projected = difference @ directions[:, keep]
    statistic = np.sum(projected ** 2 / eigenvalues[keep])
    return float(chi2.sf(statistic, int(keep.sum())))


def _photo_points(face, source, index, shared):
    photo = source.point_review
    chart = face.chart
    thickness = photo.thickness_direction
    chart_coordinates = photo.points - DEFAULT_THICKNESS_MM * thickness - chart.origin
    design = np.column_stack((np.ones(len(photo.points)), chart_coordinates @ chart.axes))
    residuals = chart_coordinates @ chart.normal - design @ face.value
    direction = chart.normal - chart.axes @ face.value[1:]

    # Compare points to the plane that includes them. The independent sticker
    # thickness and the pose/point errors occur on both sides of this comparison.
    relative = photo.normal @ thickness
    by_point = np.kron(np.eye(len(photo.points)), direction @ photo.linear)
    by_point -= DEFAULT_THICKNESS_MM * relative * (direction @ photo.normal_jacobian)
    columns = [shared.photo_columns[name] + axis for name in photo.names for axis in range(3)]
    derivative = -design @ face.derivative
    derivative[:, columns] += by_point
    _, center_derivative, _ = chart.projection(photo.center, photo.normal)
    used_gain = face.gain[:, 3 * index:3 * index + 3]
    thickness_in_face = -used_gain @ center_derivative @ thickness
    thickness_residual = -direction @ thickness - design @ thickness_in_face
    variance = np.einsum("ij,jk,ik->i", derivative, shared.combined, derivative)
    variance += np.einsum("ij,jk,ik->i", design, face.covariance["fit"], design)
    variance += (thickness_residual * DEFAULT_THICKNESS_SIGMA_MM) ** 2
    sigmas = np.sqrt(np.maximum(variance, 0))
    return tuple(PhotoPointComparison(name, float(delta), float(sigma), _two_sided(delta, sigma))
                 for name, delta, sigma in zip(photo.names, residuals, sigmas))


def _compare_sources(face, shared):
    if face.gain is None:
        return tuple(SourceComparison(source.label, advice="comparison unavailable") for source in face.sources)
    if len(face.sources) == 1:
        source, = face.sources
        points = _photo_points(face, source, 0, shared) if source.point_review is not None else ()
        return (SourceComparison(source.label, advice="tilt not checked (one source)", points=points),)
    joint = face.source_joint_covariance
    estimates = np.array([source.value for source in face.sources])
    residuals = estimates - face.value
    identity = np.eye(3 * len(face.sources))
    mapping = identity - np.tile(face.gain, (len(face.sources), 1))
    covariance = mapping @ joint @ mapping.T
    compared = []
    for index, source in enumerate(face.sources):
        rows = slice(3 * index, 3 * index + 3)
        section = covariance[rows, rows]
        sigma = np.sqrt(np.maximum(np.diag(section), 0))
        residual = residuals[index]
        position_p = _two_sided(residual[0], sigma[0])
        tilt_p = _tilt_probability(residual[1:], section[1:, 1:])
        points = _photo_points(face, source, index, shared) if source.point_review is not None else ()
        advice = _advice(index, face.sources, joint, estimates, position_p, tilt_p, points)
        compared.append(SourceComparison(source.label, float(residual[0]), float(sigma[0]), position_p,
                                         tuple(1_000 * residual[1:]), tuple(1_000 * sigma[1:]), tilt_p, advice, points))
    return tuple(compared)


def _flagged(p):
    return p is not None and p < SIGNIFICANCE


def _advice(index, sources, joint, values, position_p, tilt_p, points):
    scan = sources[index].scan
    if any(point.disagrees for point in points):
        return Investigation.PHOTO_POINTS.message()
    if not (_flagged(position_p) or _flagged(tilt_p)):
        return ""
    if scan is None:
        return Investigation.PHOTO_ASSIGNMENTS.message()
    for other, candidate in enumerate(sources):
        if other == index or candidate.scan != scan:
            continue
        row, column = 3 * index, 3 * other
        variance = joint[row, row] + joint[column, column] - 2 * joint[row, column]
        if _flagged(_two_sided(values[index, 0] - values[other, 0], sqrt(max(0, variance)))):
            return Investigation.REGIONS.message()
    return Investigation.REGISTER.message(scan)


def compare_survey(result, face_id=None):
    """Return source discrepancies with their own correlated prediction errors."""
    faces = [face for face in result.faces if face_id is None or face.face_id == face_id]
    if not faces and face_id is not None:
        raise ValueError(f"no face {face_id!r}")
    return [(face, _compare_sources(face, result.shared)) for face in faces]
