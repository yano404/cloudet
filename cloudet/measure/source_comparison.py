"""Compare each observed source to the face it helps estimate."""

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import chi2

from cloudet.core.covariance_numerics import propagate_covariance, propagate_variances
from cloudet.data.survey.investigations import Investigation
from cloudet.measure.constants import DEFAULT_THICKNESS_MM, DEFAULT_THICKNESS_SIGMA_MM
from cloudet.measure.face_covariance import RANK_TOLERANCE, project_shared_errors

SIGNIFICANCE = 0.05  # Flag discrepancies with a two-sided probability below five percent.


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
    investigation: Investigation | None = None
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
    columns = [shared.photo_columns[name] + axis for name in photo.names for axis in range(3)]
    derivative = -design @ face.derivative
    point_columns = np.asarray(columns).reshape(-1, 3)
    derivative[np.arange(len(photo.points))[:, None], point_columns] += direction @ photo.linear
    normal_motion = DEFAULT_THICKNESS_MM * relative * (direction @ photo.normal_jacobian)
    for column, motion in zip(columns, normal_motion):
        derivative[:, column] -= motion
    _, center_derivative, _ = chart.projection(photo.center, photo.normal)
    used_gain = face.gain[:, 3 * index:3 * index + 3]
    thickness_in_face = -used_gain @ center_derivative @ thickness
    thickness_residual = -direction @ thickness - design @ thickness_in_face
    connection, photogrammetry = project_shared_errors(derivative, shared, f"{face.name} photo point", per_row=True)
    variance = connection + photogrammetry
    variance += propagate_variances(design, face.covariance["fit"], f"{face.name} photo point fit")
    variance += (thickness_residual * DEFAULT_THICKNESS_SIGMA_MM) ** 2
    sigmas = np.sqrt(variance)
    return tuple(PhotoPointComparison(name, float(delta), float(sigma), _two_sided(delta, sigma))
                 for name, delta, sigma in zip(photo.names, residuals, sigmas))


def _compare_sources(face, shared):
    if face.gain is None:
        return tuple(SourceComparison(source.label, investigation=Investigation.UNAVAILABLE) for source in face.sources)
    if len(face.sources) == 1:
        source, = face.sources
        points = _photo_points(face, source, 0, shared) if source.point_review is not None else ()
        return (SourceComparison(source.label, investigation=Investigation.ONE_SOURCE, points=points),)
    estimates = np.array([source.value for source in face.sources])
    residuals = estimates - face.value
    fit_blocks = block_diag(*[source.fit for source in face.sources])
    photo_blocks = block_diag(*[source.photo_noise for source in face.sources])
    compared = []
    for index, source in enumerate(face.sources):
        section = _residual_covariance(face, index, shared, fit_blocks, photo_blocks)
        sigma = np.sqrt(np.diag(section))
        residual = residuals[index]
        position_p = _two_sided(residual[0], sigma[0])
        tilt_p = _tilt_probability(residual[1:], section[1:, 1:])
        points = _photo_points(face, source, index, shared) if source.point_review is not None else ()
        investigation = _investigation(index, face.sources, shared, estimates, position_p, tilt_p, points)
        compared.append(SourceComparison(source.label, float(residual[0]), float(sigma[0]), position_p,
                                         tuple(1_000 * residual[1:]), tuple(1_000 * sigma[1:]), tilt_p, investigation, points))
    return tuple(compared)


def _residual_covariance(face, index, shared, fit_blocks, photo_blocks):
    source = face.sources[index]
    location = f"{face.name}/{source.label} residual"
    # Each gain block maps a source to the common plane. Their sum acts as
    # identity on a common displacement, so subtract it at the source level.
    differences = np.vstack([source.derivative - other.derivative for other in face.sources])
    connection, photo = project_shared_errors(face.gain @ differences, shared, location)
    independent = -face.gain
    independent[:, 3 * index:3 * index + 3] += np.eye(3)
    fit = propagate_covariance(independent, fit_blocks, f"{location} fit")
    photo_noise = propagate_covariance(independent, photo_blocks, f"{location} independent photogrammetry")
    return connection + photo + fit + photo_noise


def _flagged(p):
    return p is not None and p < SIGNIFICANCE


def _investigation(index, sources, shared, values, position_p, tilt_p, points):
    source = sources[index]
    scan = source.scan
    if any(point.disagrees for point in points):
        return Investigation.PHOTO_POINTS
    if not (_flagged(position_p) or _flagged(tilt_p)):
        return None
    if scan is None:
        return Investigation.PHOTO_ASSIGNMENTS
    for other, candidate in enumerate(sources):
        if other == index or candidate.scan != scan:
            continue
        derivative = source.derivative[:1] - candidate.derivative[:1]
        connection, photo = project_shared_errors(derivative, shared, f"{source.label}/{candidate.label} height")
        variance = connection.item() + photo.item()
        variance += source.fit[0, 0] + candidate.fit[0, 0] + source.photo_noise[0, 0] + candidate.photo_noise[0, 0]
        if _flagged(_two_sided(values[index, 0] - values[other, 0], sqrt(variance))):
            return Investigation.REGIONS
    return Investigation.REGISTER


def compare_survey(result, face_id=None):
    """Return source discrepancies with their own correlated prediction errors."""
    faces = [face for face in result.faces if face_id is None or face.face_id == face_id]
    if not faces and face_id is not None:
        raise ValueError(f"no face {face_id!r}")
    return [(face, _compare_sources(face, result.shared)) for face in faces]
