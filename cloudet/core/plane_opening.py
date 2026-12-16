"""Measure how far two fitted planes open over their observed points."""

from dataclasses import dataclass
from math import atan2

import numpy as np

from cloudet.core.block_plane_fit import BlockPlane, FaceChart, MIN_SURFACE_POINTS, fit_block_plane
from cloudet.core.calculation_errors import CalculationRefused


OPENING_SIGMAS = 2  # Subtract two standard deviations before comparing an opening with a limit.


@dataclass(frozen=True)
class PlaneOpening:
    """The largest height difference and its standard deviation in millimetres."""

    distance_mm: float
    sigma_mm: float
    offset_mm: float = 0.0
    tilt_mrad: float = 0.0

    @property
    def lower_mm(self):
        """Return the opening after subtracting its uncertainty allowance."""
        return self.distance_mm - OPENING_SIGMAS * self.sigma_mm


@dataclass(frozen=True)
class OpeningSurface:
    """The observed points and the fit used to compare a surface."""

    points: np.ndarray
    fit: BlockPlane


def opening_surface(points, *, compute_backend="auto"):
    """Prepare the fit once when the points support an opening estimate."""
    if len(points) < MIN_SURFACE_POINTS:
        return None
    try:
        fit = fit_block_plane(points, compute_backend=compute_backend)
    except CalculationRefused:
        return None
    return OpeningSurface(points, fit) if fit.covariance is not None else None


def plane_opening(first, second, *, compute_backend="auto"):
    """Compare two supported fits at the observed positions of either surface."""
    if min(len(first), len(second)) < MIN_SURFACE_POINTS:
        return None
    return opening_between(opening_surface(first, compute_backend=compute_backend),
                           opening_surface(second, compute_backend=compute_backend))


def opening_between(first, second):
    """Compare previously fitted surfaces over the union of their observed points."""
    if first is None or second is None:
        return None
    left, right = first.fit.chart, second.fit.chart
    sign = 1 if left.normal @ right.normal >= 0 else -1
    normal = left.normal + sign * right.normal
    common = FaceChart.at((left.origin + right.origin) / 2, normal / np.linalg.norm(normal))
    try:
        return _opening_at_observed_points(common, first, second)
    except CalculationRefused:
        return None


def _opening_at_observed_points(common, first, second):
    left_value, left_derivative, _, _ = common.project_chart(first.fit.chart)
    right_value, right_derivative, _, _ = common.project_chart(second.fit.chart)
    delta = left_value - right_value
    left_covariance = left_derivative @ first.fit.covariance @ left_derivative.T
    right_covariance = right_derivative @ second.fit.covariance @ right_derivative.T
    extremes = (_largest_at_points(common, delta, surface.points) for surface in (first, second))
    distance, position = max(extremes, key=lambda extreme: extreme[0])
    jacobian = np.r_[1., position]
    variance = jacobian @ (left_covariance + right_covariance) @ jacobian
    left_normal, right_normal = first.fit.chart.normal, second.fit.chart.normal
    tilt = atan2(np.linalg.norm(np.cross(left_normal, right_normal)), abs(left_normal @ right_normal))
    return PlaneOpening(distance, float(np.sqrt(max(0., variance))), abs(float(delta[0])), tilt * 1e3)


def _largest_at_points(chart, delta, points):
    coordinates = (points - chart.origin) @ chart.axes
    heights = np.abs(delta[0] + coordinates @ delta[1:])
    extreme = int(np.argmax(heights))
    return float(heights[extreme]), coordinates[extreme]
