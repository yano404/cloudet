"""Measure how far two fitted planes open over their observed points."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.block_plane_fit import FaceChart, MIN_SURFACE_POINTS, fit_block_plane
from cloudet.core.calculation_errors import CalculationRefused


OPENING_SIGMAS = 2  # Subtract two standard deviations before comparing an opening with a limit.


@dataclass(frozen=True)
class PlaneOpening:
    """The largest height difference and its standard deviation in millimetres."""

    distance_mm: float
    sigma_mm: float

    @property
    def lower_mm(self):
        """Return the opening after subtracting its uncertainty allowance."""
        return self.distance_mm - OPENING_SIGMAS * self.sigma_mm


def plane_opening(first, second):
    """Compare two supported fits at the observed positions of either surface."""
    if min(len(first), len(second)) < MIN_SURFACE_POINTS:
        return None
    try:
        left, right = fit_block_plane(first), fit_block_plane(second)
        if left.covariance is None or right.covariance is None:
            return None
        sign = 1 if left.chart.normal @ right.chart.normal >= 0 else -1
        normal = left.chart.normal + sign * right.chart.normal
        common = FaceChart.at((left.chart.origin + right.chart.origin) / 2, normal / np.linalg.norm(normal))
        return _opening_at_observed_points(common, left, right, first, second)
    except CalculationRefused:
        return None


def _opening_at_observed_points(common, left, right, first, second):
    left_value, left_derivative, _, _ = common.project_chart(left.chart)
    right_value, right_derivative, _, _ = common.project_chart(right.chart)
    delta = left_value - right_value
    left_covariance = left_derivative @ left.covariance @ left_derivative.T
    right_covariance = right_derivative @ right.covariance @ right_derivative.T
    extremes = (_largest_at_points(common, delta, points) for points in (first, second))
    distance, position = max(extremes, key=lambda extreme: extreme[0])
    jacobian = np.r_[1., position]
    variance = jacobian @ (left_covariance + right_covariance) @ jacobian
    return PlaneOpening(distance, float(np.sqrt(max(0., variance))))


def _largest_at_points(chart, delta, points):
    coordinates = (points - chart.origin) @ chart.axes
    heights = np.abs(delta[0] + coordinates @ delta[1:])
    extreme = int(np.argmax(heights))
    return float(heights[extreme]), coordinates[extreme]
