"""Measure how far two planes open in the area observed by both."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.block_plane_fit import FaceChart, MIN_SURFACE_POINTS, SURFACE_CELL_MM, fit_block_plane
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
    """Compare two fits at observed positions in cells occupied by both point sets."""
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


def _shared_points(first, second):
    # Requiring coverage on both sides avoids evaluating the fits across unobserved holes.
    first_cells, second_cells = (np.floor(points / SURFACE_CELL_MM).astype(np.int64)
                                 for points in (first, second))
    lower = np.minimum(first_cells.min(axis=0), second_cells.min(axis=0))
    width = int(max(first_cells[:, 1].max(), second_cells[:, 1].max()) - lower[1] + 1)
    first_keys, second_keys = (((cells - lower) @ np.array([width, 1])) for cells in (first_cells, second_cells))
    common = np.intersect1d(first_keys, second_keys)
    return first[np.isin(first_keys, common)], second[np.isin(second_keys, common)]


def _opening_at_observed_points(common, left, right, first, second):
    first_uv, second_uv = _shared_points((first - common.origin) @ common.axes, (second - common.origin) @ common.axes)
    if min(len(first_uv), len(second_uv)) < MIN_SURFACE_POINTS:
        return None
    left_value, left_derivative, _, _ = common.project_chart(left.chart)
    right_value, right_derivative, _, _ = common.project_chart(right.chart)
    delta = left_value - right_value
    left_covariance = left_derivative @ left.covariance @ left_derivative.T
    right_covariance = right_derivative @ right.covariance @ right_derivative.T
    combined = np.vstack((first_uv, second_uv))
    heights = np.abs(delta[0] + combined @ delta[1:])
    extreme = int(np.argmax(heights))
    jacobian = np.r_[1., combined[extreme]]
    variance = jacobian @ (left_covariance + right_covariance) @ jacobian
    return PlaneOpening(float(heights[extreme]), float(np.sqrt(max(0., variance))))
