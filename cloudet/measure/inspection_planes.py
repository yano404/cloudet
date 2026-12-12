"""Compare the fits on two measured parts of one surface."""

import numpy as np

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.measure.face_block_fit import FaceChart, fit_block_plane


def split_difference(patch, samples, frame, sigma):
    """Return the height and angle if both parts differ beyond their fit errors."""
    in_patch, outside = [], []
    for points in samples:
        inside = patch.contains(frame.project(points))
        in_patch.append(points[inside])
        outside.append(points[~inside])
    try:
        first, second = (fit_block_plane(np.concatenate(parts)) for parts in (in_patch, outside))
        return _significant_difference(first, second, sigma)
    except (CalculationRefused, ValueError):
        return None


def _significant_difference(first, second, sigma):
    if first.covariance is None or second.covariance is None:
        return None
    left, right = first.chart, second.chart
    agreement = left.normal @ right.normal
    angle = np.arccos(np.clip(abs(agreement), 0.0, 1.0))
    normal = left.normal + (right.normal if agreement >= 0 else -right.normal)
    chart = FaceChart.at((left.origin + right.origin) / 2, normal / np.linalg.norm(normal))
    left_value, left_derivative, _, _ = chart.project_chart(left)
    right_value, right_derivative, _, _ = chart.project_chart(right)
    difference = abs(left_value[0] - right_value[0])
    # The estimates use disjoint point sets. Transport each fit's errors to the same location.
    uncertainty = (left_derivative @ first.covariance @ left_derivative.T +
                   right_derivative @ second.covariance @ right_derivative.T)
    if difference <= sigma * np.sqrt(uncertainty[0, 0]) or angle <= sigma * np.sqrt(np.trace(uncertainty[1:, 1:])):
        return None
    return float(difference), float(angle * 1e3)
