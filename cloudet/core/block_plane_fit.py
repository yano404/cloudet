"""Estimate a face and its local uncertainty from blocks of residuals."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.cell_means import cell_means
from cloudet.core.plane_geometry import inplane_basis
from cloudet.core.plane import Plane, fit_plane_lsq

BLOCK_WIDTH_MM = 50.0  # Width of each square of approximately independent residuals.
SURFACE_CELL_MM = BLOCK_WIDTH_MM / 8  # Width of cells used to compare observed surface coverage.
MIN_SURFACE_POINTS = 500  # Minimum number of original scan vertices supporting a surface.
MIN_POINTS_PER_BLOCK = 50  # Smaller blocks have too little support for a residual mean.
MIN_RELIABLE_BLOCKS = 10  # Flag an estimate with fewer independent residual means.
PLANE_PARAMETERS = 3  # One height and two slopes.
MIN_NORMAL_PROJECTION = 1e-8  # A chart cannot represent a plane nearly parallel to its height axis.


@dataclass(frozen=True)
class FaceChart:
    """Plane parameters are height at the origin and two slopes in its tangent basis."""

    origin: np.ndarray
    normal: np.ndarray
    axes: np.ndarray

    @classmethod
    def at(cls, center, normal):
        return cls(center, normal, np.column_stack(inplane_basis(normal)))

    def plane(self, value):
        normal = self.normal - self.axes @ value[1:]
        return Plane(normal, -normal @ (self.origin + value[0] * self.normal))

    def projection(self, center, normal):
        """Return the parameters and their derivatives with respect to center and normal."""
        denominator = float(normal @ self.normal)
        if abs(denominator) < MIN_NORMAL_PROJECTION:
            raise DegenerateGeometry("source plane has no well-defined height in the face chart")
        relative = center - self.origin
        height = (normal @ relative) / denominator
        slopes = -(normal @ self.axes) / denominator
        by_center = np.vstack((normal / denominator, np.zeros((2, 3))))
        by_normal = np.vstack((relative - height * self.normal,
                               -self.axes.T - slopes[:, None] * self.normal)) / denominator
        return np.r_[height, slopes], by_center, by_normal

    def project_chart(self, source):
        """Express a fitted chart and its parameter derivatives in these axes."""
        value, by_center, by_normal = self.projection(source.origin, source.normal)
        by_parameters = np.column_stack((by_center @ source.normal, -by_normal @ source.axes))
        return value, by_parameters, by_center, by_normal


@dataclass(frozen=True)
class BlockPlane:
    chart: FaceChart
    covariance: np.ndarray | None
    blocks: int
    outline: np.ndarray | None = None


def fit_block_plane(points) -> BlockPlane:
    """Fit all points, then use independent block means to estimate height and tilt covariance."""
    plane = fit_plane_lsq(points)
    centroid = points.mean(axis=0)
    center = centroid - (centroid @ plane.normal + plane.d) * plane.normal
    chart = FaceChart.at(center, plane.normal)
    relative = points - center
    coordinates = relative @ chart.axes
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    corners = np.array((low, (high[0], low[1]), high, (low[0], high[1])))
    outline = chart.origin + corners @ chart.axes.T
    residuals = relative @ chart.normal
    cells = np.floor(coordinates / BLOCK_WIDTH_MM).astype(np.int64)
    _, index = np.unique(cells, axis=0, return_inverse=True)
    means, _ = cell_means(index, (*coordinates.T, residuals), minimum_count=MIN_POINTS_PER_BLOCK)
    num_blocks = len(means)
    if num_blocks <= PLANE_PARAMETERS:
        return BlockPlane(chart, None, num_blocks, outline)

    # Residuals are from one LS plane. Fit their block means about the mean block
    # position, then carry the intercept covariance back to the reported center.
    pivot = means[:, :2].mean(axis=0)
    design = np.column_stack((np.ones(num_blocks), means[:, :2] - pivot))
    if np.linalg.matrix_rank(design) != PLANE_PARAMETERS:
        return BlockPlane(chart, None, num_blocks, outline)
    orthogonal, triangular = np.linalg.qr(design)
    error = means[:, 2] - orthogonal @ (orthogonal.T @ means[:, 2])
    variance = float(error @ error) / (num_blocks - PLANE_PARAMETERS)
    transport = np.eye(PLANE_PARAMETERS)
    transport[0, 1:] = -pivot
    gain = np.linalg.solve(triangular.T, transport.T).T
    return BlockPlane(chart, variance * (gain @ gain.T), num_blocks, outline)
