"""Estimate a face and its local uncertainty from blocks of residuals."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.calculation_errors import DegenerateGeometry
from cloudet.core.cell_means import cell_means, planar_cell_indices
from cloudet.core.plane_geometry import inplane_basis
from cloudet.core.plane import Plane, fit_plane_lsq

BLOCK_WIDTH_MM = 50.0  # Width of each square of approximately independent residuals.
SURFACE_CELL_MM = BLOCK_WIDTH_MM / 8  # Width of cells used to summarize face residuals.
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
        """Build a chart at the given point with axes tangent to the plane."""
        return cls(center, normal, np.column_stack(inplane_basis(normal)))

    def plane(self, value):
        """Convert a height and two slopes in the chart into a plane."""
        normal = self.normal - self.axes @ value[1:]
        return Plane(normal, -normal @ (self.origin + value[0] * self.normal))

    def projection(self, center, normal):
        """Return the parameters and their derivatives with respect to center and normal."""
        denominator = float(normal @ self.normal)
        if abs(denominator) < MIN_NORMAL_PROJECTION:
            raise DegenerateGeometry("source plane has no well-defined height in the face chart")
        displacement = center - self.origin
        height = (normal @ displacement) / denominator
        slopes = -(normal @ self.axes) / denominator
        by_center = np.vstack((normal / denominator, np.zeros((2, 3))))
        by_normal = np.vstack((displacement - height * self.normal,
                               -self.axes.T - slopes[:, None] * self.normal)) / denominator
        return np.r_[height, slopes], by_center, by_normal

    def project_chart(self, source):
        """Express a fitted chart and its parameter derivatives in these axes."""
        value, by_center, by_normal = self.projection(source.origin, source.normal)
        by_parameters = np.column_stack((by_center @ source.normal, -by_normal @ source.axes))
        return value, by_parameters, by_center, by_normal


@dataclass(frozen=True)
class BlockPlane:
    """A fitted face chart and the covariance estimated from its residual blocks."""

    chart: FaceChart
    covariance: np.ndarray | None
    blocks: int
    outline: np.ndarray | None = None


def fit_block_plane(points, *, compute_backend="auto") -> BlockPlane:
    """Fit all points, then use independent block means to estimate height and tilt covariance."""
    plane = fit_plane_lsq(points, compute_backend=compute_backend)
    centroid = points.mean(axis=0)
    plane_center = centroid - (centroid @ plane.normal + plane.d) * plane.normal
    chart = FaceChart.at(plane_center, plane.normal)
    displacements = points - plane_center
    face_coordinates = displacements @ chart.axes
    lower, upper = face_coordinates.min(axis=0), face_coordinates.max(axis=0)
    corners = np.array((lower, (upper[0], lower[1]), upper, (lower[0], upper[1])))
    outline = chart.origin + corners @ chart.axes.T
    residuals = displacements @ chart.normal
    cell_indices = planar_cell_indices(face_coordinates, BLOCK_WIDTH_MM)
    block_means, _ = cell_means(cell_indices, (*face_coordinates.T, residuals), minimum_count=MIN_POINTS_PER_BLOCK)
    block_count = len(block_means)
    if block_count <= PLANE_PARAMETERS:
        return BlockPlane(chart, None, block_count, outline)

    # Residuals are from one LS plane. Fit their block means about the mean block
    # position, then carry the intercept covariance back to the reported center.
    block_center = block_means[:, :2].mean(axis=0)
    design = np.column_stack((np.ones(block_count), block_means[:, :2] - block_center))
    if np.linalg.matrix_rank(design) != PLANE_PARAMETERS:
        return BlockPlane(chart, None, block_count, outline)
    orthogonal, triangular = np.linalg.qr(design)
    block_heights = block_means[:, 2]
    errors = block_heights - orthogonal @ (orthogonal.T @ block_heights)
    variance = float(errors @ errors) / (block_count - PLANE_PARAMETERS)
    shift_to_chart_center = np.eye(PLANE_PARAMETERS)
    shift_to_chart_center[0, 1:] = -block_center
    gain = np.linalg.solve(triangular.T, shift_to_chart_center.T).T
    return BlockPlane(chart, variance * (gain @ gain.T), block_count, outline)
