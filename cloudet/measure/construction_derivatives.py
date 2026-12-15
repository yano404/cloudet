"""First-order uncertainty propagation through the established geometry operations."""

from dataclasses import dataclass

import numpy as np

from cloudet.data.survey.measurement_errors import UndefinedDerivative
from cloudet.measure.differential import (
    DIFFERENTIAL_TOLERANCE, Differential, angle_differential, scalar_magnitude, vector_cross, vector_dot,
    vector_length,
)
from cloudet.measure.geometry import PARALLEL_EPS


@dataclass(frozen=True)
class PlaneDerivative:
    """Derivatives of the unit normal and signed offset of a plane."""

    normal: Differential
    offset: Differential

    def aligned(self, plane):
        """Match the orientation of the nominal plane."""
        normal, sign = self.normal.aligned(plane.normal)
        return PlaneDerivative(normal, Differential(np.asarray(plane.d), sign * self.offset.jacobian))

    def matrix(self):
        """Stack the normal derivatives above the offset derivative."""
        return np.vstack((self.normal.jacobian, self.offset.jacobian))


@dataclass(frozen=True)
class LineDerivative:
    """Derivatives of a point on a line and of its unit direction."""

    point: Differential
    direction: Differential

    def aligned(self, line):
        """Use the nominal line's point and direction convention."""
        direction, _ = self.direction.aligned(line.direction)
        return LineDerivative(Differential(line.point, self.point.jacobian), direction)

    def matrix(self):
        """Stack the point derivatives above the direction derivatives."""
        return np.vstack((self.point.jacobian, self.direction.jacobian))


def unit_direction(vector):
    """Normalize a direction and propagate its Jacobian."""
    return vector / vector_length(vector)


def plane_through_derivative(normal, point):
    """Differentiate the plane through a point with the specified normal."""
    normal = unit_direction(normal)
    return PlaneDerivative(normal, -vector_dot(normal, point))


def line_plane_intersection_derivative(line, plane):
    """Differentiate a line's intersection with a plane."""
    distance = -(vector_dot(plane.normal, line.point) + plane.offset)
    parameter = distance / vector_dot(plane.normal, line.direction)
    return line.point + parameter * line.direction


def plane_intersection_derivative(planes, point):
    """Differentiate the constraints at the nominal intersection from geometry."""
    normals = [plane.normal.value for plane in planes]
    constraint_derivatives = [
        -plane.normal.jacobian.T @ point - plane.offset.jacobian for plane in planes
    ]
    try:
        jacobian = np.linalg.solve(np.vstack(normals), np.vstack(constraint_derivatives))
    except np.linalg.LinAlgError as error:
        raise UndefinedDerivative(str(error)) from error
    return Differential(point, jacobian)


def plane_from_lines_derivative(left, right):
    """Differentiate the plane through two lines where the construction is stable."""
    separation = right.point - left.point
    crossing = vector_cross(left.direction, right.direction)
    if crossing.value @ crossing.value < PARALLEL_EPS:
        if np.max(np.abs(crossing.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
            raise UndefinedDerivative("line errors can break the parallel-plane construction")
        return plane_through_derivative(vector_cross(left.direction, separation), left.point)
    triple = vector_dot(separation, crossing)
    if np.max(np.abs(triple.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
        raise UndefinedDerivative("line errors can make the two lines skew")
    return plane_through_derivative(crossing, left.point)


def rotate_vector_derivative(angle_deg, axis, vector):
    """Rotate a vector about an axis, including the axis uncertainty."""
    angle = np.deg2rad(float(angle_deg))
    sine, cosine = np.sin(angle), np.cos(angle)
    return vector * cosine + vector_cross(axis, vector) * sine + axis * vector_dot(axis, vector) * (1 - cosine)


def rotate_point_derivative(point, axis, angle):
    """Differentiate a rotation about the specified line."""
    return axis.point + rotate_vector_derivative(angle, axis.direction, point - axis.point)


def measurement_derivative(spec, get, nominal):
    """Differentiate the distance or acute angle in its reported units."""
    operation = spec["op"]
    if operation == "distance_points":
        return vector_length(get(spec["point_b"]) - get(spec["point_a"]))
    if operation == "distance_point_plane":
        point, plane = get(spec["point"]), get(spec["plane"])
        return scalar_magnitude(vector_dot(plane.normal, point) + plane.offset)
    if operation == "distance_point_line":
        point, line = get(spec["point"]), get(spec["line"])
        return vector_length(vector_cross(point - line.point, line.direction))
    if operation == "angle_planes":
        left, right = get(spec["plane_a"]).normal, get(spec["plane_b"]).normal
    elif operation == "angle_lines":
        left, right = get(spec["line_a"]).direction, get(spec["line_b"]).direction
    elif operation == "angle_line_plane":
        left, right = get(spec["line"]).direction, get(spec["plane"]).normal
    else:
        raise ValueError(f"unknown measurement {operation!r}")
    sine = vector_length(vector_cross(left, right))
    cosine = scalar_magnitude(vector_dot(left, right))
    if operation == "angle_line_plane":
        return angle_differential(cosine, sine, nominal)
    return angle_differential(sine, cosine, nominal)
