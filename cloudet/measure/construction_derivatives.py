"""First-order uncertainty propagation through the established geometry operations."""

from dataclasses import dataclass

import numpy as np

from cloudet.measure.differential import (
    DIFFERENTIAL_TOLERANCE, Differential, angle_differential, scalar_magnitude, vector_cross, vector_dot,
    vector_length,
)
from cloudet.measure.geometry import PARALLEL_EPS


@dataclass(frozen=True)
class PlaneDerivative:
    normal: Differential
    offset: Differential

    def aligned(self, plane):
        normal, sign = self.normal.aligned(plane.normal)
        return PlaneDerivative(normal, Differential(np.asarray(plane.d), sign * self.offset.jacobian))

    def matrix(self):
        return np.vstack((self.normal.jacobian, self.offset.jacobian))


@dataclass(frozen=True)
class LineDerivative:
    point: Differential
    direction: Differential

    def aligned(self, line):
        direction, _ = self.direction.aligned(line.direction)
        return LineDerivative(Differential(line.point, self.point.jacobian), direction)

    def matrix(self):
        return np.vstack((self.point.jacobian, self.direction.jacobian))


def _unit(vector):
    return vector / vector_length(vector)


def _through(normal, point):
    normal = _unit(normal)
    return PlaneDerivative(normal, -vector_dot(normal, point))


def _intersect_line_plane(line, plane):
    distance = -(vector_dot(plane.normal, line.point) + plane.offset)
    parameter = distance / vector_dot(plane.normal, line.direction)
    return line.point + parameter * line.direction


def _intersect_planes(planes, point):
    """Differentiate the constraints at the nominal intersection from geometry."""
    normals = [plane.normal.value for plane in planes]
    right = [-plane.normal.jacobian.T @ point - plane.offset.jacobian for plane in planes]
    return Differential(point, np.linalg.solve(np.vstack(normals), np.vstack(right)))


def _plane_from_lines(left, right):
    separation = right.point - left.point
    crossing = vector_cross(left.direction, right.direction)
    if crossing.value @ crossing.value < PARALLEL_EPS:
        if np.max(np.abs(crossing.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
            raise ArithmeticError("line errors can break the parallel-plane construction")
        return _through(vector_cross(left.direction, separation), left.point)
    triple = vector_dot(separation, crossing)
    if np.max(np.abs(triple.jacobian), initial=0) > DIFFERENTIAL_TOLERANCE:
        raise ArithmeticError("line errors can make the two lines skew")
    return _through(crossing, left.point)


def _rotation(angle_deg, axis, vector):
    angle = np.deg2rad(float(angle_deg))
    sine, cosine = np.sin(angle), np.cos(angle)
    return vector * cosine + vector_cross(axis, vector) * sine + axis * vector_dot(axis, vector) * (1 - cosine)


def _rotated_point(point, axis, angle):
    return axis.point + _rotation(angle, axis.direction, point - axis.point)


def _normal_intersection(step, get, anchors):
    source = get(step["source_plane"])
    through = step.get("through")
    if through is not None:
        point = Differential.constant(through, source.normal.jacobian.shape[-1])
    elif step["source_plane"] in anchors:
        anchor = anchors[step["source_plane"]]
        point = anchor - source.normal * (vector_dot(source.normal, anchor) + source.offset)
    else:
        point = -source.normal * source.offset
    return _intersect_line_plane(LineDerivative(point, source.normal), get(step["destination_plane"]))


def _point_step(step, get, anchors, nominal):
    op = step["op"]
    if op == "intersect_three_planes":
        return _intersect_planes([get(step[key]) for key in ("plane_a", "plane_b", "plane_c")], nominal)
    if op == "intersect_line_plane":
        return _intersect_line_plane(get(step["line"]), get(step["plane"]))
    if op == "intersect_normal_plane":
        return _normal_intersection(step, get, anchors)
    if op == "midpoint_line_planes":
        line = get(step["line"])
        ends = [_intersect_line_plane(line, get(step[key])) for key in ("plane_a", "plane_b")]
        return (ends[0] + ends[1]) / 2
    if op == "rotate_point_about_line":
        return _rotated_point(get(step["point"]), get(step["line"]), step["angle_deg"])
    raise ValueError(f"unknown point construction {op!r}")


def _plane_step(step, get):
    op = step["op"]
    if op == "offset":
        plane = get(step["plane"])
        return PlaneDerivative(plane.normal, plane.offset - step["distance_mm"])
    if op == "plane_from_plane_point":
        return _through(get(step["plane"]).normal, get(step["point"]))
    if op == "plane_from_line_point":
        return _through(get(step["line"]).direction, get(step["point"]))
    if op == "plane_from_two_lines":
        return _plane_from_lines(get(step["line_a"]), get(step["line_b"]))
    if op == "rotate_plane_about_line":
        plane, axis = get(step["plane"]), get(step["line"])
        projected = axis.point - plane.normal * (vector_dot(plane.normal, axis.point) + plane.offset)
        normal = _rotation(step["angle_deg"], axis.direction, plane.normal)
        return _through(normal, _rotated_point(projected, axis, step["angle_deg"]))
    raise ValueError(f"unknown plane construction {op!r}")


def _line_step(step, get, nominal):
    op = step["op"]
    if op == "intersect_planes":
        left, right = get(step["plane_a"]), get(step["plane_b"])
        direction = _unit(vector_cross(left.normal, right.normal))
        origin_constraint = PlaneDerivative(direction, Differential.constant(0., direction.jacobian.shape[-1]))
        return LineDerivative(_intersect_planes((left, right, origin_constraint), nominal.point), direction)
    if op == "line_from_point_normal":
        return LineDerivative(get(step["point"]), get(step["plane"]).normal)
    if op == "line_from_two_points":
        start, end = get(step["point_a"]), get(step["point_b"])
        return LineDerivative(start, _unit(end - start))
    if op == "rotate_line_about_line":
        target, axis = get(step["line"]), get(step["axis"])
        return LineDerivative(_rotated_point(target.point, axis, step["angle_deg"]),
                              _rotation(step["angle_deg"], axis.direction, target.direction))
    raise ValueError(f"unknown line construction {op!r}")


def construction_derivative(kind, step, get, anchors, nominal):
    """Differentiate one constructed entity, keeping its nominal value from geometry."""
    if kind == "plane":
        return _plane_step(step, get).aligned(nominal)
    if kind == "line":
        return _line_step(step, get, nominal).aligned(nominal)
    point = _point_step(step, get, anchors, nominal)
    return Differential(nominal, point.jacobian)


def measurement_derivative(spec, get, nominal):
    """Differentiate the distance or acute angle in its reported units."""
    op = spec["op"]
    if op == "distance_points":
        return vector_length(get(spec["point_b"]) - get(spec["point_a"]))
    if op == "distance_point_plane":
        point, plane = get(spec["point"]), get(spec["plane"])
        return scalar_magnitude(vector_dot(plane.normal, point) + plane.offset)
    if op == "distance_point_line":
        point, line = get(spec["point"]), get(spec["line"])
        return vector_length(vector_cross(point - line.point, line.direction))
    if op == "angle_planes":
        left, right = get(spec["plane_a"]).normal, get(spec["plane_b"]).normal
    elif op == "angle_lines":
        left, right = get(spec["line_a"]).direction, get(spec["line_b"]).direction
    elif op == "angle_line_plane":
        left, right = get(spec["line"]).direction, get(spec["plane"]).normal
    else:
        raise ValueError(f"unknown measurement {op!r}")
    sine = vector_length(vector_cross(left, right))
    cosine = scalar_magnitude(vector_dot(left, right))
    return angle_differential(cosine, sine, nominal) if op == "angle_line_plane" else angle_differential(sine, cosine, nominal)
