"""Build geometry entities from recipe construction steps."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from enum import Enum, auto
from typing import Any
import numpy as np
from cloudet.data.survey.frame_ids import ALIGNED_ORIGIN_ID, is_aligned_id
from cloudet.data.survey.measurement_errors import InvalidMeasurement, UnknownGeometry, WrongGeometryKind
from cloudet.measure.geometry import (
    Line,
    intersect_line_plane,
    intersect_normal_plane,
    intersect_planes,
    intersect_three_planes,
    line_from_point_normal,
    line_from_two_points,
    offset_plane,
    plane_from_line_point,
    plane_from_plane_point,
    plane_from_two_lines,
    project_point_to_plane,
    rotate_line_about_line,
    rotate_plane_about_line,
    rotate_point_about_line,
)
from cloudet.measure.frame import is_aligned_axis_id, is_aligned_origin_id, is_aligned_plane_id
from cloudet.core.plane import Plane
from cloudet.data.schema import plane_to_json
from cloudet.measure.construction_derivatives import (
    LineDerivative, PlaneDerivative, line_plane_intersection_derivative,
    plane_from_lines_derivative, plane_intersection_derivative, plane_through_derivative,
    rotate_point_derivative, rotate_vector_derivative, unit_direction,
)
from cloudet.measure.differential import Differential, vector_cross, vector_dot
from cloudet.data.survey.ops import CONSTRUCTION_BY_OP


@dataclass
class GeometryEntity:
    """Geometry and its recorded construction metadata."""

    kind: str  # plane | line | point
    value: Any
    record: dict


class AnchorKind(Enum):
    POINT = auto()
    MIDPOINT = auto()
    INHERITED = auto()
    ALIGNED_ORIGIN = auto()
    LINE_POINT = auto()


@dataclass(frozen=True)
class ConstructionAnchor:
    """The reference point chosen for one construction, before evaluating its derivative."""

    kind: AnchorKind
    identity: str
    second: str | None = None


def _require_plane(
    store: dict[str, GeometryEntity],
    key: str,
    *,
    where: str,
    extra_planes: dict[str, Plane] | None = None,
) -> Plane:
    extra_planes = extra_planes or {}
    if is_aligned_plane_id(key):
        plane = extra_planes.get(key)
        if plane is None:
            raise InvalidMeasurement(f"{where}: {key} needs FRAME axis and origin")
        return plane
    ent = store.get(key)
    if ent is None:
        raise UnknownGeometry(f"{where}: unknown id {key!r}")
    if ent.kind != "plane":
        raise WrongGeometryKind(f"{where}: {key!r} is a {ent.kind}, expected plane")
    return ent.value


def _require_line(
    store: dict[str, GeometryEntity],
    key: str,
    *,
    where: str,
    extra_lines: dict[str, Line] | None = None,
) -> Line:
    extra_lines = extra_lines or {}
    if is_aligned_axis_id(key):
        line = extra_lines.get(key)
        if line is None:
            raise InvalidMeasurement(f"{where}: {key} needs FRAME axis and origin")
        return line
    ent = store.get(key)
    if ent is None:
        raise UnknownGeometry(f"{where}: unknown id {key!r}")
    if ent.kind != "line":
        raise WrongGeometryKind(f"{where}: {key!r} is a {ent.kind}, expected line")
    return ent.value


def _require_point(
    store: dict[str, GeometryEntity],
    key: str,
    *,
    where: str,
    extra_points: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    extra_points = extra_points or {}
    if is_aligned_origin_id(key):
        pt = extra_points.get(key)
        if pt is None:
            raise InvalidMeasurement(f"{where}: {key} needs FRAME axis and origin")
        return np.asarray(pt, dtype=np.float64).reshape(3)
    ent = store.get(key)
    if ent is None:
        raise UnknownGeometry(f"{where}: unknown id {key!r}")
    if ent.kind != "point":
        raise WrongGeometryKind(f"{where}: {key!r} is a {ent.kind}, expected point")
    return np.asarray(ent.value, dtype=np.float64).reshape(3)


def _store_entity(store: dict[str, GeometryEntity], entity_id: str, kind: str, value: Any, record: dict) -> None:
    """Store one entity without replacing existing geometry."""
    if entity_id in store:
        raise InvalidMeasurement(f"duplicate id {entity_id!r}")
    store[entity_id] = GeometryEntity(kind=kind, value=value, record=record)


@dataclass(frozen=True)
class _Operands:
    plane: Callable
    line: Callable
    point: Callable
    anchors: dict


def _offset(step, operands):
    parent = step["plane"]
    distance = step["distance_mm"]
    value = offset_plane(operands.plane(parent), distance)
    return value, {"provenance": "offset", "parents": parent, "distance_mm": distance}


def _offset_derivative(step, get, anchors, nominal):
    plane = get(step["plane"])
    return PlaneDerivative(plane.normal, plane.offset - step["distance_mm"])


def _intersect_planes(step, operands):
    parents = [step["plane_a"], step["plane_b"]]
    value = intersect_planes(*(operands.plane(parent) for parent in parents))
    return value, {"provenance": "intersection", "parents": parents}


def _intersect_planes_derivative(step, get, anchors, nominal):
    first, second = get(step["plane_a"]), get(step["plane_b"])
    direction = unit_direction(vector_cross(first.normal, second.normal))
    origin_constraint = PlaneDerivative(direction, Differential.constant(0., direction.jacobian.shape[-1]))
    point = plane_intersection_derivative((first, second, origin_constraint), nominal.point)
    return LineDerivative(point, direction)


def _intersect_three_planes(step, operands):
    parents = [step[key] for key in ("plane_a", "plane_b", "plane_c")]
    value = intersect_three_planes(*(operands.plane(parent) for parent in parents))
    return value, {"provenance": "intersection", "parents": parents}


def _intersect_three_planes_derivative(step, get, anchors, nominal):
    return plane_intersection_derivative([get(step[key]) for key in ("plane_a", "plane_b", "plane_c")], nominal)


def _intersect_line_plane(step, operands):
    line, plane = step["line"], step["plane"]
    value = intersect_line_plane(operands.line(line), operands.plane(plane))
    return value, {"provenance": "intersection", "parents": [line, plane]}


def _intersect_line_plane_derivative(step, get, anchors, nominal):
    return line_plane_intersection_derivative(get(step["line"]), get(step["plane"]))


def _normal_intersection_origin(step, anchor_for, explicit, project):
    through = step.get("through")
    if through is not None:
        return explicit(through)
    anchor = anchor_for(step["source_plane"])
    return project(anchor) if anchor is not None else None


def _intersect_normal_plane(step, operands):
    source_id, destination_id = step["source_plane"], step["destination_plane"]
    source = operands.plane(source_id)
    origin = _normal_intersection_origin(step, operands.anchors.get, np.asarray,
                                         lambda anchor: project_point_to_plane(anchor, source))
    value = intersect_normal_plane(source, operands.plane(destination_id), through=origin)
    metadata = {"provenance": "intersection", "parents": [source_id, destination_id], "op": step["op"]}
    if step.get("through") is not None:
        metadata["through"] = np.asarray(origin, dtype=np.float64).tolist()
    return value, metadata


def _intersect_normal_plane_derivative(step, get, anchor_for, nominal):
    source = get(step["source_plane"])
    origin = _normal_intersection_origin(
        step, anchor_for, lambda point: Differential.constant(point, source.normal.jacobian.shape[-1]),
        lambda anchor: anchor - source.normal * (vector_dot(source.normal, anchor) + source.offset),
    )
    if origin is None:
        origin = -source.normal * source.offset
    return line_plane_intersection_derivative(LineDerivative(origin, source.normal), get(step["destination_plane"]))


def _line_from_point_normal(step, operands):
    point, plane = step["point"], step["plane"]
    value = line_from_point_normal(operands.point(point), operands.plane(plane))
    return value, {"provenance": "constructed", "parents": [point, plane], "op": step["op"]}


def _line_from_point_normal_derivative(step, get, anchors, nominal):
    return LineDerivative(get(step["point"]), get(step["plane"]).normal)


def _line_from_two_points(step, operands):
    first, second = step["point_a"], step["point_b"]
    value = line_from_two_points(operands.point(first), operands.point(second))
    return value, {"provenance": "constructed", "parents": [first, second], "op": step["op"]}


def _line_from_two_points_derivative(step, get, anchors, nominal):
    first, second = get(step["point_a"]), get(step["point_b"])
    return LineDerivative(first, unit_direction(second - first))


def _midpoint_line_planes(step, operands):
    line_id, first_id, second_id = step["line"], step["plane_a"], step["plane_b"]
    line = operands.line(line_id)
    first = intersect_line_plane(line, operands.plane(first_id))
    second = intersect_line_plane(line, operands.plane(second_id))
    value = 0.5 * (first + second)
    return value, {"provenance": "constructed", "parents": [line_id, first_id, second_id], "op": step["op"],
                   "ends": [np.asarray(first, dtype=np.float64).tolist(), np.asarray(second, dtype=np.float64).tolist()]}


def _midpoint_line_planes_derivative(step, get, anchors, nominal):
    line = get(step["line"])
    ends = [line_plane_intersection_derivative(line, get(step[key])) for key in ("plane_a", "plane_b")]
    return (ends[0] + ends[1]) / 2


def _plane_from_plane_point(step, operands):
    plane, point = step["plane"], step["point"]
    value = plane_from_plane_point(operands.plane(plane), operands.point(point))
    return value, {"provenance": "constructed", "parents": [plane, point], "op": step["op"]}


def _plane_from_plane_point_derivative(step, get, anchors, nominal):
    return plane_through_derivative(get(step["plane"]).normal, get(step["point"]))


def _plane_from_line_point(step, operands):
    line, point = step["line"], step["point"]
    value = plane_from_line_point(operands.line(line), operands.point(point))
    return value, {"provenance": "constructed", "parents": [line, point], "op": step["op"]}


def _plane_from_line_point_derivative(step, get, anchors, nominal):
    return plane_through_derivative(get(step["line"]).direction, get(step["point"]))


def _plane_from_two_lines(step, operands):
    first, second = step["line_a"], step["line_b"]
    value = plane_from_two_lines(operands.line(first), operands.line(second))
    return value, {"provenance": "constructed", "parents": [first, second], "op": step["op"]}


def _plane_from_two_lines_derivative(step, get, anchors, nominal):
    return plane_from_lines_derivative(get(step["line_a"]), get(step["line_b"]))


def _rotate_plane_about_line(step, operands):
    plane, axis = step["plane"], step["line"]
    angle = step["angle_deg"]
    value = rotate_plane_about_line(operands.plane(plane), operands.line(axis), angle)
    return value, {"provenance": "constructed", "parents": [plane, axis], "op": step["op"], "angle_deg": angle}


def _rotate_plane_about_line_derivative(step, get, anchors, nominal):
    plane, axis = get(step["plane"]), get(step["line"])
    projected = axis.point - plane.normal * (vector_dot(plane.normal, axis.point) + plane.offset)
    normal = rotate_vector_derivative(step["angle_deg"], axis.direction, plane.normal)
    return plane_through_derivative(normal, rotate_point_derivative(projected, axis, step["angle_deg"]))


def _rotate_point_about_line(step, operands):
    point, axis = step["point"], step["line"]
    angle = step["angle_deg"]
    value = rotate_point_about_line(operands.point(point), operands.line(axis), angle)
    return value, {"provenance": "constructed", "parents": [point, axis], "op": step["op"], "angle_deg": angle}


def _rotate_point_about_line_derivative(step, get, anchors, nominal):
    return rotate_point_derivative(get(step["point"]), get(step["line"]), step["angle_deg"])


def _rotate_line_about_line(step, operands):
    line, axis = step["line"], step["axis"]
    angle = step["angle_deg"]
    value = rotate_line_about_line(operands.line(line), operands.line(axis), angle)
    return value, {"provenance": "constructed", "parents": [line, axis], "op": step["op"], "angle_deg": angle}


def _rotate_line_about_line_derivative(step, get, anchors, nominal):
    line, axis = get(step["line"]), get(step["axis"])
    return LineDerivative(rotate_point_derivative(line.point, axis, step["angle_deg"]),
                          rotate_vector_derivative(step["angle_deg"], axis.direction, line.direction))


@dataclass(frozen=True)
class _Construction:
    value: Callable
    derivative: Callable


_CONSTRUCTIONS = {
    "offset": _Construction(_offset, _offset_derivative),
    "intersect_planes": _Construction(_intersect_planes, _intersect_planes_derivative),
    "intersect_three_planes": _Construction(_intersect_three_planes, _intersect_three_planes_derivative),
    "intersect_line_plane": _Construction(_intersect_line_plane, _intersect_line_plane_derivative),
    "intersect_normal_plane": _Construction(_intersect_normal_plane, _intersect_normal_plane_derivative),
    "line_from_point_normal": _Construction(_line_from_point_normal, _line_from_point_normal_derivative),
    "line_from_two_points": _Construction(_line_from_two_points, _line_from_two_points_derivative),
    "midpoint_line_planes": _Construction(_midpoint_line_planes, _midpoint_line_planes_derivative),
    "plane_from_plane_point": _Construction(_plane_from_plane_point, _plane_from_plane_point_derivative),
    "plane_from_line_point": _Construction(_plane_from_line_point, _plane_from_line_point_derivative),
    "plane_from_two_lines": _Construction(_plane_from_two_lines, _plane_from_two_lines_derivative),
    "rotate_plane_about_line": _Construction(_rotate_plane_about_line, _rotate_plane_about_line_derivative),
    "rotate_point_about_line": _Construction(_rotate_point_about_line, _rotate_point_about_line_derivative),
    "rotate_line_about_line": _Construction(_rotate_line_about_line, _rotate_line_about_line_derivative),
}


def _geometry_fields(kind, value):
    if kind == "plane":
        return plane_to_json(value)
    if kind == "line":
        return {"point": value.point.tolist(), "direction": value.direction.tolist()}
    return {"xyz": np.asarray(value, dtype=np.float64).tolist()}


def run_construction(store, step, *, extra_lines, extra_planes, extra_points, anchors):
    """Resolve the operands and store the nominal geometry for a checked step."""
    entity_id, op = step["id"], step["op"]
    where = f"construct[{entity_id}]"
    operands = _Operands(
        plane=lambda key: _require_plane(store, key, where=where, extra_planes=extra_planes),
        line=lambda key: _require_line(store, key, where=where, extra_lines=extra_lines),
        point=lambda key: _require_point(store, key, where=where, extra_points=extra_points),
        anchors=anchors,
    )
    value, metadata = _CONSTRUCTIONS[op].value(step, operands)
    kind = CONSTRUCTION_BY_OP[op].result_kind
    _store_entity(store, entity_id, kind, value, {**_geometry_fields(kind, value), **metadata})


def construction_derivative(kind, step, get, anchor_for, nominal):
    """Differentiate the same operation and align its result with the stored geometry."""
    derivative = _CONSTRUCTIONS[step["op"]].derivative(step, get, anchor_for, nominal)
    if kind in ("plane", "line"):
        return derivative.aligned(nominal)
    return Differential(nominal, derivative.jacobian)


def construction_anchor(step, identity, kind, *, has_point, anchors):
    """Choose the source of a constructed entity's reference point exactly once."""
    if step["op"] == "line_from_two_points":
        return ConstructionAnchor(AnchorKind.MIDPOINT, step["point_a"], step["point_b"])
    if kind == "point":
        return ConstructionAnchor(AnchorKind.POINT, identity)
    point = step.get("point")
    if point and has_point(point):
        return ConstructionAnchor(AnchorKind.POINT, point)
    parent = next((step[key] for key in ("plane", "plane_a", "source_plane", "line", "point", "point_a", "line_a")
                   if step.get(key)), None)
    if parent in anchors:
        return ConstructionAnchor(AnchorKind.INHERITED, parent)
    if is_aligned_id(parent):
        return ConstructionAnchor(AnchorKind.ALIGNED_ORIGIN, ALIGNED_ORIGIN_ID)
    if kind == "line":
        return ConstructionAnchor(AnchorKind.LINE_POINT, identity)
    return None
