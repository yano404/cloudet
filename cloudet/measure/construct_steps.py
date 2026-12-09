"""Build geometry entities from recipe construction steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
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


@dataclass
class _Entity:
    kind: str  # plane | line | point
    value: Any
    record: dict


def _require_plane(
    store: dict[str, _Entity],
    key: str,
    *,
    where: str,
    extra_planes: dict[str, Plane] | None = None,
) -> Plane:
    extra_planes = extra_planes or {}
    if is_aligned_plane_id(key):
        plane = extra_planes.get(key)
        if plane is None:
            raise ValueError(f"{where}: {key} needs FRAME axis and origin")
        return plane
    ent = store.get(key)
    if ent is None:
        raise KeyError(f"{where}: unknown id {key!r}")
    if ent.kind != "plane":
        raise TypeError(f"{where}: {key!r} is a {ent.kind}, expected plane")
    return ent.value


def _require_line(
    store: dict[str, _Entity],
    key: str,
    *,
    where: str,
    extra_lines: dict[str, Line] | None = None,
) -> Line:
    extra_lines = extra_lines or {}
    if is_aligned_axis_id(key):
        line = extra_lines.get(key)
        if line is None:
            raise ValueError(f"{where}: {key} needs FRAME axis and origin")
        return line
    ent = store.get(key)
    if ent is None:
        raise KeyError(f"{where}: unknown id {key!r}")
    if ent.kind != "line":
        raise TypeError(f"{where}: {key!r} is a {ent.kind}, expected line")
    return ent.value


def _require_point(
    store: dict[str, _Entity],
    key: str,
    *,
    where: str,
    extra_points: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    extra_points = extra_points or {}
    if is_aligned_origin_id(key):
        pt = extra_points.get(key)
        if pt is None:
            raise ValueError(f"{where}: {key} needs FRAME axis and origin")
        return np.asarray(pt, dtype=np.float64).reshape(3)
    ent = store.get(key)
    if ent is None:
        raise KeyError(f"{where}: unknown id {key!r}")
    if ent.kind != "point":
        raise TypeError(f"{where}: {key!r} is a {ent.kind}, expected point")
    return np.asarray(ent.value, dtype=np.float64).reshape(3)


def _put(store: dict[str, _Entity], entity_id: str, kind: str, value: Any, record: dict) -> None:
    if entity_id in store:
        raise ValueError(f"duplicate id {entity_id!r}")
    store[entity_id] = _Entity(kind=kind, value=value, record=record)


def _construct_offset(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    plane_id = step["plane"]
    distance = float(step["distance_mm"])
    src = require_plane(plane_id)
    plane = offset_plane(src, distance)
    _put(
        store,
        entity_id,
        "plane",
        plane,
        {
            **plane_to_json(plane),
            "provenance": "offset",
            "parents": plane_id,
            "distance_mm": distance,
        },
    )
    return


def _construct_intersect_planes(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    plane_a = step["plane_a"]
    plane_b = step["plane_b"]
    line = intersect_planes(
        require_plane(plane_a),
        require_plane(plane_b),
    )
    _put(
        store,
        entity_id,
        "line",
        line,
        {
            "point": line.point.tolist(),
            "direction": line.direction.tolist(),
            "provenance": "intersection",
            "parents": [plane_a, plane_b],
        },
    )
    return


def _construct_intersect_three_planes(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    keys = [step["plane_a"], step["plane_b"], step["plane_c"]]
    pt = intersect_three_planes(
        *(require_plane(k) for k in keys)
    )
    _put(
        store,
        entity_id,
        "point",
        pt,
        {
            "xyz": np.asarray(pt, dtype=np.float64).tolist(),
            "provenance": "intersection",
            "parents": keys,
        },
    )
    return


def _construct_intersect_line_plane(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    line_id = step["line"]
    plane_id = step["plane"]
    pt = intersect_line_plane(
        require_line(line_id),
        require_plane(plane_id),
    )
    _put(
        store,
        entity_id,
        "point",
        pt,
        {
            "xyz": np.asarray(pt, dtype=np.float64).tolist(),
            "provenance": "intersection",
            "parents": [line_id, plane_id],
        },
    )
    return


def _construct_intersect_normal_plane(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    src_id = step["source_plane"]
    dst_id = step["destination_plane"]
    src_plane = require_plane(src_id)
    through = step.get("through")
    if through is not None:
        through_arr = np.asarray(through, dtype=np.float64)
    elif anchors is not None and src_id in anchors:
        through_arr = project_point_to_plane(anchors[src_id], src_plane)
    else:
        through_arr = None
    pt = intersect_normal_plane(
        src_plane,
        require_plane(dst_id),
        through=through_arr,
    )
    record = {
        "xyz": np.asarray(pt, dtype=np.float64).tolist(),
        "provenance": "intersection",
        "parents": [src_id, dst_id],
        "op": "intersect_normal_plane",
    }
    if through is not None:
        record["through"] = np.asarray(through_arr, dtype=np.float64).tolist()
    _put(store, entity_id, "point", pt, record)
    return


def _construct_line_from_point_normal(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    point_id = step["point"]
    plane_id = step["plane"]
    line = line_from_point_normal(
        require_point(point_id),
        require_plane(plane_id),
    )
    _put(
        store,
        entity_id,
        "line",
        line,
        {
            "point": line.point.tolist(),
            "direction": line.direction.tolist(),
            "provenance": "constructed",
            "parents": [point_id, plane_id],
            "op": "line_from_point_normal",
        },
    )
    return


def _construct_line_from_two_points(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    a = step["point_a"]
    b = step["point_b"]
    if a == b:
        raise ValueError(f"{where}: points a and b must differ")
    line = line_from_two_points(
        require_point(a),
        require_point(b),
    )
    _put(
        store,
        entity_id,
        "line",
        line,
        {
            "point": line.point.tolist(),
            "direction": line.direction.tolist(),
            "provenance": "constructed",
            "parents": [a, b],
            "op": "line_from_two_points",
        },
    )
    return


def _construct_midpoint_line_planes(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    line_id = step["line"]
    a = step["plane_a"]
    b = step["plane_b"]
    if a == b:
        raise ValueError(f"{where}: planes a and b must differ")
    line = require_line(line_id)
    pa = require_plane(a)
    pb = require_plane(b)
    end_a = intersect_line_plane(line, pa)
    end_b = intersect_line_plane(line, pb)
    pt = 0.5 * (end_a + end_b)
    _put(
        store,
        entity_id,
        "point",
        pt,
        {
            "xyz": np.asarray(pt, dtype=np.float64).tolist(),
            "provenance": "constructed",
            "parents": [line_id, a, b],
            "op": "midpoint_line_planes",
            "ends": [
                np.asarray(end_a, dtype=np.float64).tolist(),
                np.asarray(end_b, dtype=np.float64).tolist(),
            ],
        },
    )
    return


def _construct_plane_from_plane_point(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    plane_id = step["plane"]
    point_id = step["point"]
    plane = plane_from_plane_point(
        require_plane(plane_id),
        require_point(point_id),
    )
    _put(
        store,
        entity_id,
        "plane",
        plane,
        {
            **plane_to_json(plane),
            "provenance": "constructed",
            "parents": [plane_id, point_id],
            "op": "plane_from_plane_point",
        },
    )
    return


def _construct_plane_from_line_point(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    line_id = step["line"]
    point_id = step["point"]
    plane = plane_from_line_point(
        require_line(line_id),
        require_point(point_id),
    )
    _put(
        store,
        entity_id,
        "plane",
        plane,
        {
            **plane_to_json(plane),
            "provenance": "constructed",
            "parents": [line_id, point_id],
            "op": "plane_from_line_point",
        },
    )
    return


def _construct_plane_from_two_lines(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    a = step["line_a"]
    b = step["line_b"]
    if a == b:
        raise ValueError(f"{where}: lines a and b must differ")
    plane = plane_from_two_lines(
        require_line(a),
        require_line(b),
    )
    _put(
        store,
        entity_id,
        "plane",
        plane,
        {
            **plane_to_json(plane),
            "provenance": "constructed",
            "parents": [a, b],
            "op": "plane_from_two_lines",
        },
    )
    return


def _construct_rotate_plane_about_line(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    plane_id = step["plane"]
    line_id = step["line"]
    angle_deg = float(step["angle_deg"])
    plane = rotate_plane_about_line(
        require_plane(plane_id),
        require_line(line_id),
        angle_deg,
    )
    _put(
        store,
        entity_id,
        "plane",
        plane,
        {
            **plane_to_json(plane),
            "provenance": "constructed",
            "parents": [plane_id, line_id],
            "op": "rotate_plane_about_line",
            "angle_deg": angle_deg,
        },
    )
    return


def _construct_rotate_point_about_line(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    point_id = step["point"]
    line_id = step["line"]
    angle_deg = float(step["angle_deg"])
    pt = rotate_point_about_line(
        require_point(point_id),
        require_line(line_id),
        angle_deg,
    )
    _put(
        store,
        entity_id,
        "point",
        pt,
        {
            "xyz": pt.tolist(),
            "provenance": "constructed",
            "parents": [point_id, line_id],
            "op": "rotate_point_about_line",
            "angle_deg": angle_deg,
        },
    )
    return


def _construct_rotate_line_about_line(store, step, entity_id, where, require_line, require_plane, require_point, anchors) -> None:
    line_id = step["line"]
    axis_id = step["axis"]
    angle_deg = float(step["angle_deg"])
    ln = rotate_line_about_line(
        require_line(line_id),
        require_line(axis_id),
        angle_deg,
    )
    _put(
        store,
        entity_id,
        "line",
        ln,
        {
            "point": ln.point.tolist(),
            "direction": ln.direction.tolist(),
            "provenance": "constructed",
            "parents": [line_id, axis_id],
            "op": "rotate_line_about_line",
            "angle_deg": angle_deg,
        },
    )
    return


_CONSTRUCT_OPS = {
    "offset": _construct_offset,
    "intersect_planes": _construct_intersect_planes,
    "intersect_three_planes": _construct_intersect_three_planes,
    "intersect_line_plane": _construct_intersect_line_plane,
    "intersect_normal_plane": _construct_intersect_normal_plane,
    "line_from_point_normal": _construct_line_from_point_normal,
    "line_from_two_points": _construct_line_from_two_points,
    "midpoint_line_planes": _construct_midpoint_line_planes,
    "plane_from_plane_point": _construct_plane_from_plane_point,
    "plane_from_line_point": _construct_plane_from_line_point,
    "plane_from_two_lines": _construct_plane_from_two_lines,
    "rotate_plane_about_line": _construct_rotate_plane_about_line,
    "rotate_point_about_line": _construct_rotate_point_about_line,
    "rotate_line_about_line": _construct_rotate_line_about_line,
}


def _run_construct_step(
    store: dict[str, _Entity],
    step: dict,
    extra_lines: dict[str, Line] | None = None,
    extra_planes: dict[str, Plane] | None = None,
    extra_points: dict[str, np.ndarray] | None = None,
    anchors: dict[str, np.ndarray] | None = None,
) -> None:
    if not isinstance(step, dict):
        raise ValueError("construct step must be an object")
    entity_id = step.get("id")
    op = step.get("op")
    if not entity_id or not op:
        raise ValueError("construct step needs id and op")
    where = f"construct[{entity_id}]"
    extra_lines = extra_lines or {}
    extra_planes = extra_planes or {}
    extra_points = extra_points or {}

    def require_line(key: str) -> Line:
        return _require_line(store, key, where=where, extra_lines=extra_lines)

    def require_plane(key: str) -> Plane:
        return _require_plane(store, key, where=where, extra_planes=extra_planes)

    def require_point(key: str) -> np.ndarray:
        return _require_point(store, key, where=where, extra_points=extra_points)

    construct = _CONSTRUCT_OPS.get(op)
    if construct is None:
        raise ValueError(f"{where}: unknown op {op!r}")
    construct(store, step, entity_id, where, require_line, require_plane, require_point, anchors)
