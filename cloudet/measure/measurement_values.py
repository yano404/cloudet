"""Evaluate distances and angles using the constructed geometry."""

from cloudet.measure.geometry import (
    angle_line_plane_deg, angle_lines_deg, angle_planes_deg, distance_point_line, distance_point_plane, distance_points,
)
from cloudet.data.survey.recipe_checks import validate_measure_operands


def evaluate_measurement(geometry, parsed: dict) -> dict:
    """Evaluate parsed operands against the available geometry."""
    validate_measure_operands(geometry, parsed)
    op = parsed["op"]
    if op == "distance_points":
        value = distance_points(
            geometry.point(parsed["point_a"]), geometry.point(parsed["point_b"])
        )
        unit = "mm"
    elif op == "distance_point_plane":
        value = distance_point_plane(
            geometry.point(parsed["point"]), geometry.plane(parsed["plane"])
        )
        unit = "mm"
    elif op == "distance_point_line":
        value = distance_point_line(
            geometry.point(parsed["point"]), geometry.line(parsed["line"])
        )
        unit = "mm"
    elif op == "angle_planes":
        value = angle_planes_deg(
            geometry.plane(parsed["plane_a"]), geometry.plane(parsed["plane_b"])
        )
        unit = "deg"
    elif op == "angle_lines":
        value = angle_lines_deg(
            geometry.line(parsed["line_a"]), geometry.line(parsed["line_b"])
        )
        unit = "deg"
    elif op == "angle_line_plane":
        value = angle_line_plane_deg(
            geometry.line(parsed["line"]), geometry.plane(parsed["plane"])
        )
        unit = "deg"
    else:
        raise ValueError(f"unknown measure op {op!r}")
    out = dict(parsed)
    out["value"] = float(value)
    out["unit"] = unit
    return out
