"""Express chosen opposing faces as ordinary midpoint and distance operations."""

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
import math

from cloudet.measure.dimension_recipe import OPPOSITE_SIDES, SIDE_NAMES
from cloudet.measure.editable_recipe import GeometryChoice, add_operation, bind_choice, operation_identity
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import RECIPE_OPERAND_KEYS


@dataclass(frozen=True)
class OppositeFaces:
    """A chosen pair, or a signed nominal offset from the one available plane."""

    axis: str
    first: GeometryChoice | None
    second: GeometryChoice | None
    nominal_offset_mm: float | None = None


def named_sides(faces):
    """Suggest only side assignments whose direction identifies one face."""
    matches = {}
    for face in faces:
        direction = (face.direction or "").strip().upper()
        side = SIDE_NAMES.get(direction, direction)
        matches.setdefault(side, []).append(face.id)
    return {side: ids[0] for side, ids in matches.items() if len(ids) == 1}


def _id(prefix, part):
    return f"{prefix}:{part}"


def _replace_previous(recipe, owner):
    shortcuts = recipe.setdefault("centre_sizes", {})
    existing = shortcuts.get(owner, {})
    axes = existing.get("axes", ())
    commands = {identity for row in axes for identity in row.get("operations", ())}
    commands.update(operation_identity(row["size"], measurement=True) for row in axes if row.get("size"))
    for storage in ("construct", "measures"):
        recipe[storage] = [step for step in recipe[storage] if step["id"] not in commands]
    return shortcuts


def _op(recipe, name, op, choices, *, values=(), measurement=False):
    add_operation(recipe, action=op, name=name, choices=choices, values=values, measurement=measurement)
    return operation_identity(name, measurement=measurement)


def _nominal_plane(recipe, prefix, measured, offset):
    if not math.isfinite(offset) or offset == 0:
        raise InvalidMeasurement("Enter a nonzero nominal offset in millimetres.")
    identity = _op(recipe, _id(prefix, "nominal"), "offset", {"plane": measured}, values={"distance_mm": offset})
    return GeometryChoice(identity, "nominal face", "plane")


def _build_axis(recipe, prefix, pair):
    first, second = pair.first, pair.second
    if first is not None and second is not None and first == second:
        raise InvalidMeasurement(f"Choose two different faces for {pair.axis}.")
    arguments = [choice.label if choice is not None else "—" for choice in (first, second)]
    faces = [choice.face_id if choice is not None else None for choice in (first, second)]
    row = {"axis": pair.axis, "faces": faces, "from": arguments}
    if first is None or second is None:
        measured = first or second
        if measured is None or pair.nominal_offset_mm is None:
            row["reason"] = "no opposite faces" if measured is None else "no opposite face (nominal size not chosen)"
            return row
        assumed = _nominal_plane(recipe, prefix, measured, pair.nominal_offset_mm)
        first, second = measured, assumed
        row["nominal_offset_mm"] = pair.nominal_offset_mm
        row["from"] = [measured.label, "nominal face"]
    before = len(recipe["construct"])
    tip = _op(recipe, _id(prefix, "far"), "intersect_normal_plane", {"source_plane": first, "destination_plane": second})
    end = GeometryChoice(tip, "", "point")
    axis = _op(recipe, _id(prefix, "axis"), "line_from_point_normal", {"plane": first, "point": end})
    line = GeometryChoice(axis, "", "line")
    near = _op(recipe, _id(prefix, "near"), "intersect_line_plane", {"line": line, "plane": first})
    center = _op(recipe, _id(prefix, "centre"), "midpoint_line_planes", {"line": line, "plane_a": first, "plane_b": second})
    size = _op(recipe, _id(prefix, "size"), "distance_points", {"point_a": GeometryChoice(near, "", "point"), "point_b": end},
               measurement=True)
    row.update(center=center, size=size, operations=[*(step["id"] for step in recipe["construct"][before:]), size])
    if pair.nominal_offset_mm is not None and (None in faces):
        row["operations"].insert(0, _id(prefix, "nominal"))
    return row


def add_centre_sizes(recipe, owner, name, pairs):
    """Build the available axes independently and record which faces were chosen."""
    shortcuts = _replace_previous(recipe, owner)
    if tuple(pair.axis for pair in pairs) != tuple(axis for axis, _, _ in OPPOSITE_SIDES):
        raise InvalidMeasurement("Provide one choice for each of x, y and z.")
    for pair in pairs:
        for choice in (pair.first, pair.second):
            if choice is not None:
                bind_choice(recipe, choice)
    shortcuts[owner] = {"object": name, "axes": [_build_axis(recipe, f"centre:{owner}:{pair.axis}", pair) for pair in pairs]}
    _order_constructions(recipe)
    return recipe


def _order_constructions(recipe):
    steps = {step["id"]: step for step in recipe["construct"]}
    graph = {name: {step[key] for key in RECIPE_OPERAND_KEYS if key in step and step[key] in steps}
             for name, step in steps.items()}
    try:
        recipe["construct"] = [steps[name] for name in TopologicalSorter(graph).static_order()]
    except CycleError as error:
        raise InvalidMeasurement("The centre and size operations refer to themselves.") from error
