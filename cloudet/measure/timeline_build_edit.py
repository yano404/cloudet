"""Choose replacements for the geometry used by a saved Build operation."""

from copy import deepcopy
from dataclasses import dataclass

from cloudet.data.files import json_digest
from cloudet.data.operations.operation_replay import OperationUnavailable
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import (
    GeometryChoice, bind_choice, change_operation, operation_dependents, recipe_from_result,
)
from cloudet.measure.frame import ALIGNED_KIND, ALIGNED_LABELS
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import CONSTRUCTION_BY_OP, MEASURE_OPS, RECIPE_OPERAND_KEYS
from cloudet.measure.recipe_bindings import direct_face_bindings
from cloudet.measure.recipe_checks import check_recipe, frame_ref_ids
from cloudet.measure.recipe_operations import (
    apply_recipe_edit, recipe_edit_face_targets, recipe_edit_values, replay_recipe,
)

from cloudet.measure.timeline_operands import TargetChoice, TimelineOperand

FRAME_OPERANDS = {"axis": ("line", "Z axis"), "origin": ("point", "Origin"),
                   "yaw_line": ("line", "Yaw line"), "yaw_plane": ("plane", "Yaw plane")}
_MEASURE_DEFINITIONS = {definition.op: definition for definition in MEASURE_OPS}


def _face_choices(objects, measured):
    return {face.id: GeometryChoice(face.id, f"{owner.name} › {face.name}" if owner else face.name, "plane", face.id)
            for owner, face in objects.faces() if face.id in measured}


def _build_recipes(history, operation, faces):
    before = replay_recipe(history, set(faces)).state or recipe_from_result(None)
    try:
        return before, apply_recipe_edit(before, operation)
    except OperationUnavailable as error:
        raise InvalidMeasurement(str(error)) from error


def _different_choices(choices, kind, reserved):
    return tuple(choice for choice in choices if choice.kind == kind and choice.identity not in reserved)


def _changed_rows(changes, section):
    values = changes.get(section, {})
    return values.get("add", {}).keys() | values.get("edit", {}).keys()


def _centre_operands(changes, recipe, faces):
    generated = set()
    operands = []
    for owner in _changed_rows(changes, "centre_sizes"):
        shortcut = recipe["centre_sizes"][owner]
        generated.update(shortcut.get("operations", ()))
        for axis in shortcut["axes"]:
            generated.update(axis.get("operations", ()))
            for index, identity in enumerate(axis["faces"]):
                if identity is None:
                    continue
                reserved = set(axis["faces"])
                choices = _different_choices(faces.values(), "plane", reserved)
                if choices:
                    label = f"{axis['axis'].upper()} · face {index + 1}"
                    operands.append(TimelineOperand(("centre_sizes", owner, axis["axis"], index), label, choices))
    return operands, generated


def _step_operands(step, section, geometry, aliases):
    construction = section == "construct"
    definition = (CONSTRUCTION_BY_OP if construction else _MEASURE_DEFINITIONS)[step["op"]]
    operands = definition.operands
    for operand in operands:
        field = operand.step_key if construction else operand.key
        source = step[field]
        reserved = {aliases.get(source, source)}
        if construction and definition.operands_must_differ:
            reserved.update(aliases.get(step[item.step_key], step[item.step_key]) for item in operands)
        choices = _different_choices(geometry, operand.kind, reserved)
        if choices:
            yield TimelineOperand((section, step["id"], field), f"{step['id']} · {operand.label}", choices)


def _geometry_operands(before, after, changes, faces, generated, measured):
    geometry = list(faces.values())
    assembly = measured["assembly"]
    aligned = [GeometryChoice(key, ALIGNED_LABELS[key], kind) for key, kind in ALIGNED_KIND.items()
               if assembly.get("frame") is not None]
    aliases = {alias: spec["face_id"] for alias, spec in after.get("faces", {}).items()}
    frame = after.get("frame")
    frame_refs = frame_ref_ids(frame)
    for step in after.get("construct", ()):
        identity = step["id"]
        if identity in _changed_rows(changes, "construct") and identity not in generated:
            candidates = geometry + (aligned if frame and identity not in frame_refs else [])
            yield from _step_operands(step, "construct", candidates, aliases)
        kind = CONSTRUCTION_BY_OP[step["op"]].result_kind
        if identity in assembly[kind + "s"]:
            geometry.append(GeometryChoice(identity, identity, kind))
    if frame and before.get("frame") != frame:
        for field, (kind, label) in FRAME_OPERANDS.items():
            if field not in frame:
                continue
            choices = _different_choices(geometry, kind, {aliases.get(frame[field], frame[field])})
            if choices:
                yield TimelineOperand(("frame", field), label, choices)
    for step in after.get("measures", ()):
        if step["id"] in _changed_rows(changes, "measures") and step["id"] not in generated:
            yield from _step_operands(step, "measures", geometry + (aligned if frame else []), aliases)


def build_operands(history, operation, objects, measured):
    """List operand slots and typed choices at the point the Build was recorded."""
    if measured is None:
        return ()
    fitted = {identity for identity, row in measured["faces"].items() if row.get("plane") is not None}
    faces = _face_choices(objects, fitted)
    before, after = _build_recipes(history, operation, {face.id for _, face in objects.faces()})
    changes = operation.values["sections"]
    operands, generated = _centre_operands(changes, after, faces)
    return (*operands, *_geometry_operands(before, after, changes, faces, generated, measured))


def _replace_centre_operand(recipe, location, choice, faces):
    _, owner, axis_name, side = location
    shortcut = recipe["centre_sizes"][owner]
    pairs = []
    for axis in shortcut["axes"]:
        chosen = [faces.get(identity) for identity in axis["faces"]]
        if axis["axis"] == axis_name:
            chosen[side] = choice
        pairs.append(OppositeFaces(axis["axis"], *chosen, axis.get("nominal_offset_mm")))
    add_centre_sizes(recipe, owner, shortcut["object"], pairs)


def remove_unused_bindings(before, recipe):
    """Drop unused face aliases added by the step being revised."""
    used = frame_ref_ids(recipe.get("frame")) | set(recipe.get("export", ()))
    for step in (*recipe.get("construct", ()), *recipe.get("measures", ())):
        used.update(step[key] for key in RECIPE_OPERAND_KEYS.keys() & step.keys())
    for alias in recipe["faces"].keys() - before.get("faces", {}).keys() - used:
        del recipe["faces"][alias]


def build_operand_edit(history, operation, objects, measured, location, destination):
    """Change one operand without changing the IDs of its results."""
    operands = build_operands(history, operation, objects, measured)
    selected = next((item for item in operands if item.location == location), None)
    choice = None if selected is None else next((item for item in selected.choices if item.identity == destination), None)
    if choice is None:
        raise InvalidMeasurement("That geometry is not available for this operand.")
    faces = _face_choices(objects, {face.id for _, face in objects.faces()})
    before, original = _build_recipes(history, operation, faces)
    revised = deepcopy(original)
    section, *keys = location
    if section == "centre_sizes":
        _replace_centre_operand(revised, location, choice, faces)
    else:
        row = revised["frame"] if section == "frame" else next(
            step for step in revised[section] if step["id"] == keys[0])
        row[keys[-1]] = bind_choice(revised, choice)
    remove_unused_bindings(before, revised)
    check_recipe(deepcopy(revised))
    return recorded_build_revision(operation, before, revised)


def recorded_build_revision(operation, before, revised):
    """Encode the edited recipe at the operation's original timeline position."""
    delta = recipe_edit_values(before, revised)
    values = {**operation.values, **delta, "face_bindings": direct_face_bindings(revised, delta)}
    return {"targets": list(recipe_edit_face_targets(revised, delta)), "values": values}


@dataclass(frozen=True)
class GeometryEdit:
    """A recorded rename or removal of a previously constructed result."""

    identity: str
    section: str
    name: str | None


def _geometry_changes(recipe, edit, identity):
    recipe = deepcopy(recipe)
    if edit.name is not None:
        return change_operation(recipe, identity, rename=edit.name)
    return change_operation(recipe, identity, remove=operation_dependents(recipe, identity))


def _removed_results(recipe, action):
    sections = action.values["sections"]
    for section in ("construct", "measures"):
        removed = set(sections.get(section, {}).get("remove", ()))
        yield from ((section, row["id"]) for row in recipe.get(section, ()) if row["id"] in removed)


def recorded_geometry_edit(recipe, action):
    """Identify rename or removal by reproducing the recorded recipe change."""
    removed = tuple(_removed_results(recipe, action))
    if not removed:
        return None
    delta = {key: action.values[key] for key in ("fields", "sections")}
    additions = [row for section in ("construct", "measures")
                 for row in delta["sections"].get(section, {}).get("add", {}).values()]
    if additions and (len(additions) != 1 or len(removed) != 1):
        return None
    name = additions[0].get("label", additions[0]["id"]) if additions else None
    for section, identity in removed:
        command = GeometryEdit(identity, section, name)
        revised = _geometry_changes(recipe, command, identity)
        if json_digest(recipe_edit_values(recipe, revised)) == json_digest(delta):
            return command
    return None


def geometry_edit_operands(recipe, command):
    """Offer earlier results of the same category as the one renamed or removed."""
    choices = tuple(TargetChoice(row["id"], row.get("label", row["id"]))
                    for row in recipe.get(command.section, ()) if row["id"] != command.identity)
    label = "Geometry to rename" if command.name is not None else "Geometry to delete"
    return (TimelineOperand(("geometry",), label, choices),) if choices else ()


def geometry_edit_values(recipe, action, command, destination):
    """Reapply a rename or removal with the dependencies of the chosen result."""
    if not any(choice.identity == destination for item in geometry_edit_operands(recipe, command)
               for choice in item.choices):
        raise InvalidMeasurement("That geometry was not available when this operation was recorded.")
    revised = _geometry_changes(recipe, command, destination)
    return recorded_build_revision(action, recipe, revised)
