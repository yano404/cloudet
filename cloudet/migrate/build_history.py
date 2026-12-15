"""Convert saved recipe differences to commands when their intent can be verified."""

from dataclasses import replace
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.files import json_digest
from cloudet.data.operations.catalogue_operations import catalogue_seed_document, replay_catalogue_operations
from cloudet.data.operations.catalogue_records import objects_path
from cloudet.data.operations.operation_history import PROJECT_INPUT, PROJECT_SEED, Operation, OperationHistory
from cloudet.data.operations.operation_replay import OperationUnavailable
from cloudet.data.survey.recipe_faces import catalogue_face_names
from cloudet.data.survey.build_commands import BUILD_ACTION, BuildCommand, geometry_command, read_build_command
from cloudet.data.survey.dimension_recipe import dimension_recipe
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import RECIPE_OPERAND_KEYS
from cloudet.data.survey.recipe_operations import is_recipe_load, starting_recipe
from cloudet.migrate.build_bindings import recorded_face_bindings, restore_measured_bindings
from cloudet.migrate.operation_controls import EDIT_OPERATION, apply_saved_controls, history_before_step


_RECIPE_EDIT = "measure.recipe.edit"
_RESULT_SECTIONS = ("construct", "measures")
_FRAME_OPERANDS = ("axis", "origin", "yaw_plane", "yaw_line")


def _entries(recipe, section):
    values = recipe.get(section) or {}
    return {row["id"]: row for row in values} if section in _RESULT_SECTIONS else values


def _apply_entries(original, changes):
    missing = {*changes["remove"], *changes["edit"]} - original.keys()
    duplicates = original.keys() & changes["add"].keys()
    if missing or duplicates:
        raise OperationUnavailable("The earlier Build recipe does not contain the expected geometry.")
    values = {key: value for key, value in original.items() if key not in changes["remove"]}
    values.update(changes["edit"])
    values.update(changes["add"])
    ordered = {key: values[key] for key in changes.get("order", ()) if key in values}
    return {**ordered, **{key: value for key, value in values.items() if key not in ordered}}


def _apply_changes(recipe, changes):
    fields = changes["fields"]
    edits = {"add": {key: value for key, value in fields["add"].items() if key != "version"},
             "edit": {key: value for key, value in fields["edit"].items() if key != "version"},
             "remove": [key for key in fields["remove"] if key != "version"]}
    updated = _apply_entries(recipe, edits)
    for section, change in changes["sections"].items():
        original = _entries(recipe, section)
        if section == "faces":
            change = {**change, "add": {alias: face for alias, face in change["add"].items()
                                         if original.get(alias) != face}}
        values = _apply_entries(original, change)
        if not change.get("present", True):
            updated.pop(section, None)
        elif change.get("empty"):
            updated[section] = None
        else:
            updated[section] = list(values.values()) if section in _RESULT_SECTIONS else values
    return updated


def _start_faces(history):
    identities = set()
    for action in history.operations:
        if "catalogue" in action.values:
            identities.update(identity for _, _, identity in catalogue_face_names(action.values["catalogue"]))
        identities.update(action.values.get("recipe_face_ids", {}).values())
        identities.update(spec["face_id"] for spec in (action.values.get("recipe", {}).get("faces") or {}).values()
                          if "face_id" in spec)
    for entries in recorded_face_bindings(history).values():
        identities.update(spec["face_id"] for spec in entries.values())
    return identities


def _earlier_recipe(history):
    current = {}
    recorded = recorded_face_bindings(history)
    available = _start_faces(history)
    for action in apply_saved_controls(history).operations:
        if action.suppressed:
            continue
        if action.kind == PROJECT_SEED or (action.kind == PROJECT_INPUT and "recipe" in action.values):
            current = starting_recipe(action, available)
        elif is_recipe_load(action):
            current = action.values["recipe"]
        elif action.kind == BUILD_ACTION:
            current = read_build_command(action).apply(current)
        elif action.kind == _RECIPE_EDIT or "recipe_changes" in action.values:
            changes = action.values.get("recipe_changes", action.values)
            current = _apply_changes(current, changes)
            current = restore_measured_bindings(current, action, recorded.get(action.identity, {}))
    return current


def _operands(recipe, values, fields):
    faces = recipe.get("faces", {})
    return {key: {"face_id": faces[value]["face_id"]} if value in faces else {"result_id": value}
            for key, value in values.items() if key in fields}


def _result_command(after, row, section):
    prefix = "construct" if section == "construct" else "measure"
    parameters = {key: value for key, value in row.items() if key not in {*RECIPE_OPERAND_KEYS, "id", "label", "op"}}
    return BuildCommand(f"{prefix}.{row['op']}", row["id"], {
        "name": row.get("label"), "operands": _operands(after, row, RECIPE_OPERAND_KEYS), "parameters": parameters,
    })


def _frame_command(after):
    frame = after["frame"]
    return BuildCommand("frame.align", None, {"operands": _operands(after, frame, _FRAME_OPERANDS),
                                             "parameters": {key: value for key, value in frame.items()
                                                            if key not in _FRAME_OPERANDS}})


def _centre_command(after, owner):
    shortcut = after["centre_sizes"][owner]
    pairs = []
    for axis in shortcut["axes"]:
        labels = (axis["from"] if "nominal_offset_mm" not in axis else
                  [axis["from"][0] if identity is not None else "" for identity in axis["faces"]])
        labels = [label if identity is not None else "" for identity, label in zip(axis["faces"], labels)]
        pairs.append({"axis": axis["axis"], "faces": [{"face_id": identity} if identity else None
                                                      for identity in axis["faces"]],
                      "labels": labels, "nominal_offset_mm": axis.get("nominal_offset_mm")})
    return BuildCommand("centre_size", owner, {"name": shortcut["object"], "pairs": pairs})


def _candidates(before, after):
    for owner, centre in (after.get("centre_sizes") or {}).items():
        if centre != (before.get("centre_sizes") or {}).get(owner):
            yield _centre_command(after, owner)
    if after.get("frame") and before.get("frame") != after["frame"]:
        yield _frame_command(after)
    added = [(section, row) for section in _RESULT_SECTIONS for key, row in _entries(after, section).items()
             if key not in _entries(before, section)]
    removed = [identity for section in _RESULT_SECTIONS for identity in _entries(before, section)
               if identity not in _entries(after, section)]
    if len(added) == 1 and not removed:
        yield _result_command(after, added[0][1], added[0][0])
    elif not added or len(added) == len(removed) == 1:
        name = (added[0][1].get("label", added[0][1]["id"])) if added else None
        for identity in removed:
            yield geometry_command(before, identity, name=name)
        if not added and not removed:
            for identity, row in _entries(after, "measures").items():
                prior = _entries(before, "measures")[identity]
                if row.get("label") != prior.get("label") and row.get("label"):
                    yield geometry_command(before, identity, name=row["label"])


def _matching_command(candidate, before, expected):
    try:
        return json_digest(candidate.apply(before)) == json_digest(expected)
    except InvalidMeasurement:
        return False


def _converted_build(action, before, bindings, *, automatic=None):
    changes = action.values.get("recipe_changes", action.values)
    expected = restore_measured_bindings(_apply_changes(before, changes), action, bindings)
    values = {key: value for key, value in action.values.items()
              if key not in ("fields", "sections", "face_bindings", "recipe_changes")}
    if action.kind == PROJECT_INPUT:
        return replace(action, values={**values, "recipe": expected}), None
    matching = [command for command in _candidates(before, expected) if _matching_command(command, before, expected)]
    imported = None
    if not matching and automatic:
        matching = [command for command in _candidates(automatic, expected)
                    if _matching_command(command, automatic, expected)]
        imported = automatic
    if len(matching) != 1:
        raise InvalidMeasurement("The recorded recipe change does not identify a single Build command.")
    command, = matching
    return (replace(action, kind=BUILD_ACTION, targets=command.face_targets(),
                    values={**values, **command.recorded_values()}), imported)


def _requires_build_conversion(action):
    return action.kind == _RECIPE_EDIT or (action.kind == PROJECT_INPUT and "recipe_changes" in action.values)


def _convert_action(root, history, index, action, original, bindings):
    if _requires_build_conversion(action):
        before = history_before_step(history.through(action.identity), action.identity)
        return _converted_build(action, _earlier_recipe(before), bindings.get(action.identity, {}),
                                automatic=_automatic_recipe(root, before))
    if action.kind != EDIT_OPERATION:
        return action, None
    target = original.get(action.targets[0])
    if target is None or target.kind != _RECIPE_EDIT:
        return action, None
    before_edit = OperationHistory(history.operations[:index])
    before = history_before_step(before_edit, target.identity)
    replacement = replace(target, values=action.values["values"], targets=action.values["targets"])
    revised, _ = _converted_build(replacement, _earlier_recipe(before), bindings.get(action.identity, {}),
                                  automatic=_automatic_recipe(root, before))
    return replace(action, values={"targets": list(revised.targets), "values": revised.values}), None


def _automatic_recipe(root, prefix):
    if any(_requires_build_conversion(action) or is_recipe_load(action) or action.kind == BUILD_ACTION
           for action in prefix.operations):
        return None
    projected = apply_saved_controls(prefix)
    catalogue = (replay_catalogue_operations(projected, base=objects_path(root).parent).state
                 or catalogue_seed_document(projected) or {})
    owners = {face["id"]: (owner["id"], owner["name"], face.get("direction"))
              for owner in catalogue.get("objects", ()) for face in owner.get("faces", ())}
    recipe, _ = dimension_recipe(owners)
    return recipe if recipe.get("faces") else None


def _automatic_input(action, recipe):
    identity = uuid5(NAMESPACE_URL, f"cloudet:build-input:{action.identity}").hex
    return Operation(identity, PROJECT_INPUT, action.created, values={
        "recipe": recipe, "automatic_recipe": True, "adjustment": action.values.get("adjustment"),
        "survey_inputs": action.values.get("survey_inputs", []),
    })


def convert_build_history(root, history):
    """Keep the original IDs and refuse publication if a Build command cannot be verified."""
    if not any(_requires_build_conversion(action) for action in history.operations):
        return history
    original = {action.identity: action for action in history.operations}
    bindings = recorded_face_bindings(history)
    converted = []
    for index, action in enumerate(history.operations):
        try:
            revised, automatic = _convert_action(root, history, index, action, original, bindings)
            if automatic is not None:
                converted.append(_automatic_input(action, automatic))
            converted.append(revised)
        except (KeyError, ValueError) as error:
            raise InvalidMeasurement(f"Build operation {action.identity} could not be converted: {error}") from error
    return OperationHistory(tuple(converted))
