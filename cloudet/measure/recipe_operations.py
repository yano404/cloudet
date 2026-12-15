"""Replay the saved Build edits against their bound faces and geometry."""

from copy import deepcopy

from cloudet.data.operations.operation_history import PROJECT_INPUT, PROJECT_SEED, OperationHistory, is_project_input
from cloudet.data.operations.operation_controls import deleted_actions, effective_actions
from cloudet.data.operations.operation_replay import OperationOutcome, OperationStatus, OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.survey.recipe_faces import bind_recipe_faces, catalogue_face_names
from cloudet.measure.editable_recipe import change_operation, operation_dependents, recipe_from_result
from cloudet.measure.frame import is_aligned_id
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.ops import RECIPE_OPERAND_KEYS
from cloudet.measure.recipe_bindings import direct_face_bindings, recorded_face_bindings, restore_measured_bindings
from cloudet.measure.recipe_checks import frame_ref_ids


_EDIT = "measure.recipe.edit"
_LOAD = "measure.recipe.load"
_ROW_SECTIONS = ("construct", "measures")
_SECTIONS = ("faces", "centre_sizes", "automatic_dimensions", *_ROW_SECTIONS)
_FIELDS_OUTSIDE_EDITS = {"version", *_SECTIONS}


def _entries(recipe, section):
    values = recipe.get(section) or {}
    return {row["id"]: row for row in values} if section in _ROW_SECTIONS else values


def _changes(before, after):
    return {
        "add": {key: value for key, value in after.items() if key not in before},
        "remove": [key for key in before if key not in after],
        "edit": {key: value for key, value in after.items() if key in before and value != before[key]},
    }


def recipe_edit_values(before, after):
    """Describe the changed entries without rewriting unrelated recipe data."""
    fields = _changes({key: value for key, value in before.items() if key not in _FIELDS_OUTSIDE_EDITS},
                      {key: value for key, value in after.items() if key not in _FIELDS_OUTSIDE_EDITS})
    sections = {}
    for section in _SECTIONS:
        original, edited = _entries(before, section), _entries(after, section)
        change = _changes(original, edited)
        appended = [key for key in original if key in edited] + list(change["add"])
        if appended != list(edited):
            change["order"] = list(edited)
        if (section in before) != (section in after):
            change["present"] = section in after
        if section in after and after[section] is None:
            change["empty"] = True
        if any(change.values()) or "present" in change:
            sections[section] = change
    return {"fields": fields, "sections": sections}


def _apply_entries(original, change):
    targets = {*change["remove"], *change["edit"]}
    missing = targets - original.keys()
    duplicates = original.keys() & change["add"].keys()
    if missing:
        raise OperationUnavailable("The geometry used by this step no longer exists.")
    if duplicates:
        raise OperationUnavailable("A name in this step is already used by different geometry.")
    values = {key: value for key, value in original.items() if key not in change["remove"]}
    values.update(change["edit"])
    values.update(change["add"])
    if "order" not in change:
        return values
    ordered = {key: values[key] for key in change["order"] if key in values}
    return {**ordered, **{key: value for key, value in values.items() if key not in ordered}}


def apply_recipe_edit(recipe, operation):
    """Apply a recorded edit to the recipe at its original place in the sequence."""
    changes = operation.values.get("recipe_changes", operation.values)
    fields = changes["fields"]
    edits = {"add": {key: value for key, value in fields["add"].items() if key != "version"},
             "edit": {key: value for key, value in fields["edit"].items() if key != "version"},
             "remove": [key for key in fields["remove"] if key != "version"]}
    updated = _apply_entries(recipe, edits)
    for section, change in changes["sections"].items():
        original = _entries(recipe, section)
        if section == "faces":
            # Different steps can bind the same measured plane.
            change = {**change, "add": {alias: face for alias, face in change["add"].items()
                                         if original.get(alias) != face}}
        values = _apply_entries(original, change)
        if change.get("present", True):
            if change.get("empty"):
                updated[section] = None
            else:
                updated[section] = list(values.values()) if section in _ROW_SECTIONS else values
        else:
            updated.pop(section, None)
    return updated


def _seed_recipe(operation, available_faces):
    problem = operation.values.get("recipe_binding_problem")
    if problem is not None:
        raise OperationUnavailable(problem)
    recipe = operation.values["recipe"]
    bindings = operation.values.get("recipe_face_ids")
    unresolved = operation.values.get("recipe_binding_problems", {})
    if bindings or unresolved:
        recipe = deepcopy(recipe)
        for alias, identity in (bindings or {}).items():
            recipe["faces"][alias]["face_id"] = identity
    elif recipe.get("faces") and operation.kind == PROJECT_SEED:
        try:
            recipe = bind_recipe_faces(recipe, catalogue_face_names(operation.values["catalogue"]))
        except ValueError as error:
            raise OperationUnavailable(str(error)) from error
    else:
        recipe = deepcopy(recipe)
    faces = recipe.get("faces", {})
    missing = [alias for alias, spec in faces.items() if alias in unresolved or spec["face_id"] not in available_faces]
    for alias in missing:
        dependent = operation_dependents(recipe, alias)
        change_operation(recipe, alias, remove=dependent)
        faces.pop(alias)
    return recipe


def _require_usable_recipe(recipe, available_faces, unavailable):
    missing = {spec["face_id"] for spec in recipe.get("faces", {}).values()} - available_faces
    if missing:
        raise OperationUnavailable(f"Build faces are unavailable: {', '.join(sorted(missing))}.")
    geometry = set(recipe.get("faces", ()))
    for step in recipe.get("construct") or ():
        _check_operands(step, geometry, recipe.get("frame"), unavailable)
        geometry.add(step["id"])
    missing_frame = frame_ref_ids(recipe.get("frame")) - geometry
    if missing_frame:
        raise OperationUnavailable(f"Build frame operands are unavailable: {', '.join(sorted(missing_frame))}.")
    for step in recipe.get("measures") or ():
        _check_operands(step, geometry, recipe.get("frame"), unavailable)


def _check_operands(step, available, frame, unavailable):
    for field in RECIPE_OPERAND_KEYS.keys() & step.keys():
        operand = step[field]
        if operand not in available and not (frame and is_aligned_id(operand)):
            raise OperationUnavailable(unavailable.get(operand, f"Build operand {operand!r} is unavailable."))


def _revised_ids(change):
    return change.get("add", {}).keys() | change.get("edit", {}).keys()


def recipe_edit_face_targets(recipe, delta):
    """Find the catalogue faces used directly or through the edited geometry."""
    faces = recipe["faces"]
    sections = delta["sections"]
    rows = {step["id"]: step for kind in _ROW_SECTIONS for step in recipe.get(kind) or ()}
    pending = set().union(*(_revised_ids(sections.get(kind, {})) for kind in ("faces", *_ROW_SECTIONS)))
    frame = recipe.get("frame")
    if "frame" in _revised_ids(delta["fields"]):
        pending.update(frame_ref_ids(frame))
    seen = set()
    targets = set()
    while pending:
        operand = pending.pop()
        if operand in seen:
            continue
        seen.add(operand)
        if operand in faces:
            targets.add(faces[operand]["face_id"])
        elif is_aligned_id(operand):
            pending.update(frame_ref_ids(frame))
        elif operand in rows:
            step = rows[operand]
            pending.update(step[field] for field in RECIPE_OPERAND_KEYS if field in step)
    return tuple(sorted(targets))


def replay_recipe(history, available_faces):
    """Rebuild the recipe in this catalogue and report any skipped Build edit."""
    kinds = (PROJECT_SEED, _EDIT, _LOAD)
    recipe_history = history.for_replay(lambda operation: operation.kind in kinds or is_recipe_input(operation))
    actions = effective_actions(recipe_history)
    positions = {identity: index for index, identity in enumerate(actions)}
    omitted = deleted_actions(recipe_history)
    missing_steps = tuple(
        (positions[operation.identity], step["id"], _omission_reason(step, operation.identity in omitted))
        for operation in actions.values() if operation.suppressed for step in _added_geometry(operation)
    )
    recorded = recorded_face_bindings(recipe_history)
    skipped = {}

    def apply_edit(recipe, operation):
        if operation.kind == PROJECT_SEED or (is_recipe_input(operation) and "recipe" in operation.values):
            return _seed_recipe(operation, available_faces)
        updated = deepcopy(operation.values["recipe"]) if is_recipe_load(operation) else apply_recipe_edit(recipe, operation)
        updated = restore_measured_bindings(updated, operation, recorded.get(operation.identity, {}))
        index = positions[operation.identity]
        unavailable = {**skipped, **{identity: reason for order, identity, reason in missing_steps if order < index}}
        added = _added_geometry(operation)
        try:
            _require_usable_recipe(updated, available_faces, unavailable)
        except OperationUnavailable as error:
            if is_suppressed_source(str(error)):
                skipped.update((step["id"], str(error)) for step in added)
            raise
        for step in added:
            skipped.pop(step["id"], None)
        return updated

    return replay_operations({}, recipe_history, dict.fromkeys((*kinds, PROJECT_INPUT), apply_edit))


def _added_geometry(operation):
    changes = operation.values.get("recipe_changes", operation.values)
    return tuple(step for section in _ROW_SECTIONS
                 for step in changes.get("sections", {}).get(section, {}).get("add", {}).values())


def _omission_reason(step, deleted):
    return "The target no longer exists." if deleted else f"{step.get('label', step['id'])} is suppressed."


def is_suppressed_source(reason):
    """Recognize the explanation for a skipped step using suppressed geometry."""
    return bool(reason and reason.endswith(" is suppressed."))


def is_recipe_input(operation):
    """Tell whether the operation supplied a saved recipe or a change from an external recipe."""
    return is_project_input(operation) and ("recipe" in operation.values or "recipe_changes" in operation.values)


def is_build_edit(operation):
    """Tell whether the action changes a Build recipe."""
    return operation.kind in (_EDIT, _LOAD)


def is_recipe_load(operation):
    """Tell whether the operator replaced the recipe with a whole loaded recipe."""
    return operation.kind == _LOAD


def build_action_step(operation):
    """Return the first geometry step changed by a Build action, if there is one."""
    sections = operation.values.get("sections", {})
    return next((row for section in _ROW_SECTIONS for change in ("add", "edit")
                 for row in sections.get(section, {}).get(change, {}).values()), {})


def build_action_label(operation):
    """Describe a Build action consistently in the timeline and Undo menu."""
    if is_recipe_load(operation) or operation.values.get("source"):
        return "Load recipe"
    step = build_action_step(operation)
    return str(step.get("op", "Build edit")).replace("_", " ").capitalize()


def unavailable_recipe_edits(history, replayed):
    """Explain Build steps that could not be replayed in the current catalogue."""
    refused = {item.identity: item.reason for item in replayed.outcomes if item.reason}
    for operation in history.operations:
        if operation.identity not in refused:
            continue
        names = set()
        changes = operation.values.get("recipe_changes", operation.values)
        for section in _ROW_SECTIONS:
            edits = changes.get("sections", {}).get(section, {})
            names.update(_revised_ids(edits))
            names.update(edits.get("remove", ()))
        is_input = operation.kind == PROJECT_SEED or is_recipe_input(operation)
        label = ", ".join(sorted(names)) or ("Saved recipe" if is_input else build_action_label(operation))
        yield f"{label}: not applied ({refused[operation.identity]})"


    yield from _starting_recipe_notices(history, replayed)


def _starting_recipe_notices(history, replayed):
    applied = {outcome.identity for outcome in replayed.outcomes if outcome.status is OperationStatus.APPLIED}
    if any(is_build_edit(action) and action.identity in applied for action in history.operations):
        return
    for seed in (action for action in history.operations if action.kind == PROJECT_SEED and action.identity in applied):
        for reason in seed.values.get("recipe_binding_problems", {}).values():
            yield f"Saved recipe: {reason}"
        faces = seed.values["recipe"].get("faces", {})
        for alias in sorted(seed.values.get("recipe_face_ids", {}).keys() - replayed.state.get("faces", {}).keys()):
            face = faces[alias]
            label = " › ".join(item for item in (face.get("object"), face.get("face") or alias) if item)
            yield f"Saved recipe: {label} is no longer available."


def _record_recipe_change(previous, before, proposed, source_name=None):
    delta = recipe_edit_values(before, proposed)
    inputs = {"adjustment": previous.solution.identity, "survey_inputs": list(previous.inputs),
              "face_bindings": direct_face_bindings(proposed, delta)}
    targets = recipe_edit_face_targets(proposed, delta)
    if source_name is not None:
        return record_operation(PROJECT_INPUT, targets=targets, values={
            **inputs, "source": source_name, "recipe_changes": delta,
        })
    return record_operation(_EDIT, targets=targets, values={**delta, **inputs})


def _record_recipe_load(previous, recipe, name):
    targets = tuple(sorted({face["face_id"] for face in recipe.get("faces", {}).values()}))
    values = {"recipe": recipe, "source": name, "adjustment": previous.solution.identity,
              "survey_inputs": list(previous.inputs)}
    return record_operation(_LOAD, targets=targets, values=values)


def prepare_recipe_edit(previous, proposed, history, available_faces, *, source_name=None, loaded_from=None):
    """Capture the changed Build steps, then compute what the edit will project."""
    measured_recipe = recipe_from_result(previous)
    prefix = history.operations
    operations = ()
    if not prefix or prefix[0].kind != PROJECT_SEED:
        raise InvalidMeasurement("The Build history needs a starting state. Run cloudet migrate.")
    before = replay_recipe(history, available_faces).state
    if source_name is not None and measured_recipe != before:
        operations = (*operations, _record_recipe_change(previous, before, measured_recipe, source_name))
        before = measured_recipe
    action = (_record_recipe_change(previous, before, proposed) if loaded_from is None else
              _record_recipe_load(previous, proposed, loaded_from))
    operations = (*operations, action)
    result = replay_recipe(OperationHistory((*prefix, *operations)), available_faces)
    identities = {action.identity for action in operations}
    refused = next((outcome.reason for outcome in result.outcomes if outcome.identity in identities and outcome.reason), None)
    if refused is not None:
        raise InvalidMeasurement(refused)
    return result.state, operations


def _unevaluated_entries(assembly):
    recipe = assembly["recipe"]
    built = assembly["planes"].keys() | assembly["lines"].keys() | assembly["points"].keys()
    measured = {item["id"] for item in assembly["measurements"]}
    return {"construct": {item["id"]: item for item in (recipe.get("construct") or ()) if item["id"] not in built},
            "measures": {item["id"]: item for item in (recipe.get("measures") or ()) if item["id"] not in measured}}


def _action_failed_in_assembly(operation, assembly, missing):
    changes = recipe_edit_values({}, operation.values["recipe"]) if is_recipe_load(operation) else operation.values
    fields = changes["fields"]
    frame = fields["add"].get("frame", fields["edit"].get("frame"))
    if frame and assembly["recipe"].get("frame") == frame and assembly.get("frame") is None:
        return "The display frame could not be calculated."
    sections = changes["sections"]
    failures = []
    for section in _ROW_SECTIONS:
        change = sections.get(section, {})
        unresolved = missing[section]
        steps = {**change.get("add", {}), **change.get("edit", {})}
        failures.extend(identity for identity, row in steps.items() if unresolved.get(identity) == row)
    return f"Geometry could not be calculated: {', '.join(failures)}." if failures else None


def evaluated_build_outcomes(history, record):
    """Report Build steps that actually lack measured inputs or usable geometry."""
    if record is None or not record.is_current:
        return {}
    fitted = {identity for identity, row in record.body["faces"].items() if row.get("plane") is not None}
    performed = replay_recipe(history, fitted)
    outcomes = {item.identity: item for item in performed.outcomes if item.status is OperationStatus.UNAVAILABLE}
    assembly = record.body["assembly"]
    missing = _unevaluated_entries(assembly)
    applied = {item.identity for item in performed.outcomes if item.status is OperationStatus.APPLIED}
    for identity, operation in effective_actions(history).items():
        if not is_build_edit(operation) or identity not in applied:
            continue
        reason = _action_failed_in_assembly(operation, assembly, missing)
        if reason is not None:
            outcomes[identity] = OperationOutcome(identity, OperationStatus.UNAVAILABLE, reason)
    return outcomes
