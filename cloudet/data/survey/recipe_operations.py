"""Replay the saved Build edits against their bound faces and geometry."""

from copy import deepcopy

from cloudet.data.operations.operation_history import PROJECT_INPUT, PROJECT_SEED, OperationHistory, is_project_input
from cloudet.data.operations.operation_replay import OperationOutcome, OperationStatus, OperationUnavailable, replay_operations
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.schema import RECIPE_VERSION, require_recipe_version
from cloudet.data.survey.recipe_faces import bind_recipe_faces, catalogue_face_names, recipe_geometry
from cloudet.data.survey.build_commands import BUILD_ACTION, read_build_command
from cloudet.data.survey.editable_recipe import change_operation, operation_dependents, recipe_from_result
from cloudet.data.survey.frame_ids import is_aligned_id
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import RECIPE_OPERAND_KEYS
from cloudet.data.survey.recipe_checks import check_recipe, frame_ref_ids
from cloudet.data.survey.recipe_sources import RecipeSources


_LOAD = "measure.recipe.load"
_ROW_SECTIONS = ("construct", "measures")
_SECTIONS = ("faces", "centre_sizes", "automatic_dimensions", *_ROW_SECTIONS)
_FIELDS_OUTSIDE_EDITS = {"version", "export", *_SECTIONS}


def _entries(recipe, section):
    values = recipe.get(section) or {}
    return {row["id"]: row for row in values} if section in _ROW_SECTIONS else values


def recipe_projection_differs(before, after):
    """Check the saved fields and the order of the recipe's operations."""
    fields = lambda recipe: {key: value for key, value in recipe.items() if key not in _FIELDS_OUTSIDE_EDITS}
    if fields(before) != fields(after):
        return True
    for section in _SECTIONS:
        if (section in before) != (section in after):
            return True
        if after.get(section, ()) is None or list(_entries(before, section).items()) != list(_entries(after, section).items()):
            return True
    return False


def _apply_build(recipe, operation):
    try:
        return read_build_command(operation).apply(recipe)
    except InvalidMeasurement as error:
        raise OperationUnavailable(str(error)) from error


def starting_recipe(operation, available_faces):
    """Resolve the faces supplied by a recorded recipe input."""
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


def replay_recipe(history, available_faces, *, sources=None):
    """Rebuild the recipe in this catalogue and report any skipped Build edit."""
    kinds = (PROJECT_SEED, BUILD_ACTION, _LOAD)
    recipe_history = history.for_replay(lambda operation: operation.kind in kinds or is_recipe_input(operation))
    positions = {operation.identity: index for index, operation in enumerate(recipe_history.operations)}
    missing_steps = tuple(
        (positions[operation.identity], step["id"], f"{step.get('label', step['id'])} is suppressed.")
        for operation in recipe_history.operations if operation.suppressed for step in build_added_steps(operation)
    )
    skipped = {}

    def apply_edit(recipe, operation):
        starts_recipe = operation.kind == PROJECT_SEED or is_recipe_input(operation)
        loads_recipe = is_recipe_load(operation)
        if starts_recipe or loads_recipe:
            try:
                require_recipe_version(operation.values["recipe"].get("version", RECIPE_VERSION))
            except ValueError as error:
                raise OperationUnavailable(str(error)) from error
        if starts_recipe:
            updated = starting_recipe(operation, available_faces)
            if sources is not None:
                sources.note_produced_rows(recipe, updated, operation)
            return updated
        updated = deepcopy(operation.values["recipe"]) if loads_recipe else _apply_build(recipe, operation)
        index = positions[operation.identity]
        unavailable = {**skipped, **{identity: reason for order, identity, reason in missing_steps if order < index}}
        added = build_added_steps(operation)
        try:
            _require_usable_recipe(updated, available_faces, unavailable)
            if updated.get("faces"):
                check_recipe(deepcopy(updated))
        except (InvalidMeasurement, OperationUnavailable) as error:
            if is_suppressed_source(str(error)):
                skipped.update((step["id"], str(error)) for step in added)
            raise OperationUnavailable(str(error)) from error
        for step in added:
            skipped.pop(step["id"], None)
        if sources is not None:
            sources.note_produced_rows(recipe, updated, operation)
        return updated

    return replay_operations({}, recipe_history, dict.fromkeys((*kinds, PROJECT_INPUT), apply_edit))


def replayed_recipe_sources(history, available_faces, saved_recipe):
    """Recover source identities for the rows present in a saved recipe."""
    if history is None:
        return {}
    sources = RecipeSources()
    replayed = replay_recipe(history, available_faces, sources=sources)
    return sources.matching(replayed.state, saved_recipe)


def build_added_steps(operation):
    """Identify the construction and dimension rows produced by an operation."""
    if operation.kind == BUILD_ACTION:
        command = read_build_command(operation)
        if command.section in _ROW_SECTIONS:
            return ({"id": command.target, "label": command.arguments["name"] or command.target},)
        if command.section == "centre_sizes":
            recipe = command.apply({})
            return tuple(step for section in _ROW_SECTIONS for step in recipe.get(section, ()))
        return ()
    return ()


def is_suppressed_source(reason):
    """Recognize the explanation for a skipped step using suppressed geometry."""
    return bool(reason and reason.endswith(" is suppressed."))


def is_recipe_input(operation):
    """Tell whether the operation supplied a saved recipe or a change from an external recipe."""
    return is_project_input(operation) and "recipe" in operation.values


def is_build_edit(operation):
    """Tell whether the action changes a Build recipe."""
    return operation.kind in (BUILD_ACTION, _LOAD)


def is_recipe_load(operation):
    """Tell whether the operator replaced the recipe with a whole loaded recipe."""
    return operation.kind == _LOAD


def build_action_step(operation):
    """Show the subject and numeric parameters of a confirmed Build command."""
    if is_recipe_load(operation):
        return {}
    command = read_build_command(operation)
    return {"id": command.target, "label": command.arguments.get("name") or command.target,
            **command.arguments.get("parameters", {})}


def build_action_label(operation):
    """Describe a Build action consistently in the timeline and Undo menu."""
    if is_recipe_load(operation) or operation.values.get("source"):
        return "Load recipe"
    return read_build_command(operation).definition.label


def unavailable_recipe_edits(history, replayed):
    """Explain Build steps that could not be replayed in the current catalogue."""
    refused = {item.identity: item.reason for item in replayed.outcomes if item.reason}
    for operation in history.operations:
        if operation.identity not in refused:
            continue
        is_input = operation.kind == PROJECT_SEED or is_recipe_input(operation)
        label = "Saved recipe" if is_input else (build_action_step(operation).get("id") or build_action_label(operation))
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


def recipe_load_action(previous, recipe, name):
    """Record an explicitly loaded recipe as one replacement."""
    targets = tuple(sorted({face["face_id"] for face in recipe.get("faces", {}).values()}))
    values = {"recipe": recipe_geometry(recipe), "source": name, "adjustment": previous.solution.identity,
              "survey_inputs": list(previous.inputs)}
    return record_operation(_LOAD, targets=targets, values=values)


def prepare_recipe_edit(previous, action, history, available_faces, *, source_name=None):
    """Replay a confirmed Build action and any recipe input it read."""
    measured_recipe = recipe_from_result(previous)
    prefix = history.operations
    operations = ()
    if not prefix or prefix[0].kind != PROJECT_SEED:
        raise InvalidMeasurement("The Build history needs a starting state. Run cloudet migrate.")
    before = replay_recipe(history, available_faces).state
    if recipe_projection_differs(measured_recipe, before) and (source_name is not None or _needs_automatic_recipe(history, measured_recipe)):
        imported = recipe_load_action(previous, measured_recipe, source_name)
        values = {**imported.values, "automatic_recipe": source_name is None}
        operations = (*operations, record_operation(PROJECT_INPUT, targets=imported.targets, values=values))
    operations = (*operations, action)
    result = replay_recipe(OperationHistory((*prefix, *operations)), available_faces)
    identities = {action.identity for action in operations}
    refused = next((outcome.reason for outcome in result.outcomes if outcome.identity in identities and outcome.reason), None)
    if refused is not None:
        raise InvalidMeasurement(refused)
    return result.state, operations


def _needs_automatic_recipe(history, measured_recipe):
    return (bool(measured_recipe.get("automatic_dimensions"))
            and not any(is_build_edit(action) or is_recipe_input(action) for action in history.operations))


def _unevaluated_entries(assembly):
    recipe = assembly["recipe"]
    built = assembly["planes"].keys() | assembly["lines"].keys() | assembly["points"].keys()
    measured = {item["id"] for item in assembly["measurements"]}
    return {"construct": {item["id"]: item for item in (recipe.get("construct") or ()) if item["id"] not in built},
            "measures": {item["id"]: item for item in (recipe.get("measures") or ()) if item["id"] not in measured}}


def _action_failed_in_assembly(operation, assembly, missing):
    if operation.kind == BUILD_ACTION:
        command = read_build_command(operation)
        if command.section == "frame" and assembly.get("frame") is None:
            return "The display frame could not be calculated."
        unresolved = missing["construct"] | missing["measures"]
        failures = [step["id"] for step in build_added_steps(operation) if step["id"] in unresolved]
        return f"Geometry could not be calculated: {', '.join(failures)}." if failures else None
    recipe = operation.values["recipe"]
    frame = recipe.get("frame")
    if frame and assembly["recipe"].get("frame") == frame and assembly.get("frame") is None:
        return "The display frame could not be calculated."
    failures = [step["id"] for section in _ROW_SECTIONS for step in recipe.get(section) or ()
                if missing[section].get(step["id"]) == step]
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
    for operation in history.operations:
        identity = operation.identity
        if not is_build_edit(operation) or identity not in applied:
            continue
        reason = _action_failed_in_assembly(operation, assembly, missing)
        if reason is not None:
            outcomes[identity] = OperationOutcome(identity, OperationStatus.UNAVAILABLE, reason)
    return outcomes
