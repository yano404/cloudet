"""Offer the geometry available to a saved Build command."""

from cloudet.data.survey.assembly_rows import assembly_geometry_labels, recipe_geometry_labels
from cloudet.data.survey.build_commands import build_command_revision, read_build_command
from cloudet.data.survey.editable_recipe import GeometryChoice, available_geometry
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.history.operands import TimelineOperand


def build_choices(command, recipe, record):
    """List evaluated operands, or the earlier results that can be renamed or removed."""
    if command.section == "geometry":
        labels = recipe_geometry_labels(recipe)
        return tuple(GeometryChoice(row["id"], labels.get(row["id"], row["id"]), "result")
                     for row in recipe.get(command.arguments["section"], ()))
    if record is None:
        return ()
    return available_geometry(record, assembly_geometry_labels(record.body, recipe))


def _reference_identity(operand):
    return ("face", operand["face_id"]) if "face_id" in operand else ("result", operand["result_id"])


def _choice_identity(choice):
    return ("face", choice.face_id) if choice.face_id is not None else ("result", choice.identity)


def form_choices(form, geometry):
    """Locate the saved choices in the offered geometry by their stable identities."""
    by_identity = {_choice_identity(choice): choice for choice in geometry}
    return {key: by_identity.get(_reference_identity(operand)) for key, _, _, operand in form.operands}


def _location(command, key):
    section = command.section
    if section == "geometry":
        return (section,)
    if section == "frame":
        return section, key
    if section == "centre_sizes":
        return section, command.target, *key
    return section, command.target, key


def _label(command, field):
    if command.section == "geometry":
        return "Geometry to rename" if "name" in command.arguments else "Geometry to delete"
    if command.section in ("construct", "measures"):
        return f"{command.target} · {field}"
    return field


def _excluded(command, form, key):
    current = {name: _reference_identity(operand) for name, _, _, operand in form.operands}
    if command.section == "centre_sizes":
        return {identity for name, identity in current.items() if name[0] == key[0]}
    if getattr(command.definition.operation, "operands_must_differ", False):
        return set(current.values())
    return {current[key]}


def build_operands(command, recipe, record):
    """List alternate choices for each compatible worksheet slot."""
    form = command.worksheet(recipe)
    geometry = build_choices(command, recipe, record)
    for key, label, kind, _ in form.operands:
        excluded = _excluded(command, form, key)
        options = tuple(choice for choice in geometry if choice.kind == kind
                        and _choice_identity(choice) not in excluded)
        if options:
            yield TimelineOperand(_location(command, key), _label(command, label), options)


def build_operand_edit(operation, recipe, record, location, destination):
    """Revise one confirmed operand while keeping the result identities."""
    command = read_build_command(operation)
    slots = build_operands(command, recipe, record)
    slot = next((item for item in slots if item.location == location), None)
    choice = None if slot is None else next((item for item in slot.choices if item.identity == destination), None)
    if choice is None:
        raise InvalidMeasurement("That geometry is not available for this operand.")
    form = command.worksheet(recipe)
    choices = form_choices(form, build_choices(command, recipe, record))
    key = next(field for field in choices if _location(command, field) == location)
    choices[key] = choice
    if any(value is None for value in choices.values()):
        raise InvalidMeasurement("Another operand is unavailable. Open Edit to replace it.")
    revised = command.revise(choices, form.name, {})
    revised.apply(recipe)
    return build_command_revision(operation, revised)
