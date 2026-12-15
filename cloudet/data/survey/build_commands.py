"""Record Build choices by command and project them onto an existing recipe."""

from copy import deepcopy
from dataclasses import dataclass, replace

from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.survey.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.data.survey.editable_recipe import (
    GeometryChoice, append_operation, bind_choice, change_operation, operation_dependents, operation_identity,
    recipe_from_result,
)
from cloudet.data.survey.frame_ids import ALIGNED_KIND
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.ops import CONSTRUCTION_OPS, MEASURE_OPS, ScalarField
from cloudet.data.survey.recipe_checks import build_frame_spec


BUILD_ACTION = "measure.build"
_FRAME_FIELDS = {
    "axis": ("line", "Z axis"), "origin": ("point", "Origin"),
    "yaw_line": ("line", "Yaw line"), "yaw_plane": ("plane", "Yaw plane"),
}


@dataclass(frozen=True)
class _Definition:
    section: str
    apply: object
    form: object
    revise: object
    label: str
    operation: object = None
    impact: object = None


@dataclass(frozen=True)
class BuildForm:
    """The choices and controls available when editing a command."""

    command: object
    name: str
    operands: tuple
    scalars: tuple = ()
    parameters: dict | None = None
    names_result: bool = False


@dataclass(frozen=True)
class BuildCommand:
    """A confirmed operation, its stable subject, and explicitly chosen values."""

    kind: str
    target: str | None
    arguments: dict

    @property
    def definition(self):
        """Resolve the single entry that applies and presents the command."""
        try:
            return _COMMANDS[self.kind]
        except KeyError as error:
            raise InvalidMeasurement(f"Unknown Build command: {self.kind!r}.") from error

    @property
    def section(self):
        """Identify the recipe entries produced by the command."""
        return self.definition.section

    def apply(self, recipe):
        """Return a recipe with this one command applied."""
        updated = deepcopy(recipe) if recipe else recipe_from_result(None)
        for section, empty in (("faces", {}), ("construct", []), ("measures", [])):
            if updated.get(section) is None:
                updated[section] = empty
        self.definition.apply(self, updated)
        return updated

    def worksheet(self, recipe):
        """Describe the same operation for the Build worksheet."""
        return self.definition.form(self, recipe)

    def revise(self, choices, name, values):
        """Keep the operation kind and its result identity while revising its inputs."""
        return self.definition.revise(self, choices, name, values)

    def recorded_values(self):
        """Encode the operation independently of the output recipe."""
        return {"command": self.kind, "target": self.target, "arguments": self.arguments}

    def face_targets(self):
        """Find the catalogue planes directly chosen for this operation."""
        operands = list(self.arguments.get("operands", {}).values())
        operands.extend(operand for pair in self.arguments.get("pairs", ()) for operand in pair["faces"] if operand)
        return tuple(sorted({operand["face_id"] for operand in operands if "face_id" in operand}))

    def impact_sources(self, recipe):
        """Identify the outputs whose later dependants may change."""
        impact = self.definition.impact
        return {self.target} if impact is None else impact(self, recipe)


def read_build_command(operation):
    """Decode the semantic command carried by a saved Build action."""
    values = operation.values
    return BuildCommand(values["command"], values["target"], values["arguments"])


def record_build_command(command, *, adjustment, inputs):
    """Give the confirmed command a permanent operation identity."""
    return record_operation(BUILD_ACTION, targets=command.face_targets(), values={
        **command.recorded_values(), "adjustment": adjustment, "survey_inputs": list(inputs),
    })


def build_command_revision(operation, command):
    """Replace the choices of a historical command without replacing its occurrence."""
    return {"targets": list(command.face_targets()), "values": {**operation.values, **command.recorded_values()}}


def _operand(choice):
    if choice.face_id is not None:
        return {"face_id": choice.face_id}
    return {"result_id": choice.identity}


def _geometry(operand, kind, label=""):
    if "face_id" in operand:
        face = operand["face_id"]
        return GeometryChoice(face, label, kind, face)
    return GeometryChoice(operand["result_id"], label, kind)


def result_command(action, name, choices, values, *, measurement=False):
    """Record the operands and values of a new construction or dimension."""
    identity = operation_identity(name, measurement=measurement)
    kind = f"measure.{action}" if measurement else f"construct.{action}"
    return BuildCommand(kind, identity, {"name": name.strip() if measurement else None,
                                        "operands": {key: _operand(choice) for key, choice in choices.items()},
                                        "parameters": dict(values)})


def centre_command(owner, name, pairs):
    """Keep the faces and any chosen nominal offset for each axis."""
    inputs = []
    for pair in pairs:
        choices = (pair.first, pair.second)
        nominal = pair.nominal_offset_mm if sum(choice is not None for choice in choices) == 1 else None
        inputs.append({"axis": pair.axis, "faces": [_operand(choice) if choice else None for choice in choices],
                       "labels": [choice.label if choice else "" for choice in choices],
                       "nominal_offset_mm": nominal})
    return BuildCommand("centre_size", owner, {"name": name, "pairs": inputs})


def frame_command(choices, settings):
    """Record the geometry and orientation chosen for the display axes."""
    return BuildCommand("frame.align", None, {"operands": {key: _operand(choice) for key, choice in choices.items()},
                                            "parameters": dict(settings)})


def geometry_command(recipe, identity, *, name=None):
    """Rename or delete the explicitly selected geometry."""
    section = next((group for group in ("construct", "measures")
                    if any(row["id"] == identity for row in recipe.get(group) or ())), None)
    if section is None:
        raise InvalidMeasurement("The target no longer exists.")
    kind = "geometry.delete" if name is None else "geometry.rename"
    return BuildCommand(kind, identity, {"section": section, **({} if name is None else {"name": name})})


def _result_fields(command):
    definition = command.definition.operation
    return tuple((getattr(field, "step_key", None) or field.key, field.label, field.kind)
                 for field in definition.operands)


def _apply_result(command, recipe):
    fields = command.arguments
    operation = {"id": command.target, "op": command.kind.split(".", 1)[1], **fields["parameters"]}
    if fields["name"] is not None:
        operation["label"] = fields["name"]
    choices = {key: _geometry(fields["operands"][key], kind) for key, _, kind in _result_fields(command)}
    append_operation(recipe, operation, choices, measurement=command.section == "measures")


def _result_form(command, _recipe):
    definition = command.definition.operation
    construct = command.section == "construct"
    worksheet = definition if construct else definition.op.split("_", 1)[0]
    operands = tuple((key, label, kind, command.arguments["operands"][key]) for key, label, kind in _result_fields(command))
    return BuildForm(worksheet, command.arguments["name"] or command.target, operands,
                     definition.scalars if construct else (), command.arguments["parameters"], names_result=True)


def _revise_result(command, choices, name, values):
    original = command.arguments
    label = original["name"] if name == (original["name"] or command.target) else name
    return replace(command, arguments={**original, "name": label,
                                       "operands": {key: _operand(choice) for key, choice in choices.items()},
                                       "parameters": {**original["parameters"], **values}})


def _apply_frame(command, recipe):
    parameters = command.arguments["parameters"]
    operands = {key: bind_choice(recipe, _geometry(value, _FRAME_FIELDS[key][0]))
                for key, value in command.arguments["operands"].items()}
    yaw_kind = "plane" if "yaw_plane" in operands else "line"
    chosen = build_frame_spec(axis=operands["axis"], origin=operands["origin"],
                              flip_z=parameters.get("flip_z", False), yaw_to=parameters.get("yaw_to"),
                              yaw_kind=yaw_kind, yaw_ref=operands.get(f"yaw_{yaw_kind}"))
    recipe["frame"] = {**operands, **parameters, **{key: value for key, value in chosen.items()
                                                   if key in operands or key in parameters}}


def _frame_form(command, _recipe):
    operands = command.arguments["operands"]
    return BuildForm("align", "", tuple((key, label, kind, operands[key]) for key, (kind, label) in _FRAME_FIELDS.items()
                                       if key in operands))


def _revise_frame(command, choices, _name, _values):
    return frame_command(choices, command.arguments["parameters"])


def _centre_pairs(command):
    for pair in command.arguments["pairs"]:
        first, second = (_geometry(value, "plane", label) if value else None
                         for value, label in zip(pair["faces"], pair["labels"]))
        yield OppositeFaces(pair["axis"], first, second, pair["nominal_offset_mm"])


def _apply_centre(command, recipe):
    add_centre_sizes(recipe, command.target, command.arguments["name"], tuple(_centre_pairs(command)))


def _centre_form(command, _recipe):
    pairs = command.arguments["pairs"]
    operands = tuple(((pair["axis"], side), f"{pair['axis'].upper()} · Face {side + 1}", "plane", operand)
                     for pair in pairs for side, operand in enumerate(pair["faces"]) if operand is not None)
    scalars = tuple(ScalarField(f"{pair['axis']}_nominal", f"{pair['axis'].upper()} nominal offset",
                                suffix=" mm", default=pair["nominal_offset_mm"])
                    for pair in pairs if pair["nominal_offset_mm"] is not None)
    return BuildForm("centre", command.arguments["name"], operands, scalars)


def _revise_centre(command, choices, _name, values):
    pairs = tuple(OppositeFaces(pair.axis, choices.get((pair.axis, 0)), choices.get((pair.axis, 1)),
                                values.get(f"{pair.axis}_nominal", pair.nominal_offset_mm))
                  for pair in _centre_pairs(command))
    return centre_command(command.target, command.arguments["name"], pairs)


def _apply_geometry(command, recipe):
    if not any(row["id"] == command.target for section in ("construct", "measures") for row in recipe[section]):
        raise InvalidMeasurement("The target no longer exists.")
    name = command.arguments.get("name")
    dependent = operation_dependents(recipe, command.target) if name is None else ()
    change_operation(recipe, command.target, rename=name, remove=dependent)


def _geometry_form(command, _recipe):
    name = command.arguments.get("name")
    source = ("source", "Geometry", "result", {"result_id": command.target})
    return BuildForm("delete" if name is None else "rename", name or "", (source,), names_result=name is not None)


def _revise_geometry(command, choices, name, _values):
    arguments = command.arguments if "name" not in command.arguments else {**command.arguments, "name": name}
    return replace(command, target=choices["source"].identity, arguments=arguments)


def _frame_impact(_command, _recipe):
    return set(ALIGNED_KIND)


def _centre_impact(command, recipe):
    centre = recipe.get("centre_sizes", {}).get(command.target, {})
    return {identity for axis in centre.get("axes", ()) for identity in axis.get("operations", ())}


def _geometry_impact(command, _recipe):
    name = command.arguments.get("name")
    return {command.target, name} - {None}


_COMMANDS = {
    **{f"construct.{definition.recipe_op}": _Definition(
        "construct", _apply_result, _result_form, _revise_result,
        definition.recipe_op.replace("_", " ").capitalize(), definition) for definition in CONSTRUCTION_OPS},
    **{f"measure.{definition.op}": _Definition(
        "measures", _apply_result, _result_form, _revise_result,
        definition.op.replace("_", " ").capitalize(), definition) for definition in MEASURE_OPS},
    "frame.align": _Definition("frame", _apply_frame, _frame_form, _revise_frame, "Align view", impact=_frame_impact),
    "centre_size": _Definition("centre_sizes", _apply_centre, _centre_form, _revise_centre, "Centre and size",
                              impact=_centre_impact),
    "geometry.rename": _Definition("geometry", _apply_geometry, _geometry_form, _revise_geometry, "Rename geometry",
                                   impact=_geometry_impact),
    "geometry.delete": _Definition("geometry", _apply_geometry, _geometry_form, _revise_geometry, "Delete geometry",
                                   impact=_geometry_impact),
}
