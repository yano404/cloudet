"""Edit a Build step at the point where its inputs were available."""

from copy import deepcopy
from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects
from cloudet.measure.assembly_rows import assembly_geometry_labels, assembly_rows
from cloudet.measure.centre_size_recipe import OppositeFaces, add_centre_sizes
from cloudet.measure.editable_recipe import (
    GeometryChoice, available_geometry, bind_choice, change_operation, operation_dependents,
)
from cloudet.measure.frame import ALIGNED_KIND
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.recipe_checks import check_recipe
from cloudet.measure.ops import CONSTRUCTION_BY_OP, MEASURE_OPS, ScalarField
from cloudet.measure.recipe_bindings import recorded_face_bindings, restore_measured_bindings
from cloudet.measure.recipe_operations import (
    apply_recipe_edit, is_build_edit, replay_recipe,
)
from cloudet.measure.timeline import preview_measure_action
from cloudet.measure.timeline_build_edit import (
    FRAME_OPERANDS, geometry_edit_operands, recorded_build_revision, recorded_geometry_edit, remove_unused_bindings,
)
from cloudet.measure.timeline_retarget import require_timeline_action


_MEASURE_DEFINITIONS = {definition.op: definition for definition in MEASURE_OPS}


@dataclass(frozen=True)
class BuildStepEdit:
    """A recorded construction or dimension, with its original inputs and visible effects."""

    root: object
    version: str
    state: object
    saved_survey: object
    saved_rows: tuple
    operation: object
    before: dict
    original: dict
    section: str
    step: dict
    geometry: tuple
    dependent: tuple
    independent: tuple

    @property
    def single_result(self):
        """Whether to show a preview of a newly evaluated quantity."""
        return self.section in ("construct", "measures")

    @property
    def original_result_id(self):
        """Keep all later references to this result stable."""
        return self.step["id"]

    @property
    def original_label(self):
        """Show the operator's name or the original result name."""
        if self.section == "frame":
            return ""
        if self.section == "centre_sizes":
            return self.step["object"]
        if self.section == "geometry":
            return self.step["name"] or ""
        return self.step.get("label", self.original_result_id)

    @property
    def worksheet_command(self):
        """Use the same operation definition as the creation form."""
        if self.section == "frame":
            return "align"
        if self.section == "centre_sizes":
            return "centre"
        if self.section == "geometry":
            return self.step["command"]
        op = self.step["op"]
        if self.section == "construct":
            return CONSTRUCTION_BY_OP[op]
        return op.split("_", 1)[0]

    @property
    def name_visible(self):
        """Show a name input only if the saved operation names a result."""
        return self.single_result or self.worksheet_command == "rename"

    @property
    def scalar_fields(self):
        """Expose the same scalar fields as creation, including a recorded nominal size."""
        if self.section == "construct":
            return self.worksheet_command.scalars
        if self.section != "centre_sizes":
            return ()
        return tuple(ScalarField(f"{axis['axis']}_nominal", f"{axis['axis'].upper()} nominal offset",
                                 suffix=" mm", default=axis["nominal_offset_mm"])
                     for axis in self.step["axes"] if "nominal_offset_mm" in axis)

    @property
    def fields(self):
        """List the recorded result's operand fields in order."""
        if self.section == "frame":
            return tuple((key, label, kind) for key, (kind, label) in FRAME_OPERANDS.items() if key in self.step)
        if self.section == "centre_sizes":
            return tuple(((axis["axis"], side), f"{axis['axis'].upper()} · Face {side + 1}", "plane")
                         for axis in self.step["axes"] for side, source in enumerate(axis["faces"]) if source is not None)
        if self.section == "geometry":
            return (("source", "Geometry", "result"),)
        if self.section == "construct":
            return tuple((field.step_key, field.label, field.kind) for field in self.worksheet_command.operands)
        return tuple((field.key, field.label, field.kind) for field in _MEASURE_DEFINITIONS[self.step["op"]].operands)

    @property
    def operands(self):
        """Find the existing geometry by reference, retaining an empty slot when unavailable."""
        aliases = self.original.get("faces", {})
        faces = {choice.face_id: choice for choice in self.geometry if choice.face_id is not None}
        built = {choice.identity: choice for choice in self.geometry if choice.face_id is None}
        if self.section == "centre_sizes":
            axes = {axis["axis"]: axis for axis in self.step["axes"]}
            return [faces.get(axes[axis]["faces"][side]) for (axis, side), _, _ in self.fields]
        return [faces.get(aliases[source]["face_id"]) if source in aliases else built.get(source)
                for key, _, _ in self.fields for source in (self.step[key],)]

    def revise(self, operands, name, values):
        """Keep the result ID while updating its operands, scalars and display name."""
        name = name.strip()
        if self.name_visible and not name:
            raise InvalidMeasurement("Enter a name for the result.")
        if len(operands) != len(self.fields) or any(choice not in self.geometry or choice.kind != kind
                                                   for (_, _, kind), choice in zip(self.fields, operands)):
            raise InvalidMeasurement("Choose geometry available before this operation.")
        if self.section == "geometry":
            return self._revise_geometry(operands[0].identity, name)
        recipe = deepcopy(self.original)
        if self.section == "centre_sizes":
            self._revise_centre(recipe, operands, values)
        else:
            row = recipe["frame"] if self.section == "frame" else self._revise_result(recipe, name, values)
            row.update((key, bind_choice(recipe, choice)) for (key, _, _), choice in zip(self.fields, operands))
        remove_unused_bindings(self.before, recipe)
        check_recipe(deepcopy(recipe))
        return recipe

    def _revise_result(self, recipe, name, values):
        used = {row.get("label", row["id"]) for section in ("construct", "measures")
                for row in recipe.get(section, ()) if row["id"] != self.original_result_id}
        if name != self.original_label and name in used.union(self.dependent, self.independent):
            raise InvalidMeasurement("Enter a name that is not used by another result.")
        row = next(step for step in recipe[self.section] if step["id"] == self.original_result_id)
        row.update(values)
        if name != self.original_label:
            row["label"] = name
        return row

    def _revise_centre(self, recipe, operands, values):
        choices = {key: choice for (key, _, _), choice in zip(self.fields, operands)}
        pairs = [OppositeFaces(axis["axis"], choices.get((axis["axis"], 0)), choices.get((axis["axis"], 1)),
                               values.get(f"{axis['axis']}_nominal", axis.get("nominal_offset_mm")))
                 for axis in self.step["axes"]]
        for pair in pairs:
            if pair.first is not None and pair.first == pair.second:
                raise InvalidMeasurement("Choose two different faces for an axis.")
            if pair.nominal_offset_mm == 0:
                raise InvalidMeasurement("A nominal offset must be non-zero.")
        add_centre_sizes(recipe, self.original_result_id, self.original_label, pairs)

    def _revise_geometry(self, target, name):
        recipe = deepcopy(self.before)
        if self.worksheet_command == "rename":
            return change_operation(recipe, target, rename=name)
        return change_operation(recipe, target, remove=operation_dependents(recipe, target))

    def edit_values(self, recipe):
        """Encode a replacement at the original timeline position."""
        return recorded_build_revision(self.operation, self.before, recipe)


def _result_step(operation):
    sections = operation.values["sections"]
    rows = tuple((section, row) for section in ("construct", "measures")
                 for row in sections.get(section, {}).get("add", {}).values())
    if len(rows) == 1 and not any(change.get("remove") or change.get("edit") for section, change in sections.items()
                                  if section != "faces"):
        return rows[0]
    return None


def _compound_step(before, original, operation):
    changes = operation.values
    centre = changes["sections"].get("centre_sizes", {})
    owners = centre.get("add", {}).keys() | centre.get("edit", {}).keys()
    if len(owners) == 1:
        owner, = owners
        return "centre_sizes", {**original["centre_sizes"][owner], "id": owner}
    if original.get("frame") and original.get("frame") != before.get("frame"):
        return "frame", {**original["frame"], "id": None}
    edit = recorded_geometry_edit(before, operation)
    if edit is not None:
        return "geometry", {"id": edit.identity, "name": edit.name, "source": edit.identity,
                            "command": "delete" if edit.name is None else "rename", "definition": edit}
    return None


def _later_steps(history, revised, faces, affected):
    current = replay_recipe(history, faces).state
    earlier = {row["id"] for section in ("construct", "measures") for row in revised.get(section, ())}
    uses = {result for identity in affected for result in operation_dependents(current, identity)}
    dependent, independent = [], []
    for section in ("construct", "measures"):
        for row in current.get(section, ()):
            if row["id"] not in earlier:
                (dependent if row["id"] in uses else independent).append(row.get("label", row["id"]))
    return tuple(dependent), tuple(independent)


def _impact_sources(section, step):
    if section == "centre_sizes":
        return {key for axis in step["axes"] for key in axis.get("operations", ())}
    if section == "frame":
        return ALIGNED_KIND
    if section == "geometry":
        return {step["id"], step["name"]} - {None}
    return {step["id"]}


def _selectable_geometry(state, before, section, step):
    if section != "geometry":
        return available_geometry(state.record, assembly_geometry_labels(state.record.body, before))
    edit = step["definition"]
    alternatives = geometry_edit_operands(before, edit)
    row = next((row for row in before[edit.section] if row["id"] == edit.identity), None)
    current = () if row is None else (GeometryChoice(edit.identity, row.get("label", edit.identity), "result"),)
    return (*current, *(GeometryChoice(choice.identity, choice.label, "result")
                        for slot in alternatives for choice in slot.choices))


def read_build_step_edit(root, version, identity, *, cancelled):
    """Read the worksheet and the survey just before one recorded Build step."""
    with project_reader(root):
        history, operation = require_timeline_action(root, version, identity)
        if not is_build_edit(operation):
            return None
        state = preview_measure_action(root, version, identity, before=True, cancelled=cancelled)
        if state is None:
            return None
        if state.record is None:
            raise InvalidMeasurement(state.limitation or "No measured faces are available before this operation.")
        faces = {face.id for _, face in state.objects.faces()}
        prefix = history.timeline_prefix(identity, include_selected=False)
        before = replay_recipe(prefix, faces).state
        original = apply_recipe_edit(before, operation)
        original = restore_measured_bindings(original, operation, recorded_face_bindings(history).get(identity, {}))
        step = _result_step(operation) or _compound_step(before, original, operation)
        if step is None:
            return None
        section, row = step
        current = load_objects(root)
        current_faces = faces if current is None else {face.id for _, face in current.faces()}
        dependent, independent = _later_steps(history, original, current_faces, _impact_sources(section, row))
        geometry = _selectable_geometry(state, before, section, row)
        saved = load_active_survey(root)
        return BuildStepEdit(root, version, state, saved, assembly_rows(saved), operation, before, original,
                             section, row, geometry, dependent, independent)
