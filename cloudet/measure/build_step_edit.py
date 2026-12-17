"""Open the worksheet for a recorded Build command at its original point."""

from dataclasses import dataclass

from cloudet.data.files import project_reader
from cloudet.data.object_storage import load_objects
from cloudet.data.survey.assembly_rows import assembly_rows, recipe_geometry_labels
from cloudet.data.survey.build_commands import BuildCommand, BuildForm, build_command_revision, read_build_command
from cloudet.data.survey.editable_recipe import operation_dependents
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.recipe_operations import is_build_edit, is_recipe_load, replay_recipe
from cloudet.measure.history.rows import preview_measure_action
from cloudet.measure.history.build_edit import build_choices, form_choices
from cloudet.measure.history.retarget import require_timeline_action


@dataclass(frozen=True)
class BuildStepEdit:
    """One saved command and the geometry available when it was first executed."""

    root: object
    version: str
    state: object
    saved_survey: object
    saved_rows: tuple
    operation: object
    before: dict
    original: dict
    command: BuildCommand
    form: BuildForm
    geometry: tuple
    dependent: tuple
    independent: tuple
    _later_names: frozenset[str]

    @property
    def single_result(self):
        """Whether the operation produces one previewed result."""
        return self.command.section in ("construct", "measures")

    @property
    def original_label(self):
        """Show the command's saved display name."""
        return self.form.name

    @property
    def worksheet_command(self):
        """Use the same operation definition as the creation form."""
        return self.form.command

    @property
    def name_visible(self):
        """Show a name input only when the operation accepts one."""
        return self.form.names_result

    @property
    def scalar_fields(self):
        """Use the numeric controls for the recorded operation."""
        return self.form.scalars

    @property
    def step(self):
        """Read the values displayed in the numeric controls."""
        return self.form.parameters or {}

    @property
    def fields(self):
        """List the worksheet's operand fields in order."""
        return tuple((key, label, kind) for key, label, kind, _ in self.form.operands)

    @property
    def operands(self):
        """Keep an empty slot when the recorded geometry is unavailable."""
        return list(form_choices(self.form, self.geometry).values())

    def revise(self, operands, name, values):
        """Update the chosen fields while preserving the recorded operation."""
        name = name.strip()
        if self.name_visible and not name:
            raise InvalidMeasurement("Enter a name for the result.")
        if len(operands) != len(self.fields) or any(choice not in self.geometry or choice.kind != kind
                                                   for (_, _, kind), choice in zip(self.fields, operands)):
            raise InvalidMeasurement("Choose geometry available before this operation.")
        if self.single_result and name != self.original_label:
            self._require_new_name(name)
        return self.command.revise({key: choice for (key, _, _), choice in zip(self.fields, operands)}, name, values)

    def _require_new_name(self, name):
        names = {row.get("label", row["id"]) for group in ("construct", "measures")
                 for row in self.original.get(group, ()) if row["id"] != self.command.target}
        if name in names or name in self._later_names:
            raise InvalidMeasurement("Enter a name that is not used by another result.")

    def edit_values(self, command):
        """Keep the revised choices at the original timeline position."""
        return build_command_revision(self.operation, command)


def _later_steps(history, revised, faces, affected):
    current = replay_recipe(history, faces).state
    earlier = {row["id"] for section in ("construct", "measures") for row in revised.get(section, ())}
    uses = {result for identity in affected for result in operation_dependents(current, identity)}
    labels = recipe_geometry_labels(current)
    dependent, independent = [], []
    names = set()
    for section in ("construct", "measures"):
        for row in current.get(section, ()):
            identity = row["id"]
            if identity not in earlier:
                saved_name = row.get("label", identity)
                names.add(saved_name)
                (dependent if identity in uses else independent).append(labels.get(identity, saved_name))
    return tuple(dependent), tuple(independent), frozenset(names)


def read_build_step_edit(root, version, identity, *, cancelled):
    """Read the worksheet and measured inputs from just before a saved command."""
    with project_reader(root):
        history, operation = require_timeline_action(root, version, identity)
        if not is_build_edit(operation) or is_recipe_load(operation):
            return None
        state = preview_measure_action(root, version, identity, before=True, cancelled=cancelled)
        if state is None:
            return None
        if state.record is None:
            raise InvalidMeasurement(state.limitation or "No measured faces are available before this operation.")
        faces = {face.id for _, face in state.objects.faces()}
        prefix = history.timeline_prefix(identity, include_selected=False)
        before = replay_recipe(prefix, faces).state
        command = read_build_command(operation)
        original = command.apply(before)
        form = command.worksheet(before)
        current = load_objects(root)
        current_faces = faces if current is None else {face.id for _, face in current.faces()}
        dependent, independent, later_names = _later_steps(history, original, current_faces, command.impact_sources(original))
        geometry = build_choices(command, before, state.record)
        saved = load_active_survey(root)
        return BuildStepEdit(root, version, state, saved, assembly_rows(saved), operation, before, original,
                             command, form, geometry, dependent, independent, later_names)
