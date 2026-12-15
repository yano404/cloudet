"""Select the operands and preview a construction before the user saves it."""

from dataclasses import dataclass, field

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.gui.common.errors import UserError
from cloudet.data.survey.build_commands import result_command
from cloudet.measure.build_geometry import BuildGeometry, construction_preview, match_measurement
from cloudet.data.survey.editable_recipe import recipe_from_result
from cloudet.data.survey.ops import MEASURE_OPS


@dataclass(frozen=True)
class BuildPreview:
    """A checked recipe and the optional shape shown before applying it."""

    recipe: dict
    identity: str | None
    label: str
    shape: BuildGeometry | None
    command: object


@dataclass
class BuildDraft:
    """An ordered selection for one operation, independent of the scene."""

    command: object
    operands: list = field(default_factory=list)
    chosen_slot: int | None = None
    edit: object = None
    number: int | None = None

    @property
    def is_construction(self):
        """Tell whether the draft is backed by a geometry construction command."""
        return not isinstance(self.command, str)

    @property
    def name(self):
        """Name the command in the editor and in the viewport."""
        if self.is_construction:
            return self.command.menu_label
        if self.command == "centre":
            return "Centre and size"
        if self.command == "align":
            return "Align view"
        return {"rename": "Rename geometry", "delete": "Delete geometry"}.get(self.command, self.command.capitalize())

    @property
    def description(self):
        """Explain which geometry the command will produce."""
        if self.is_construction:
            if self.command.recipe_op == "offset":
                return "A plane parallel to a face, at a distance."
            return self.command.hint or f"Create a {self.command.result_kind} from the chosen geometry."
        return {"centre": "Use the faces of an object to find its centre and widths.",
                "align": "Use a line and a point for the display axes.",
                "distance": "Measure separation between the chosen geometry.",
                "angle": "Measure the angle between the chosen directions.",
                "rename": "Choose an earlier result and enter its new name.",
                "delete": "Choose the earlier result to remove."}[self.command]

    @property
    def parameter_fields(self):
        """Use the same numeric inputs for new and recorded commands."""
        if self.edit is not None:
            return self.edit.scalar_fields
        return self.command.scalars if self.is_construction else ()

    @property
    def slots(self):
        """Label the operand slots, including those that have not been filled."""
        if self.edit is not None:
            return tuple(label for _, label, _ in self.edit.fields)
        if self.is_construction:
            return tuple(operand.label for operand in self.command.operands)
        if self.command == "centre":
            return ("Object face",)
        if self.command == "align":
            return ("Z axis", "Origin")
        return ("First operand", "Second operand")

    @property
    def active_slot(self):
        """Return the operand currently offered to clicks."""
        if self.chosen_slot is not None:
            return self.chosen_slot
        if self.edit is not None:
            return next((index for index, choice in enumerate(self.operands) if choice is None), None)
        return len(self.operands) if not self.complete else None

    @property
    def selected_operand(self):
        """Return the existing choice in the slot that is being edited."""
        index = self.active_slot
        return self.operands[index] if index is not None and index < len(self.operands) else None

    @property
    def complete(self):
        """Tell whether every required operand has been chosen."""
        return len(self.operands) == len(self.slots) and all(choice is not None for choice in self.operands)

    def select_slot(self, index):
        """Choose an existing operand or the next empty slot to fill."""
        if index <= len(self.operands) and index < len(self.slots):
            self.chosen_slot = index

    def possible_kinds(self):
        """Return only the operand kinds that can continue the current choice."""
        index = self.active_slot
        if index is None:
            return set()
        if self.edit is not None:
            return {self.edit.fields[index][2]}
        if self.is_construction:
            fields = self.command.operands
            return {fields[index].kind} if index < len(fields) else set()
        if self.command in ("align", "centre"):
            fields = ("line", "point") if self.command == "align" else ("plane",)
            return {fields[index]} if index < len(fields) else set()
        if index >= 2:
            return set()
        retained = {slot: choice.kind for slot, choice in enumerate(self.operands) if slot != index}
        return {ordered[index] for definition in MEASURE_OPS if definition.op.startswith(self.command + "_")
                for kinds in [tuple(operand.kind for operand in definition.operands)]
                for ordered in (kinds, kinds[::-1])
                if all(ordered[slot] == kind for slot, kind in retained.items())}

    def add(self, choice):
        """Accept one correctly typed operand and keep its pick order."""
        slot = self.active_slot
        if choice.kind not in self.possible_kinds():
            return False
        if choice == self.selected_operand:
            return False
        if self.edit is None and any(previous == choice for index, previous in enumerate(self.operands) if index != slot):
            return False
        if self.command == "centre" and choice.face_id is None:
            return False
        if slot == len(self.operands):
            self.operands.append(choice)
        else:
            self.operands[slot] = choice
        if self.edit is None:
            self.chosen_slot = None
        return True

    def prompt(self):
        """Describe how many operands have been chosen in the current operation."""
        kinds = self.possible_kinds()
        if not kinds:
            return f"{self.name} · ready to apply"
        want = " or ".join(sorted(kinds))
        count = len(self.slots)
        chosen = sum(choice is not None for choice in self.operands)
        return f"{self.name} · choose 1 {want} ({chosen} of {count})"

    def prepare(self, record, label, values):
        """Check the recipe and preview the result with the common geometry evaluation."""
        if not self.complete:
            raise UserError("Choose the remaining operands first.")
        if self.edit is not None:
            command = self.edit.revise(self.operands, label, values)
            recipe = command.apply(self.edit.before)
            if self.edit.single_result:
                return self._geometry_preview(record, recipe, command, label)
            return BuildPreview(recipe, command.target, label, None, command)
        if self.is_construction:
            fields = self.command.operands
            choices = {field.step_key: choice for field, choice in zip(fields, self.operands)}
            op = self.command.recipe_op
        else:
            op, choices = match_measurement(self.command, tuple(self.operands))
        command = result_command(op, label, choices, values, measurement=not self.is_construction)
        recipe = command.apply(recipe_from_result(record))
        return self._geometry_preview(record, recipe, command, label)

    @staticmethod
    def _geometry_preview(record, recipe, command, label):
        try:
            shape = construction_preview(record, recipe, command.target)
        except (KeyError, CalculationRefused) as error:
            raise UserError(str(error)) from error
        return BuildPreview(recipe, command.target, label, shape, command)
