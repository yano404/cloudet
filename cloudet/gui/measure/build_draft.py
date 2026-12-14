"""Select the operands and preview a construction before the user saves it."""

from dataclasses import dataclass, field

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.gui.common.errors import UserError
from cloudet.measure.build_geometry import construction_preview, match_measurement
from cloudet.measure.editable_recipe import add_operation, operation_identity, recipe_from_result
from cloudet.measure.ops import MEASURE_OPS


@dataclass
class BuildDraft:
    """An ordered selection for one operation, independent of the scene."""

    command: object
    operands: list = field(default_factory=list)

    @property
    def is_construction(self):
        return not isinstance(self.command, str)

    @property
    def name(self):
        if self.is_construction:
            return self.command.menu_label.split(" → ")[-1] if " → " in self.command.menu_label else self.command.menu_label
        return self.command.capitalize()

    def possible_kinds(self):
        """Return only the operand kinds that can continue the current choice."""
        index = len(self.operands)
        if self.is_construction:
            fields = self.command.operands
            return {fields[index].kind} if index < len(fields) else set()
        if self.command in ("align", "centre"):
            fields = ("line", "point") if self.command == "align" else ("plane",)
            return {fields[index]} if index < len(fields) else set()
        if index >= 2:
            return set()
        return {ordered[index] for definition in MEASURE_OPS if definition.op.startswith(self.command + "_")
                for kinds in [tuple(operand.kind for operand in definition.operands)]
                for ordered in (kinds, kinds[::-1])
                if ordered[:index] == tuple(choice.kind for choice in self.operands)}

    def add(self, choice):
        """Accept one correctly typed operand and keep its pick order."""
        if choice.kind not in self.possible_kinds() or choice in self.operands:
            return False
        if self.command == "centre" and choice.face_id is None:
            return False
        self.operands.append(choice)
        return True

    def prompt(self):
        """Describe the next pick without making the user match names or IDs."""
        if self.command == "centre":
            return "Click a face of the object whose centre and widths you want."
        if self.command == "align":
            return "Click a line for Z." if not self.operands else "Click a point for the origin."
        kinds = self.possible_kinds()
        if not kinds:
            return "Name the result and press Apply."
        want = " or ".join(sorted(kinds))
        position = ("first", "second", "third", "next")[min(len(self.operands), 3)]
        return f"Click the {position} {want} in 3D, the object tree, or Construction."

    def prepare(self, record, label, values):
        """Check the recipe and preview the result with the common geometry evaluation."""
        if self.possible_kinds():
            raise UserError("Choose the remaining operands first.")
        if self.is_construction:
            fields = self.command.operands
            choices = {field.step_key: choice for field, choice in zip(fields, self.operands)}
            op = self.command.recipe_op
        else:
            op, choices = match_measurement(self.command, tuple(self.operands))
        measurement = not self.is_construction
        recipe = add_operation(recipe_from_result(record), action=op, name=label, choices=choices,
                               values=values, measurement=measurement)
        identity = operation_identity(label, measurement=measurement)
        try:
            shape = construction_preview(record, recipe, identity)
        except (KeyError, CalculationRefused) as error:
            raise UserError(str(error)) from error
        return recipe, identity, shape
