"""Present measured quantities and manage their selection and visibility."""

from functools import partial

import numpy as np

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QMessageBox

from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text
from cloudet.gui.measure.assembly_panes import BuildPane
from cloudet.gui.measure.build_scene import BuildScene
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.data.survey.build_commands import geometry_command
from cloudet.measure.build_geometry import built_shapes
from cloudet.data.survey.editable_recipe import operation_dependents, recipe_from_result
from cloudet.measure.measure_export import measure_requirements


class BuildResultsView:
    """Own the Construction table, its scene marks and actions on a result."""

    def __init__(self, page, save_recipe, choose_quantity, present):
        self.page = page
        self.window = page.window
        self.save_recipe = save_recipe
        self.choose_quantity = choose_quantity
        self.present = present
        self.panel = BuildPane()
        self.rows = ()
        self.shapes = {}
        self.marked, self.hidden = set(), set()
        self.focus = None
        self.requirements = {}
        self.width_labels = {}
        self.pending = ""
        table = self.panel.table
        table.quantity_chosen.connect(self._table_quantity)
        table.export_changed.connect(self.toggle_export)
        table.setContextMenuPolicy(Qt.CustomContextMenu)
        table.customContextMenuRequested.connect(self._quantity_menu)

    def adopt_survey(self, record, retained):
        """Adopt the saved result or retain the table while a solution is being recalculated."""
        self.pending = ""
        if retained is not None:
            same_adjustment = retained.solution.identity == self.window.project_state.view.adjustment_id
            self.pending = "Previous results · recalculating" if same_adjustment else "Previous solution · recalculating"
        name = self.window.files.active_solution_name()
        self.rows = assembly_rows(record or retained, solution_label=name)
        recipe = recipe_from_result(record)
        self.shapes = built_shapes(record, recipe, [row.identity for row in self.rows])
        self.width_labels = self._width_positions(recipe)
        self.requirements = measure_requirements(record, self.rows)
        if record is not None and record.is_current:
            identities = set(self.shapes)
            self.marked.intersection_update(identities)
            self.hidden.intersection_update(identities)

    @property
    def rebuilding(self):
        """Whether the table has retained a result while its replacement is calculated."""
        return bool(self.pending)

    @property
    def shown_quantity_count(self):
        """Count the usable saved results shown in the Construction table."""
        draft = self.page.assembly.draft
        rows = draft.edit.saved_rows if draft is not None and draft.edit is not None else self.rows
        return sum(bool(row.values) for row in rows)

    def present_quantities(self):
        """Show the saved table alongside the geometry available to the current operation."""
        draft = self.page.assembly.draft
        if draft is not None and draft.edit is not None:
            edit = draft.edit
            self.panel.present(edit.saved_survey, edit.saved_rows, marked=self.marked,
                               requirements=measure_requirements(edit.saved_survey, edit.saved_rows))
            self.panel.heading.setText("Saved results · editing an earlier operation")
        else:
            self.panel.present(self.page.faces.record, self.rows, marked=self.marked,
                               requirements=self.requirements, pending=self.pending)
        if self.focus is not None:
            self.panel.table.choose(self.focus)

    def focus_quantity(self, identity):
        """Keep the current table row aligned with the geometry selection."""
        self.focus = identity
        self.panel.table.choose(identity)

    def _table_quantity(self, row):
        if row is not None and row.identity != self.focus:
            self.choose_quantity(row.identity)

    def _width_positions(self, recipe):
        positions = {}
        for shortcut in recipe.get("centre_sizes", {}).values():
            axes = {axis["size"]: index for index, axis in enumerate(shortcut["axes"])
                    if axis.get("size") in self.shapes}
            if axes:
                anchor = np.mean([self.shapes[identity].anchor for identity in axes], axis=0)
                positions.update((identity, (index, anchor)) for identity, index in axes.items())
        return positions

    def scene(self, display):
        """Add built geometry, its export marks and the current preview to 3D."""
        scene = BuildScene(display)
        if self.page.stage is not MeasureStage.BUILD:
            return scene
        draft = self.page.assembly.draft
        operand = draft.selected_operand if draft is not None else None
        kinds = draft.possible_kinds() if draft is not None else set()
        editable_results = {choice.identity for choice in draft.edit.geometry} if "result" in kinds else set()
        for row in self.rows:
            identity = row.identity
            if identity in self.shapes and identity not in self.hidden:
                errors = row.uncertainty.get("combined")
                sigma = (errors[0], row.sigma_units[0]) if errors else None
                selected = identity == self.focus or (operand is not None and identity == operand.identity)
                scene.shape(identity, row.name, self.shapes[identity], selected=selected,
                            marked=identity in self.marked, sigma=sigma,
                            approved=self.requirements.get(identity, {}).get("status") == "meets",
                            width_label=self.width_labels.get(identity),
                            selectable=draft is None or identity in editable_results or
                            (draft.command != "centre" and self.shapes[identity].kind in kinds),
                            exportable=draft is None)
        if draft is not None:
            for index, operand in enumerate(draft.operands, 1):
                anchor = self._operand_anchor(operand) if operand is not None else None
                if anchor is not None:
                    scene.operand(index, anchor)
        prepared = self.page.assembly.preview
        if prepared is not None and prepared.shape is not None:
            scene.shape("", prepared.label, prepared.shape, preview=True)
        return scene

    def _operand_anchor(self, operand):
        if operand.face_id is not None:
            return self.page.faces.record.body["faces"][operand.face_id].get("anchor_xyz_mm")
        shape = self.shapes.get(operand.identity)
        return None if shape is None else shape.anchor

    def toggle_export(self, identity):
        """Include only explicitly marked quantities in a GUI export."""
        if self.page.assembly.draft is not None:
            return
        self.marked.symmetric_difference_update((identity,))
        self.present()
        self.page.refresh_face_guides()

    def _quantity_menu(self, point: QPoint):
        row = self.panel.table.record_at(self.panel.table.indexAt(point))
        if row is None:
            return
        record = self.page.faces.record
        editable = (self.page.assembly.draft is None and not self.window.files.read_only
                    and record is not None and record.is_current)

        def edit(run):
            if not editable:
                return None
            action = partial(self._edit_quantity, record, row, run)
            return partial(self.window.guard, action, workspace="measure")

        choices = (
            ("Rename…", edit(self._rename)),
            ("Delete", edit(self._delete)),
            ("Show" if row.identity in self.hidden else "Hide", partial(self._toggle_quantity, row.identity)),
        )
        action_menu(self.panel.table, self.panel.table.viewport().mapToGlobal(point), choices)

    def _edit_quantity(self, record, row, run):
        if self.page.faces.record is not record or not record.is_current:
            raise UserError("The measured geometry changed. Select its row again.")
        run(row)

    def _toggle_quantity(self, identity):
        self.hidden.symmetric_difference_update((identity,))
        self.page.refresh_face_guides()

    def _rename(self, row):
        name = ask_text(self.window, "Rename geometry", row.name, row.name)
        if name:
            self.save_recipe(geometry_command(recipe_from_result(self.page.faces.record), row.identity, name=name))

    def _delete(self, row):
        recipe = recipe_from_result(self.page.faces.record)
        references = operation_dependents(recipe, row.identity)
        detail = "\nAlso delete the steps that use it: " + ", ".join(references) if references else ""
        dialog = QMessageBox(QMessageBox.Warning, "Delete geometry", f"Delete {row.name}?{detail}",
                             QMessageBox.Yes | QMessageBox.Cancel, self.window)
        if self.window.dialogs.run(dialog) == QMessageBox.Yes:
            self.save_recipe(geometry_command(recipe, row.identity))
