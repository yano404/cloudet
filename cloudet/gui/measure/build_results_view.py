"""Present measured quantities and manage their selection and visibility."""

from functools import partial

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMessageBox

from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.commands import command
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text
from cloudet.gui.common.record_items import KEY_ROLE
from cloudet.gui.measure.build_catalogue import build_catalogue_rows, centre_notices, combined_uncertainty_text
from cloudet.gui.measure.build_scene import BuildScene
from cloudet.gui.measure.stages import MeasureStage
from cloudet.gui.project_selection import ConstructionKey, FaceKey
from cloudet.data.survey.assembly_rows import recipe_geometry_labels
from cloudet.data.survey.build_commands import geometry_command
from cloudet.measure.build_geometry import built_shapes
from cloudet.data.survey.editable_recipe import operation_dependents, recipe_from_result
from cloudet.measure.export_selection import displayed_assembly_rows, export_choices, export_selection
from cloudet.measure.measure_export import measure_requirements
from cloudet.measure.measure_records import save_survey_export


_EXPORT_COLUMN = 3  # Marks appear after the name, value and uncertainty.


class BuildResultsView:
    """Present constructions and their shared selection in the catalogue and 3D."""

    def __init__(self, page, save_recipe):
        self.page = page
        self.window = page.window
        self.save_recipe = save_recipe
        self.rows = ()
        self.shapes = {}
        self.hidden = set()
        self.requirements = {}
        self.width_labels = {}
        self.pending = ""
        self.survey = None
        self.page.browser.model.export_changed.connect(self._change_export)
        tree = self.page.browser.tree
        tree.clicked.connect(self._choose_from_browser)
        tree.doubleClicked.connect(self._edit_from_browser)
        accept = command(tree, "Use selected item", lambda: self._choose_from_browser(tree.currentIndex()),
                         shortcuts=(QKeySequence(Qt.Key_Return), QKeySequence(Qt.Key_Enter)))
        accept.setShortcutContext(Qt.WidgetShortcut)
        tree.addAction(accept)

    def adopt_survey(self, record, retained):
        """Adopt the saved result or retain the table while a solution is being recalculated."""
        self.pending = ""
        if retained is not None:
            same_adjustment = retained.solution.identity == self.window.project_state.view.adjustment_id
            self.pending = "Previous results · recalculating" if same_adjustment else "Previous solution · recalculating"
        name = self.window.files.active_solution_name()
        self.survey = record or retained
        self.rows = displayed_assembly_rows(self.survey, solution_label=name)
        recipe = recipe_from_result(record)
        self.shapes = built_shapes(record, recipe, [row.identity for row in self.rows])
        self.width_labels = self._width_positions(recipe)
        self.requirements = measure_requirements(record, self.rows)
        if record is not None and record.is_current:
            self.hidden.intersection_update(self.shapes)

    @property
    def marked(self):
        """Read the export choices in the displayed survey's recipe."""
        return frozenset(export_selection(self.survey))

    @property
    def can_mark(self):
        """Allow changes only on the active saved calculation."""
        return (self.survey is not None and self.survey.is_current and not self.rebuilding
                and not self.window.files.read_only and self.page.assembly.draft is None
                and not self.page.timeline.historical)

    @property
    def selected_result(self):
        """Read the result currently chosen in the shared project selection."""
        selected = self.window.project_state.selection.first(ConstructionKey)
        return selected.identity if selected is not None else None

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
        """Show the saved results alongside the geometry available to the current operation."""
        draft = self.page.assembly.draft
        if draft is not None and draft.edit is not None:
            edit = draft.edit
            survey, rows = edit.saved_survey, edit.saved_rows
            requirements = measure_requirements(survey, rows)
            caption = "Saved results · editing an earlier operation"
        else:
            survey, rows, requirements = self.survey, self.rows, self.requirements
            caption = self.pending or "Measure the assigned faces to start building."
            if not self.pending and survey is not None and survey.is_current:
                frame = "photogrammetry" if survey.body["frame"] == "photogrammetry" else "laser only"
                caption = f"Construction survey frame ({frame})"
        warnings = () if survey is None or not survey.is_current or self.pending else tuple(
            message for message in survey.body["assembly"]["warnings"] if message != "laser only — for diagnosis"
        )
        projection = build_catalogue_rows(rows, export_choices(survey), set(export_selection(survey)), requirements,
                                          retained=self.rebuilding, editable=self.can_mark)
        missing_inputs, centre_warnings = centre_notices(rows)
        self.page.browser.show_constructions(projection, caption, (*warnings, *centre_warnings), centre_note=missing_inputs)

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
        """Add built geometry and the current preview to 3D."""
        selected_result = self.selected_result
        scene = BuildScene(display, named_quantity=selected_result)
        if self.page.stage is not MeasureStage.BUILD:
            return scene
        draft = self.page.assembly.draft
        operand = draft.selected_operand if draft is not None else None
        kinds = draft.possible_kinds() if draft is not None else set()
        editable_results = {choice.identity for choice in draft.edit.geometry} if "result" in kinds else set()
        for row in self.rows:
            identity = row.identity
            if identity in self.shapes and identity not in self.hidden:
                selected = identity == selected_result or (operand is not None and identity == operand.identity)
                scene.shape(identity, row.name, self.shapes[identity], selected=selected,
                            uncertainty_text=combined_uncertainty_text(row) if row.measurement else "",
                            approved=self.requirements.get(identity, {}).get("status") == "meets",
                            width_label=self.width_labels.get(identity),
                            selectable=draft is None or identity in editable_results or
                            (draft.command != "centre" and self.shapes[identity].kind in kinds))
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

    def _change_export(self, key, checked):
        if not self.can_mark or self.page.stage is not MeasureStage.BUILD:
            return
        record = self.survey
        choices = export_choices(record)
        if isinstance(key, FaceKey):
            identity = next((row.identity for row in choices if row.face_id == key.identity), None)
        else:
            identity = next((row.identity for row in choices if row.identity == key.identity), None)
        if identity is not None:
            self.window.guard(partial(self._save_mark, record, identity, checked), workspace="measure")

    def _save_mark(self, record, identity, checked):
        marked = set(export_selection(record))
        if (identity in marked) == checked:
            return
        if checked:
            marked.add(identity)
        else:
            marked.discard(identity)
        ordered = [row.identity for row in export_choices(record, include_helpers=True) if row.identity in marked]
        self.window.status_now("Saving export selection …", workspace="measure")
        self.window.run_steps("Save export selection", self._save_mark_steps(record, ordered), workspace="measure")

    def _save_mark_steps(self, record, ordered):
        root = self.window.project_state.view.root
        updated = yield partial(save_survey_export, root, record, ordered)
        if self.page.faces.record is record:
            self.page.faces.show_record(updated)
        self.window.status("Saved export selection.", workspace="measure")

    def menu(self, identity, point):
        """Offer the actions for the quantity under the Browser pointer."""
        row = next((row for row in self.rows if row.identity == identity), None)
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
            ("Edit…", self.page.timeline.result_edit(identity) if editable else None),
            ("Rename…", edit(self._rename)),
            ("Delete", edit(self._delete)),
            ("Show" if row.identity in self.hidden else "Hide", partial(self._toggle_quantity, row.identity)),
        )
        tree = self.page.browser.tree
        action_menu(tree, tree.viewport().mapToGlobal(point), choices)

    def _choose_from_browser(self, index):
        if index.column() == _EXPORT_COLUMN:
            return
        key = index.data(KEY_ROLE)
        if isinstance(key, ConstructionKey):
            self.page.assembly.choose_construction_operand(key.identity)
        elif isinstance(key, FaceKey):
            self.page.assembly.choose_face(key.identity)

    def _edit_from_browser(self, index):
        key = index.data(KEY_ROLE)
        if not isinstance(key, ConstructionKey) or index.column() != 0 or self.page.assembly.draft is not None:
            return
        edit = self.page.timeline.result_edit(key.identity)
        if edit is not None:
            edit()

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
        detail = ""
        if references:
            labels = recipe_geometry_labels(recipe)
            names = ", ".join(labels.get(identity, identity) for identity in references)
            detail = f"\nAlso delete the steps that use it: {names}"
        dialog = QMessageBox(QMessageBox.Warning, "Delete geometry", f"Delete {row.name}?{detail}",
                             QMessageBox.Yes | QMessageBox.Cancel, self.window)
        if self.window.dialogs.run(dialog) == QMessageBox.Yes:
            self.save_recipe(geometry_command(recipe, row.identity))
