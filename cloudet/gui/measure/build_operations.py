"""Edit the survey recipe and publish its results through the shared window jobs."""

from dataclasses import replace
from functools import partial

import numpy as np

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from cloudet.gui.common.action_menu import action_menu
from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import ask_text, face_options
from cloudet.gui.measure.assembly_panes import BuildPane
from cloudet.gui.measure.build_actions import BuildActions
from cloudet.gui.measure.build_draft import BuildDraft
from cloudet.gui.measure.build_files import BuildFiles
from cloudet.gui.measure.build_history import BuildHistory
from cloudet.gui.measure.build_scene import BuildScene
from cloudet.gui.measure.centre_size_dialog import CentreSizeDialog
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.build_geometry import built_shapes
from cloudet.measure.centre_size_recipe import add_centre_sizes, opposite_face_pairs
from cloudet.measure.editable_recipe import (
    available_geometry, bind_choice, change_operation, operation_dependents, recipe_from_result,
)
from cloudet.measure.recipe_checks import build_frame_spec
from cloudet.measure.measure_export import measure_requirements
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, save_survey_recipe


class BuildOperations:
    """Connect assembly controls to the recorded fits and stable face IDs."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.build = BuildPane()
        self.actions = BuildActions()
        self.history = BuildHistory(self.window, self.build)
        self.file_operations = BuildFiles(page, self._save)
        self.record = None
        self.pending = ""
        self.owner = None
        self.wants_display_axes = False
        self.draft = None
        self.preview = None
        self.rows = ()
        self.shapes = {}
        self.marked, self.hidden = set(), set()
        self.focus = None
        self.requirements = {}
        self.width_labels = {}
        self.actions.begin.connect(lambda command: self._guard(partial(self.begin, command)))
        self.actions.apply.connect(lambda: self._guard(self.apply))
        self.actions.cancel.connect(self.cancel)
        self.actions.survey.connect(lambda: self.toggle_axes(False))
        self.actions.changed.connect(self._preview)
        self.actions.slot_chosen.connect(self._select_draft_slot)
        self.actions.fit.clicked.connect(lambda: self._guard(self.measure_faces))
        self.actions.load_recipe.clicked.connect(lambda: self._guard(self.file_operations.open_recipe))
        self.actions.save_recipe.clicked.connect(lambda: self._guard(partial(self.file_operations.write_recipe, self.record)))
        self.build.table.quantity_chosen.connect(self._choose_table_quantity)
        self.build.table.export_changed.connect(self.toggle_export)
        self.build.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.build.table.customContextMenuRequested.connect(self._quantity_menu)
        self.actions.export.clicked.connect(lambda: self._guard(self._export))

    def _guard(self, function):
        self.window.guard(function, workspace="measure")

    def select_object(self, owner):
        """Update which object the shortcut will use."""
        if self.owner != owner:
            self.owner = owner
            self._present()

    def show_record(self, record, *, retained=None):
        """Refresh the assembly views together after the saved result is adopted."""
        self.record = record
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
        self._present()
        aligned = self.wants_display_axes and bool(record and record.body["assembly"].get("frame"))
        self.actions.show_aligned(aligned)
        self.page.viewport.show_display_axes(aligned)
        self.history.read(record)

    def toggle_axes(self, enabled):
        """Use the chosen frame for the 3D scene and its pointer without changing measurements."""
        self.wants_display_axes = enabled
        self.actions.show_aligned(enabled)
        self.page.viewport.show_display_axes(enabled)

    @property
    def retained(self):
        """Whether the table is showing a result from before the current calculation."""
        return bool(self.pending)

    def _geometry(self):
        if self.editing_history:
            return self.draft.edit.geometry
        names = dict(face_options(self.page.objects.faces()))
        names.update((row.identity, row.name) for row in self.rows)
        return available_geometry(self.record, names)

    def _present(self):
        choices = self._geometry()
        editable = not self.window.files.read_only
        self.actions.set_available(choices, editable=editable, can_align={"point", "line"} <= {item.kind for item in choices})
        if self.editing_history:
            edit = self.draft.edit
            self.build.present(edit.saved_survey, edit.saved_rows, marked=self.marked,
                               requirements=measure_requirements(edit.saved_survey, edit.saved_rows))
            self.build.heading.setText("Saved results · editing an earlier operation")
        else:
            self.build.present(self.record, self.rows, marked=self.marked,
                               requirements=self.requirements, pending=self.pending)
        if self.focus is not None:
            self.build.table.choose(self.focus)
        self.actions.present_files(self.record, editable=editable, marked=self.marked, retained=self.retained)

    @property
    def shown_quantity_count(self):
        """Count the usable results in the Construction table."""
        rows = self.draft.edit.saved_rows if self.editing_history else self.rows
        return sum(bool(row.values) for row in rows)

    def _object_choices(self, geometry):
        if self.owner is None:
            return ()
        names = {face.id: face.name for face in self.page.objects.object(self.owner).faces}
        return tuple(replace(choice, label=names[choice.face_id]) for choice in geometry if choice.face_id in names)

    def describe_object(self):
        """Summarize the requested centre coordinates and their missing faces."""
        if self.owner is None:
            return ""
        owner = self.page.objects.object(self.owner)
        lines = [f"BUILD · {owner.name}"]
        record = self.record
        if record is not None and record.is_current:
            recipe = record.body["assembly"]["recipe"]
            shortcut = recipe.get("centre_sizes", {}).get(owner.id)
            if shortcut is not None:
                values = record.body["assembly"]["points"]
                built = [axis["axis"] for axis in shortcut["axes"] if axis.get("center") in values]
                if built:
                    lines.append("Centre: " + ", ".join(built))
                lines.extend(f"{axis['axis']}: cannot compute ({axis.get('reason', 'unavailable faces')})"
                             for axis in shortcut["axes"] if axis.get("center") not in values)
        return "\n".join(lines)

    def measure_faces(self):
        """Measure the assigned surfaces before any assembly is defined."""
        root = self.window.project_state.view.root
        if not self.window.project_state.view.scans.scans or not self.page.objects.faces():
            self.window.status("Add scans and objects with assigned faces first.", workspace="measure")
            return
        self.page.run_edit("Measuring the assigned faces …", self._fitting(root))

    def begin(self, command):
        """Ask for the first operand in the view, without a modal chooser."""
        if self.record is None or not self.record.is_current:
            raise UserError("Measure the current faces first.")
        self.draft = BuildDraft(command)
        name = self._default_draft_name()
        self.actions.start(self.draft, name, show_name=command not in ("centre", "align"))
        self.actions.apply_button.setVisible(command != "align")
        self.page.update_nominal()
        self._present()
        self._preview()

    def begin_edit(self, edit, number):
        """Populate the regular worksheet using the selected operation's original arguments."""
        operands = edit.operands
        first_empty = next((index for index, choice in enumerate(operands) if choice is None), 0 if operands else None)
        self.draft = BuildDraft(edit.worksheet_command, operands, chosen_slot=first_empty, edit=edit, number=number)
        effects = []
        if edit.dependent:
            effects.append(f"Uses {edit.original_label}: " + ", ".join(edit.dependent) + " (follows)")
        if edit.independent:
            effects.append("Not affected: " + ", ".join(edit.independent))
        title = " · ".join(part for part in (f"Edit {number}", self.draft.name, edit.original_label) if part)
        self.actions.start(self.draft, edit.original_label, title=title,
                           show_name=edit.name_visible, values=edit.step, effects="\n".join(effects))
        self.actions.apply_button.show()
        self.page.update_nominal()
        self._present()
        self._preview()

    @property
    def editing_history(self):
        """Keep historical Build results visible while they provide operands."""
        return self.draft is not None and self.draft.edit is not None

    def _default_draft_name(self):
        recipe = recipe_from_result(self.record)
        names = {row.get("label", row["id"]) for section in ("construct", "measures") for row in recipe[section]}
        number = 1
        while f"{self.draft.name} {number}" in names:
            number += 1
        return f"{self.draft.name} {number}"

    def cancel(self, *, restore=True):
        """Discard a preview and its ordered choices."""
        if self.draft is None:
            return
        editing = self.editing_history
        self.window.status_line.clear_owned(self.draft)
        self.draft = self.preview = None
        self.actions.close_editor()
        self.page.update_nominal()
        self.page.stages.show_build_hint("")
        if editing and restore:
            self.page.timeline.show_current_state()
        self._present()
        self.page.refresh_face_guides()

    def _select_draft_slot(self, index):
        if self.draft is not None:
            self.draft.select_slot(index)
            self._preview()

    def _preview(self):
        draft = self.draft
        if draft is None:
            return
        self.preview = None
        reason = ""
        ready = draft.edit is None and draft.complete and draft.command == "centre"
        name = self.actions.name.text().strip()
        if not draft.complete:
            kinds = " or ".join(sorted(draft.possible_kinds()))
            reason = (f"Apply becomes available after 1 {kinds} is chosen." if len(draft.slots) == 1 else
                      "Apply becomes available after all operands are chosen.")
        elif not name and not ready and (draft.edit is None or draft.edit.name_visible):
            reason = "Enter a name for the result."
        elif not ready:
            try:
                preview = draft.prepare(self.record, name, self.actions.parameters_values())
                if draft.edit is not None and preview[0] == draft.edit.original:
                    reason = "Choose another operand, value or name to apply the edit."
                else:
                    self.preview = preview
            except (ValueError, UserError) as error:
                reason = str(error)
        self.actions.show_selection(draft, ready=ready or (self.preview is not None and not reason), reason=reason)
        message = draft.prompt()
        if draft.edit is not None:
            instruction = "choose another operand or change the values"
            subject = " · ".join(part for part in (draft.name, draft.edit.original_label) if part)
            message = f"Editing {draft.number} · {subject} — {instruction}"
        elif reason and draft.complete:
            message = f"{draft.name} · {reason}"
        self.page.stages.show_build_hint(message)
        self.window.show_owned_status(draft, message, workspace="measure")
        self.page.refresh_face_guides()

    def apply(self):
        """Keep the construction only after Apply."""
        if not self.actions.apply_button.isEnabled() or self.draft is None:
            return
        if self.editing_history and self.preview is not None:
            self.page.timeline.apply_build_edit(self.draft.edit, self.preview[0])
        elif self.draft.command == "centre" and self.draft.complete:
            owner = self.page.objects.owner(self.draft.operands[0].face_id)
            self.select_object(owner.id)
            self.cancel()
            self._automatic_centre(owner)
        elif self.preview is not None:
            recipe, self.focus, _ = self.preview
            self.cancel()
            self._save(recipe)

    def choose_face(self, identity):
        """Consume a tree or 3D face selection when a Build command asks for it."""
        if self.page.stage is not MeasureStage.BUILD or self.draft is None:
            return
        choice = next((choice for choice in self._geometry() if choice.face_id == identity), None)
        if choice is not None:
            self._choose_operand(choice)

    def _choose_table_quantity(self, row):
        if row is not None and row.identity != self.focus:
            self.choose_quantity(row.identity)

    def choose_quantity(self, identity):
        """Synchronise Built and 3D before supplying the next requested operand."""
        self.focus = identity
        self.build.table.choose(identity)
        if self.draft is not None:
            choice = next((choice for choice in self._geometry() if choice.identity == identity and choice.face_id is None), None)
            if choice is not None:
                self._choose_operand(choice)
        self.page.refresh_face_guides()

    def _choose_operand(self, choice):
        draft = self.draft
        if not draft.add(choice):
            return
        if draft.edit is None and draft.command == "centre":
            owner = self.page.objects.owner(choice.face_id)
            if owner is None:
                draft.operands.clear()
                raise UserError("That face is unassigned. Choose a face of an object.")
        if draft.edit is None and draft.command == "align" and draft.complete:
            self._align(*draft.operands)
        else:
            self._preview()

    def _align(self, axis, origin):
        recipe = recipe_from_result(self.record)
        recipe["frame"] = build_frame_spec(axis=bind_choice(recipe, axis), origin=bind_choice(recipe, origin))
        self.cancel()
        self._save(recipe, show_frame=True)

    def _automatic_centre(self, owner):
        choices = self._object_choices(self._geometry())
        pairs = opposite_face_pairs(self.record, owner.faces, choices)
        recipe = add_centre_sizes(recipe_from_result(self.record), owner.id, owner.name, pairs)
        self._save(recipe)

    def use_nominal_size(self):
        """Enter a drawing dimension only when the user chooses it."""
        if self.owner is None:
            raise UserError("Select a face of an object first.")
        owner = self.page.objects.object(self.owner)
        recipe = recipe_from_result(self.record)
        previous = recipe.get("centre_sizes", {}).get(owner.id)
        choices = self._object_choices(self._geometry())
        dialog = CentreSizeDialog(self.window, owner, choices, previous)
        if self.window.dialogs.run(dialog) == QDialog.Accepted:
            self._save(add_centre_sizes(recipe, owner.id, owner.name, dialog.pairs()))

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
        draft = self.draft
        operand = draft.selected_operand if draft is not None else None
        kinds = draft.possible_kinds() if draft is not None else set()
        editable_results = {choice.identity for choice in draft.edit.geometry} if "result" in kinds else set()
        for row in self.rows:
            identity = row.identity
            if identity in self.shapes and identity not in self.hidden:
                errors = row.uncertainty.get("combined")
                sigma = (errors[0], row.sigma_units[0]) if errors else None
                scene.shape(identity, row.name, self.shapes[identity], selected=identity == self.focus or (operand is not None and identity == operand.identity),
                            marked=identity in self.marked, sigma=sigma,
                            approved=self.requirements.get(identity, {}).get("status") == "meets",
                            width_label=self.width_labels.get(identity),
                            selectable=draft is None or identity in editable_results or
                            (draft.command != "centre" and self.shapes[identity].kind in kinds),
                            exportable=draft is None)
        if self.draft is not None:
            for index, operand in enumerate(self.draft.operands, 1):
                anchor = self._operand_anchor(operand) if operand is not None else None
                if anchor is not None:
                    scene.operand(index, anchor)
        if self.preview is not None:
            _, _, preview = self.preview
            if preview is not None:
                scene.shape("", self.actions.name.text(), preview, preview=True)
        return scene

    def _operand_anchor(self, operand):
        if operand.face_id is not None:
            return self.record.body["faces"][operand.face_id].get("anchor_xyz_mm")
        shape = self.shapes.get(operand.identity)
        return None if shape is None else shape.anchor

    def toggle_export(self, identity):
        """Include only explicitly marked quantities in a GUI export."""
        if self.draft is not None:
            return
        self.marked.symmetric_difference_update((identity,))
        self._present()
        self.page.refresh_face_guides()

    def _export(self):
        self.file_operations.export(self.record, self.marked, self.actions.aligned.isChecked())

    def _quantity_menu(self, point: QPoint):
        row = self.build.table.record_at(self.build.table.indexAt(point))
        if row is None:
            return
        record = self.record
        editable = (self.draft is None and not self.window.files.read_only
                    and record is not None and record.is_current)

        def edit(run):
            return partial(self._guard, partial(self._edit_quantity, record, row, run)) if editable else None

        choices = (
            ("Rename…", edit(self._rename)),
            ("Delete", edit(self._delete)),
            ("Show" if row.identity in self.hidden else "Hide", partial(self._toggle_quantity, row.identity)),
        )
        action_menu(self.build.table, self.build.table.viewport().mapToGlobal(point), choices)

    def _edit_quantity(self, record, row, run):
        if self.record is not record or not record.is_current:
            raise UserError("The measured geometry changed. Select its row again.")
        run(row)

    def _toggle_quantity(self, identity):
        self.hidden.symmetric_difference_update((identity,))
        self.page.refresh_face_guides()

    def _rename(self, row):
        name = ask_text(self.window, "Rename geometry", row.name, row.name)
        if name:
            self._save(change_operation(recipe_from_result(self.record), row.identity, rename=name))

    def _delete(self, row):
        recipe = recipe_from_result(self.record)
        references = operation_dependents(recipe, row.identity)
        detail = "\nAlso delete the steps that use it: " + ", ".join(references) if references else ""
        dialog = QMessageBox(QMessageBox.Warning, "Delete geometry", f"Delete {row.name}?{detail}",
                             QMessageBox.Yes | QMessageBox.Cancel, self.window)
        if self.window.dialogs.run(dialog) == QMessageBox.Yes:
            self._save(change_operation(recipe, row.identity, remove=references))

    def _save(self, recipe, *, show_frame=None, loaded_from=None):
        root = self.window.project_state.view.root
        self.page.run_edit("Applying Build changes …",
                           self._fitting(root, recipe, show_frame, loaded_from=loaded_from))

    def _fitting(self, root, recipe=None, show_frame=None, *, loaded_from=None):
        try:
            if recipe is not None:
                yield partial(save_survey_recipe, root, self.record, recipe, loaded_from=loaded_from)
                record = yield partial(load_active_survey, root)
            else:
                record = yield partial(refit_after_edit, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Measure could not finish: {error}", workspace="measure")
            return
        if show_frame is not None:
            self.wants_display_axes = show_frame
        self.page.faces.show_record(record)
        if recipe is not None:
            self.window.edit_history.refresh_undo()
            self.page.timeline.refresh_timeline()
        self.window.status("Build changes saved." if recipe is not None else "Measurements updated.", workspace="measure")
