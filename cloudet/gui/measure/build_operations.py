"""Edit the survey recipe and publish its results through the shared window jobs."""

from dataclasses import replace
from functools import partial

from PySide6.QtWidgets import QDialog

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.object_dialogs import face_options
from cloudet.gui.measure.build_actions import BuildActions
from cloudet.gui.measure.build_draft import BuildDraft
from cloudet.gui.measure.build_files import BuildFiles
from cloudet.gui.measure.build_history import BuildHistory
from cloudet.gui.measure.build_results_view import BuildResultsView
from cloudet.gui.measure.centre_size_dialog import CentreSizeDialog
from cloudet.gui.measure.stages import MeasureStage
from cloudet.data.survey.build_commands import centre_command, frame_command
from cloudet.measure.centre_face_choices import opposite_face_pairs
from cloudet.data.survey.editable_recipe import available_geometry, recipe_from_result
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, save_survey_build, save_survey_recipe

class BuildOperations:
    """Connect assembly controls to the recorded fits and stable face IDs."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.actions = BuildActions(self.window.preferences)
        self.results = BuildResultsView(page, self._save, self._present)
        self.history = BuildHistory(self.window, self.results.panel)
        self.file_operations = BuildFiles(page, self._load_recipe)
        self.owner = None
        self.wants_display_axes = False
        self.draft = None
        self.preview = None
        self.actions.begin.connect(lambda command: self._guard(partial(self.begin, command)))
        self.actions.apply.connect(lambda: self._guard(self.apply))
        self.actions.cancel.connect(self.cancel)
        self.actions.survey.connect(lambda: self.toggle_axes(False))
        self.actions.changed.connect(self._preview)
        self.actions.slot_chosen.connect(self._select_draft_slot)
        self.actions.fit.clicked.connect(lambda: self._guard(self.measure_faces))
        self.actions.load_recipe.clicked.connect(lambda: self._guard(self.file_operations.open_recipe))
        self.actions.save_recipe.clicked.connect(lambda: self._guard(partial(self.file_operations.write_recipe, self.page.faces.record)))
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
        self.results.adopt_survey(record, retained)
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

    def _geometry(self):
        if self.editing_history:
            return self.draft.edit.geometry
        names = dict(face_options(self.page.objects.faces()))
        names.update((row.identity, row.name) for row in self.results.rows)
        return available_geometry(self.page.faces.record, names)

    def _present(self):
        choices = self._geometry()
        editable = not self.window.files.read_only
        self.actions.set_available(choices, editable=editable, can_align={"point", "line"} <= {item.kind for item in choices})

        self.results.present_quantities()
        self.actions.present_files(self.page.faces.record, editable=editable,
                                   marked=self.results.marked, retained=self.results.rebuilding)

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
        record = self.page.faces.record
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
        record = self.page.faces.record
        if record is None or not record.is_current:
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
        recipe = recipe_from_result(self.page.faces.record)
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
                preview = draft.prepare(self.page.faces.record, name, self.actions.parameters_values())
                if draft.edit is not None and preview.recipe == draft.edit.original:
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
            self.page.timeline.apply_build_edit(self.draft.edit, self.preview.command)
        elif self.draft.command == "centre" and self.draft.complete:
            owner = self.page.objects.owner(self.draft.operands[0].face_id)
            self.select_object(owner.id)
            self.cancel()
            self._automatic_centre(owner)
        elif self.preview is not None:
            command = self.preview.command
            identity = self.preview.identity
            self.cancel()
            self.page.browser.choose_construction(identity)
            self._save(command)

    def choose_face(self, identity):
        """Consume a tree or 3D face selection when a Build command asks for it."""
        if self.page.stage is not MeasureStage.BUILD or self.draft is None:
            return
        choice = next((choice for choice in self._geometry() if choice.face_id == identity), None)
        if choice is not None:
            self._choose_operand(choice)

    def choose_quantity(self, identity):
        """Choose a result from 3D through the shared catalogue selection."""
        if identity == self.results.selected_result:
            self.present_construction(identity)
            self.page.refresh_face_guides()
        else:
            self.page.browser.choose_construction(identity)

    def present_construction(self, identity):
        """Highlight the producing step and supply a requested construction operand."""
        self.page.timeline.show_result_selection(identity)
        self.choose_construction_operand(identity)

    def choose_construction_operand(self, identity):
        """Offer a constructed result to the active worksheet."""
        if self.page.stage is not MeasureStage.BUILD or self.draft is None:
            return
        choice = next((choice for choice in self._geometry()
                       if choice.identity == identity and choice.face_id is None), None)
        if choice is not None:
            self._choose_operand(choice)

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
        command = frame_command({"axis": axis, "origin": origin}, {"flip_z": False})
        self.cancel()
        self._save(command, show_frame=True)

    def _automatic_centre(self, owner):
        choices = self._object_choices(self._geometry())
        pairs = opposite_face_pairs(self.page.faces.record, owner.faces, choices)
        self._save(centre_command(owner.id, owner.name, pairs))

    def use_nominal_size(self):
        """Enter a drawing dimension only when the user chooses it."""
        if self.owner is None:
            raise UserError("Select a face of an object first.")
        owner = self.page.objects.object(self.owner)
        recipe = recipe_from_result(self.page.faces.record)
        previous = recipe.get("centre_sizes", {}).get(owner.id)
        choices = self._object_choices(self._geometry())
        dialog = CentreSizeDialog(self.window, owner, choices, previous)
        if self.window.dialogs.run(dialog) == QDialog.Accepted:
            self._save(centre_command(owner.id, owner.name, dialog.pairs()))

    def _export(self):
        self.file_operations.export(self.page.faces.record, self.results.marked, self.actions.aligned.isChecked())

    def _save(self, command, *, show_frame=None):
        root = self.window.project_state.view.root
        action = partial(save_survey_build, root, self.page.faces.record, command)
        self.page.run_edit("Applying Build changes …", self._fitting(root, action, show_frame))

    def _load_recipe(self, recipe, *, loaded_from):
        root = self.window.project_state.view.root
        action = partial(save_survey_recipe, root, self.page.faces.record, recipe, loaded_from=loaded_from)
        self.page.run_edit("Applying Build changes …", self._fitting(root, action))

    def _fitting(self, root, save=None, show_frame=None):
        try:
            if save is not None:
                yield save
                record = yield partial(load_active_survey, root)
            else:
                record = yield partial(refit_after_edit, root)
        except (OSError, ValueError) as error:
            self.window.status(f"Measure could not finish: {error}", workspace="measure")
            return
        if show_frame is not None:
            self.wants_display_axes = show_frame
        self.page.faces.show_record(record)
        if save is not None:
            self.window.edit_history.refresh_undo()
            self.page.timeline.refresh_timeline()
        self.window.status("Build changes saved." if save is not None else "Measurements updated.", workspace="measure")
