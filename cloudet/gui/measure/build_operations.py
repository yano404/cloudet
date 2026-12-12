"""Edit the survey recipe and publish its results through the shared window jobs."""

from dataclasses import replace
from functools import partial

import numpy as np

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QDialog, QMenu, QMessageBox

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.object_dialogs import ask_text, face_options
from cloudet.gui.measure.assembly_panes import BuildPane, DimensionsPane
from cloudet.gui.measure.build_actions import BuildActions
from cloudet.gui.measure.build_draft import BuildDraft
from cloudet.gui.measure.build_scene import BuildScene
from cloudet.gui.measure.centre_size_dialog import CentreSizeDialog
from cloudet.gui.measure.stages import MeasureStage
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.assembly_history import compare_assembly, saved_assemblies
from cloudet.measure.build_geometry import built_shapes
from cloudet.measure.centre_size_recipe import add_centre_sizes, opposite_face_pairs
from cloudet.measure.editable_recipe import (
    available_geometry, bind_choice, change_operation, operation_dependents, recipe_from_result,
)
from cloudet.measure.recipe_checks import build_frame_spec
from cloudet.measure.recipe_files import load_recipe, save_portable_recipe, scoped_face_recipe
from cloudet.measure.measure_export import (
    GEOMETRY_EXPORT_NAME, export_measure, geometry_summary_path, measure_requirements,
)
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, run_survey, save_survey_recipe


class BuildOperations:
    """Connect assembly controls to the recorded fits and stable face IDs."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.build = BuildPane()
        self.actions = BuildActions()
        self.dimensions = DimensionsPane()
        self.record = None
        self.retained = False
        self.owner = None
        self.wants_display_axes = False
        self.previous = None
        self.current_name = ""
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
        self.build.measure_faces.connect(lambda: self._guard(self.measure_faces))
        self.build.load_recipe.clicked.connect(lambda: self._guard(self.open_recipe))
        self.build.save_recipe.clicked.connect(lambda: self._guard(self.write_recipe))
        for table in (self.build.table, self.dimensions.table):
            table.quantity_chosen.connect(lambda row: self.choose_quantity(row.identity) if row else None)
            table.export_changed.connect(self.toggle_export)
        self.build.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.build.table.customContextMenuRequested.connect(self._quantity_menu)
        self.dimensions.export.clicked.connect(lambda: self._guard(self.export))
        self.build.history.chosen.connect(self._choose_comparison)
        queue = self.window.job_queue
        project = self.window.project_state
        self.history_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _cancelled: saved_assemblies(request.selection[0]),
            self._history_done, current=project.accepts, report_as="Saved Measure results",
        )
        self.comparison_reads = queue.latest(
            JobPurpose.REQUEST, lambda request: lambda _cancelled: compare_assembly(*request.selection),
            self._comparison_done, current=project.accepts, report_as="Measure comparison",
        )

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
        self.retained = retained is not None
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
        self.page.show_display_axes(self.wants_display_axes and bool(record and record.body["assembly"].get("frame")))
        self._read_history(record)

    def cancel_pending_reads(self):
        """Discard history requests on leaving the workspace."""
        self.history_reads.cancel()
        self.comparison_reads.cancel()

    def prefer_previous(self, identity):
        """Keep the previous measured adjustment selected after recalculating."""
        self.previous = identity

    def _read_history(self, record):
        self.cancel_pending_reads()
        if record is None or not record.is_current:
            self.build.history.present((), None)
            self.build.show_comparison(False)
            return
        project = self.window.project_state
        self.history_reads.request(project.request("assembly history", (project.view.root, record.solution.identity)))

    def _history_done(self, request, worker):
        if worker.error is not None:
            self.build.history.present((), None)
            self.build.show_comparison(False)
            self.window.status(f"Could not read earlier Measure results: {worker.error}", workspace="measure")
            return
        identity = request.selection[1]
        options = worker.result
        self.current_name = next((entry.label for entry in options if entry.identity == identity), identity)
        previous = self.build.history.present(tuple(entry for entry in options if entry.identity != identity), self.previous)
        self._choose_comparison(previous)

    def _choose_comparison(self, previous):
        self.comparison_reads.cancel()
        self.build.show_comparison(previous is not None)
        self.previous = None if previous is None else previous.identity
        if previous is not None:
            self.build.comparison.status(f"Reading the results of {previous.label} …")
            project = self.window.project_state
            self.comparison_reads.request(project.request(
                "assembly comparison", (project.view.root, previous, self.record, self.current_name),
            ))

    def _comparison_done(self, _request, worker):
        if worker.error is not None:
            self.build.comparison.status(f"Could not compare these results: {worker.error}")
        else:
            self.build.comparison.present(worker.result)

    def toggle_axes(self, enabled):
        """Use the chosen frame for the 3D scene and its pointer without changing measurements."""
        self.wants_display_axes = enabled
        self.page.show_display_axes(enabled)

    def _geometry(self):
        names = dict(face_options(self.page.objects.faces()))
        names.update((row.identity, row.name) for row in self.rows)
        return tuple(choice if choice.identity not in names else replace(choice, label=names[choice.identity])
                     for choice in available_geometry(self.record, names))

    def _present(self):
        choices = self._geometry()
        editable = not self.window.files.read_only
        self.actions.set_available(choices, editable=editable, can_align={"point", "line"} <= {item.kind for item in choices})
        self.build.present(self.record, self.rows, editable=editable, marked=self.marked, requirements=self.requirements,
                           retained=self.retained)
        self.dimensions.present(self.record, self.rows, self.marked, self.requirements, retained=self.retained)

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
        definition = self.draft.command if self.draft.is_construction else None
        self.actions.start(definition, self.draft.name, show_name=command not in ("centre", "align"))
        self._preview()

    def cancel(self):
        """Discard a preview and its ordered choices."""
        self.draft = self.preview = None
        self.actions.editor.hide()
        self.page.stages.show_build_hint("")
        self.page.refresh_face_guides()

    def _preview(self):
        draft = self.draft
        if draft is None:
            return
        self.preview = None
        message = draft.prompt()
        if not draft.possible_kinds() and self.actions.name.text().strip():
            try:
                self.preview = draft.prepare(self.record, self.actions.name.text(), self.actions.parameters_values())
            except (ValueError, UserError) as error:
                message = str(error)
        self.actions.show_selection(draft.operands, ready=self.preview is not None)
        self.page.stages.show_build_hint(message)
        self.page.refresh_face_guides()

    def apply(self):
        """Keep the construction only after Apply."""
        if self.preview is not None:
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

    def choose_quantity(self, identity):
        """Synchronise Built and 3D before supplying the next requested operand."""
        self.focus = identity
        self.build.table.choose(identity)
        self.dimensions.table.choose(identity)
        if self.draft is not None:
            choice = next((choice for choice in self._geometry() if choice.identity == identity and choice.face_id is None), None)
            if choice is not None:
                self._choose_operand(choice)
        self.page.refresh_face_guides()

    def _choose_operand(self, choice):
        draft = self.draft
        if not draft.add(choice):
            return
        if draft.command == "centre":
            owner = self.page.objects.owner(choice.face_id)
            if owner is None:
                draft.operands.clear()
                raise UserError("That face is unassigned. Choose a face of an object.")
            self.select_object(owner.id)
            self.cancel()
            self._automatic_centre(owner)
        elif draft.command == "align" and len(draft.operands) == 2:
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
        for row in self.rows:
            identity = row.identity
            if identity in self.shapes and identity not in self.hidden:
                errors = row.uncertainty.get("combined")
                sigma = (errors[0], row.sigma_units[0]) if errors else None
                scene.shape(identity, row.name, self.shapes[identity], selected=identity == self.focus,
                            marked=identity in self.marked, sigma=sigma,
                            approved=self.requirements.get(identity, {}).get("status") == "meets",
                            width_label=self.width_labels.get(identity),
                            selectable=self.draft is None or (
                                self.draft.command != "centre" and self.shapes[identity].kind in self.draft.possible_kinds()),
                            exportable=self.draft is None)
        if self.draft is not None:
            for index, operand in enumerate(self.draft.operands, 1):
                anchor = self._operand_anchor(operand)
                if anchor is not None:
                    scene.operand(index, anchor)
        if self.preview is not None:
            _, _, preview = self.preview
            scene.shape("", self.actions.name.text(), preview, preview=True)
        return scene

    def _operand_anchor(self, operand):
        if operand.face_id is not None:
            return self.record.body["faces"][operand.face_id].get("anchor_xyz_mm")
        shape = self.shapes.get(operand.identity)
        return None if shape is None else shape.anchor

    def toggle_export(self, identity):
        """Include only explicitly marked quantities in a GUI export."""
        self.marked.symmetric_difference_update((identity,))
        self._present()
        self.page.refresh_face_guides()

    def export(self):
        """Choose where the shared exporter writes the marked quantities."""
        record = self.record
        if record is None or not record.is_current or not self.marked:
            raise UserError("Mark at least one measured quantity in the view.")
        root = self.window.project_state.view.root
        path = self.window.dialogs.save_file("Export geometry", root / GEOMETRY_EXPORT_NAME, "JSON files (*.json)")
        if path:
            self.window.run_steps("Export geometry", self._export_steps(root, path, record, tuple(sorted(self.marked))),
                                  workspace="measure")

    def _export_steps(self, root, path, record, chosen):
        output = yield partial(export_measure, root, path, expected=record, chosen=chosen,
                               aligned=self.dimensions.aligned.isChecked())
        self.window.status(f"Wrote {output.name} and {geometry_summary_path(output).name}.", workspace="measure")

    def write_recipe(self):
        """Write the current recipe with object and face names for reuse."""
        root = self.window.project_state.view.root
        path = self.window.dialogs.save_file("Save recipe", root / "recipe.json", "JSON files (*.json)")
        if path:
            recipe = recipe_from_result(self.record)
            self.window.run_steps("Save recipe", self._write_recipe_steps(root, path, recipe), workspace="measure")

    def _write_recipe_steps(self, root, path, recipe):
        target = yield partial(save_portable_recipe, root, path, recipe, self.page.objects)
        self.window.status(f"Saved {target.name}.", workspace="measure")

    def open_recipe(self):
        """Resolve the chosen file's face names in this project's catalogue."""
        source = self.window.dialogs.open_file("Load recipe", "JSON files (*.json)")
        if source:
            recipe = scoped_face_recipe(load_recipe(source), self.page.objects)
            self._save(recipe)

    def _quantity_menu(self, point: QPoint):
        item = self.build.table.itemAt(point)
        if item is None:
            return
        row = self.build.table.rows[item.row()]
        menu = QMenu(self.build.table)
        rename = menu.addAction("Rename")
        delete = menu.addAction("Delete")
        visibility = menu.addAction("Show" if row.identity in self.hidden else "Hide")
        editable = not self.window.files.read_only and self.record is not None and self.record.is_current
        rename.setEnabled(editable)
        delete.setEnabled(editable)
        selected = menu.exec(self.build.table.viewport().mapToGlobal(point))
        if selected is rename:
            self._guard(partial(self._rename, row))
        elif selected is delete:
            self._guard(partial(self._delete, row))
        elif selected is visibility:
            self.hidden.symmetric_difference_update((row.identity,))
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

    def _save(self, recipe, *, show_frame=None):
        root = self.window.project_state.view.root
        self.page.run_edit("Saving the assembly recipe and measuring …", self._fitting(root, recipe, show_frame))

    def _fitting(self, root, recipe=None, show_frame=None):
        saved_recipe = False
        try:
            if recipe is not None:
                yield partial(save_survey_recipe, root, self.record, recipe)
                saved_recipe = True
                self.page.faces.show_record(None)
                yield partial(run_survey, root)
                record = yield partial(load_active_survey, root)
            else:
                record = yield partial(refit_after_edit, root)
        except (OSError, ValueError) as error:
            lead = "Recipe saved. " if saved_recipe else ""
            self.window.status(f"{lead}Measure could not finish: {error}", workspace="measure")
            return
        if show_frame is not None:
            self.wants_display_axes = show_frame
        self.page.faces.show_record(record)
        self.window.status("Assembly measured and saved.", workspace="measure")
