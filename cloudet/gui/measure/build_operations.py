"""Edit the survey recipe and publish its results through the shared window jobs."""

from dataclasses import replace
from functools import partial

from PySide6.QtWidgets import QDialog

from cloudet.gui.common.errors import UserError
from cloudet.gui.common.jobs import JobPurpose
from cloudet.gui.common.object_dialogs import face_options
from cloudet.gui.measure.assembly_panes import BuildPane, DimensionsPane
from cloudet.gui.measure.build_forms import DisplayFrameDialog, OperationDialog
from cloudet.gui.measure.centre_size_dialog import CentreSizeDialog
from cloudet.gui.measure.measure_export_dialog import MeasureExportDialog
from cloudet.measure.assembly_rows import assembly_rows
from cloudet.measure.assembly_history import compare_assembly, saved_assemblies
from cloudet.measure.centre_size_recipe import add_centre_sizes
from cloudet.measure.editable_recipe import add_operation, available_geometry, bind_choice, recipe_from_result
from cloudet.measure.measure_export import default_measure_export_name, export_choices, export_measure
from cloudet.measure.measure_records import load_active_survey
from cloudet.measure.survey_workflow import refit_after_edit, run_survey, save_survey_recipe


class BuildOperations:
    """Connect assembly controls to the recorded fits and stable face IDs."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self.build = BuildPane()
        self.dimensions = DimensionsPane()
        self.record = None
        self.owner = None
        self.wants_display_axes = False
        self.previous = None
        self.current_name = ""
        self.build.operation.connect(lambda operation, measuring: self._guard(partial(self.operation, operation, measuring)))
        self.build.configure_frame.connect(lambda: self._guard(self.configure_frame))
        self.build.display_frame.connect(lambda enabled: self._guard(partial(self.toggle_axes, enabled)))
        self.build.measure_faces.connect(lambda: self._guard(self.measure_faces))
        self.build.centre_and_size.connect(lambda: self._guard(self.centre_and_size))
        self.build.table.quantity_chosen.connect(self.page.show_construction)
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

    def show_record(self, record):
        """Refresh the assembly views together after the saved result is adopted."""
        self.record = record
        self._present()
        enabled = self.wants_display_axes and self.build.axes.isEnabled()
        self.build.display_axes_checked(enabled)
        self.page.show_display_axes(enabled)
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
        self.build.display_axes_checked(enabled)
        self.page.show_display_axes(enabled)

    def _geometry(self):
        names = dict(face_options(self.page.objects.faces()))
        return available_geometry(self.record, names)

    def _present(self):
        rows = assembly_rows(self.record)
        choices = self._geometry()
        self.build.present(self.record, rows, choices, editable=not self.window.files.read_only,
                           object_has_faces=bool(self._object_choices(choices)))
        self.dimensions.present(self.record, rows)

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

    def operation(self, definition, measuring):
        """Ask for operands and append one recipe step."""
        dialog = OperationDialog(self.window, definition, self._geometry(), measuring=measuring)
        if self.window.dialogs.run(dialog) != QDialog.Accepted:
            return
        name, choices, values = dialog.values()
        action = definition.op if measuring else definition.recipe_op
        recipe = add_operation(recipe_from_result(self.record), action=action, name=name, choices=choices,
                               values=values, measurement=measuring)
        self._save(recipe)

    def configure_frame(self):
        """Choose an optional view frame for the saved constructions."""
        recipe = recipe_from_result(self.record)
        dialog = DisplayFrameDialog(self.window, self._geometry(), recipe.get("frame"))
        if self.window.dialogs.run(dialog) == QDialog.Accepted:
            frame = dialog.frame(partial(bind_choice, recipe))
            if frame is None:
                recipe.pop("frame", None)
            else:
                recipe["frame"] = frame
            self._save(recipe, show_frame=frame is not None)

    def centre_and_size(self):
        """Build independent centre coordinates from a selected object's opposite faces."""
        if self.owner is None:
            raise UserError("Select an object in the Browser.")
        owner = self.page.objects.object(self.owner)
        recipe = recipe_from_result(self.record)
        previous = recipe.get("centre_sizes", {}).get(owner.id)
        choices = self._object_choices(self._geometry())
        dialog = CentreSizeDialog(self.window, owner, choices, previous)
        if self.window.dialogs.run(dialog) == QDialog.Accepted:
            self._save(add_centre_sizes(recipe, owner.id, owner.name, dialog.pairs()))

    def export(self):
        """Choose the user's JSON and let the CLI's exporter write it."""
        record = self.record
        if record is None or not record.is_current:
            raise UserError("Measure the current faces before exporting.")
        root = self.window.project_state.view.root
        previous = record.body["assembly"]["recipe"].get("export") or ()
        dialog = MeasureExportDialog(self.window, export_choices(record), previous)
        if self.window.dialogs.run(dialog) != QDialog.Accepted:
            return
        name = default_measure_export_name(root, record)
        path = self.window.dialogs.save_file("Export Measure results", root / name, "JSON files (*.json)")
        if path:
            self.window.status_now("Exporting Measure results …", workspace="measure")
            self.window.run_steps("Export Measure results", self._export_steps(root, path, record, dialog.marked()),
                                  workspace="measure")

    def _export_steps(self, root, path, record, chosen):
        try:
            output = yield partial(export_measure, root, path, expected=record, chosen=chosen)
        except (OSError, ValueError) as error:
            self.window.status(f"Export could not finish: {error}", workspace="measure")
            return
        self.window.status(f"Measure results exported to {output.name}.", workspace="measure")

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
