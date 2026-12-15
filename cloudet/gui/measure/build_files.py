"""Read and publish the recipe and geometry files chosen in Build."""

from functools import partial
from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from cloudet.gui.common.errors import UserError
from cloudet.data.survey.editable_recipe import recipe_from_result
from cloudet.measure.measure_export import GEOMETRY_EXPORT_NAME, export_measure, geometry_summary_path
from cloudet.measure.recipe_files import load_recipe, save_portable_recipe, scoped_face_recipe


class BuildFiles:
    """Share the survey's exporters from the Build file dialogs."""

    def __init__(self, page, adopt):
        self.page = page
        self.window = page.window
        self.adopt = adopt
        self.recipe_controls = self._recipe_controls()
        self.export_controls = self._export_controls()
        self.page.browser.mount_export(self.export_controls)

    def _recipe_controls(self):
        controls = QWidget()
        layout = QHBoxLayout(controls)
        layout.setContentsMargins(0, 0, 0, 0)
        self.open_button = QPushButton("Load recipe…")
        self.save_button = QPushButton("Save recipe…")
        self.open_button.clicked.connect(lambda: self._guard_file_command(self.open_recipe))
        self.save_button.clicked.connect(lambda: self._guard_file_command(partial(self.write_recipe, self.page.faces.record)))
        for button in (self.open_button, self.save_button):
            button.setEnabled(False)
            layout.addWidget(button)
        return controls

    def _export_controls(self):
        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(8, 0, 8, 0)
        self.aligned = QCheckBox("Also write aligned coordinates")
        self.export_button = QPushButton("Export geometry…")
        self.export_button.clicked.connect(lambda: self._guard_file_command(self.export))
        self.export_hint = QLabel(objectName="muted", wordWrap=True)
        for widget in (self.aligned, self.export_button, self.export_hint):
            layout.addWidget(widget)
        return controls

    def _guard_file_command(self, action):
        self.window.guard(action, workspace="measure")

    def present_file_choices(self, record, *, editable, marked, retained, drafting):
        """Keep both panes on the same currently available measurement."""
        current = record is not None and record.is_current and not retained
        ready = current and not drafting
        self.open_button.setEnabled(ready and editable)
        self.save_button.setEnabled(ready and bool(record.body["assembly"]["recipe"].get("faces")))
        self.export_button.setEnabled(ready and bool(marked))
        aligned = current and bool(record.body["assembly"].get("aligned"))
        self.aligned.setEnabled(ready and aligned)
        if not aligned:
            self.aligned.setChecked(False)
        if retained:
            hint = "Wait for the measurements to finish."
        elif not current:
            hint = "Measure the geometry to export it."
        elif marked:
            hint = f"{len(marked)} marked. Marked rows are written."
        else:
            hint = "Nothing marked. Mark rows in Browser to export them."
        self.export_hint.setText(hint)
        self.export_hint.setVisible(bool(hint))
        self.export_button.setToolTip("Write the marked geometry." if marked else hint)

    def export(self):
        """Choose where the shared exporter writes the marked quantities."""
        record = self.page.faces.record
        marked = self.page.assembly.results.marked
        if record is None or not record.is_current or not marked:
            raise UserError("Mark at least one measured quantity in Browser.")
        root = self.window.project_state.view.root
        path = self.window.dialogs.save_file("Export geometry", root / GEOMETRY_EXPORT_NAME, "JSON files (*.json)")
        if path:
            self.window.run_steps("Export geometry", self._export_steps(root, path, record, self.aligned.isChecked()),
                                  workspace="measure")

    def _export_steps(self, root, path, record, aligned):
        output = yield partial(export_measure, root, path, expected=record, aligned=aligned)
        self.window.status(f"Wrote {output.name} and {geometry_summary_path(output).name}.", workspace="measure")

    def write_recipe(self, record):
        """Write the current recipe with object and face names for reuse."""
        root = self.window.project_state.view.root
        path = self.window.dialogs.save_file("Save recipe", root / "recipe.json", "JSON files (*.json)")
        if path:
            recipe = recipe_from_result(record)
            self.window.run_steps("Save recipe", self._write_recipe_steps(root, path, recipe), workspace="measure")

    def _write_recipe_steps(self, root, path, recipe):
        target = yield partial(save_portable_recipe, root, path, recipe, self.page.objects)
        self.window.status(f"Saved {target.name}.", workspace="measure")

    def open_recipe(self):
        """Resolve the chosen file's face names in this project's catalogue."""
        source = self.window.dialogs.open_file("Load recipe", "JSON files (*.json)")
        if source:
            recipe = scoped_face_recipe(load_recipe(source), self.page.objects)
            self.adopt(recipe, loaded_from=Path(source).name)
