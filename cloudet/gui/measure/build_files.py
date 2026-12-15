"""Read and publish the recipe and geometry files chosen in Build."""

from functools import partial
from pathlib import Path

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

    def export(self, record, marked, aligned):
        """Choose where the shared exporter writes the marked quantities."""
        if record is None or not record.is_current or not marked:
            raise UserError("Mark at least one measured quantity in the view.")
        root = self.window.project_state.view.root
        path = self.window.dialogs.save_file("Export geometry", root / GEOMETRY_EXPORT_NAME, "JSON files (*.json)")
        if path:
            self.window.run_steps("Export geometry", self._export_steps(root, path, record, tuple(sorted(marked)), aligned),
                                  workspace="measure")

    def _export_steps(self, root, path, record, chosen, aligned):
        output = yield partial(export_measure, root, path, expected=record, chosen=chosen,
                               aligned=aligned)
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
