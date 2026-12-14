"""Display the project's shared catalogue and guard edits of its revision."""

from cloudet.data.objects import Objects
from cloudet.gui.common.errors import UserError
from cloudet.gui.project_catalogue import require_object_version


class MeasureCatalogue:
    """Present the same saved object records as the other workspaces."""

    def __init__(self, window, show_objects, show_notice, reload_faces):
        self.window = window
        self.show_objects = show_objects
        self.show_notice = show_notice
        self.reload_faces = reload_faces
        self._presented = None
        self._empty = Objects()
        self._timeline_objects = None

    def refresh(self):
        """Adopt the already-read assignments and load their measurement result."""
        self._show_saved_objects()
        self.reload_faces()

    def adopt_catalogue_changes(self, fields):
        """Present a newly adopted catalogue while Measure is active."""
        if "catalogue_objects" in fields and self.window.workspace == "measure" and self._timeline_objects is None:
            self._show_saved_objects()

    def show_timeline_projection(self, objects):
        """Show the chosen point in the catalogue's history, or restore the live rows."""
        self._timeline_objects = objects
        if objects is None:
            self._show_saved_objects()
        else:
            self._presented = objects
            self.show_objects(objects)

    def _show_saved_objects(self):
        objects = self.window.project_state.view.catalogue.objects or self._empty
        problem = self.window.files.object_read_problem()
        self.show_notice(f"Could not read objects: {problem}" if problem else "")
        if objects is not self._presented:
            self._presented = objects
            self.show_objects(objects)

    def require_version(self):
        """Use the displayed version, refusing a write against a different revision."""
        view = self.window.project_state.view
        objects = view.catalogue.objects or self._empty
        if objects is not self._presented:
            raise UserError("The displayed objects changed. Select the current rows before editing.")
        try:
            return require_object_version(view.root, objects)
        except ValueError as error:
            raise UserError(str(error)) from error
