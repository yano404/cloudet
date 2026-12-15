"""Display the project's shared catalogue and guard edits of its revision."""

from cloudet.data.objects import Objects
from cloudet.gui.common.errors import UserError
from cloudet.gui.project_catalogue import require_object_version


class MeasureCatalogue:
    """Present the same saved object records as the other workspaces."""

    def __init__(self, page):
        self.page = page
        self.window = page.window
        self._empty = Objects()
        self._presented = None
        self._timeline_objects = None

    @property
    def displayed_catalogue(self):
        """Return the adopted catalogue, including the empty state before its first read."""
        return self._empty if self._presented is None else self._presented

    def refresh(self):
        """Adopt the already-read assignments and load their measurement result."""
        self._show_saved_objects()
        self.page.faces.reload()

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
            self._show_objects(objects)

    def _show_saved_objects(self):
        objects = self.window.project_state.view.catalogue.objects or self._empty
        problem = self.window.files.object_read_problem()
        self.page.browser.show_notice(f"Could not read objects: {problem}" if problem else "")
        if objects is not self._presented:
            self._show_objects(objects)

    def _show_objects(self, objects):
        self._presented = objects
        self.page.browser.refresh_catalogue()
        faces = self.page.faces
        self.page.show_fit_usage(faces.record, retained=faces.retained)

    def adopt_saved_objects(self, objects, *, refitting=False):
        """Publish saved assignments and clear the fit if their geometry is being recalculated."""
        if refitting:
            self.page.faces.show_record(None)
        self.window.project_state.publish_objects(objects)

    def adopt_undo(self, restored, _message):
        """Show the assignments restored by Undo and return to its face."""
        self.adopt_saved_objects(restored.objects, refitting=restored.refit is not None)
        if restored.face is not None:
            self.page.browser.choose_face(restored.face)

    def refresh_undo_fits(self, restored):
        """Reopen an undone approval or reload the fits after other catalogue edits."""
        if restored.approval_version is not None and restored.face is not None:
            updated = yield from self.page.inspection.refresh_reopened_approval(
                restored.face, restored.approval_version, restored.objects.saved_version,
            )
            if updated:
                return self.page.inspection.notice
        self.page.faces.reload()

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
