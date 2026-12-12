"""Record catalogue edits and apply their inverses through the window's history."""

from dataclasses import dataclass
from functools import partial

from cloudet.measure.survey_workflow import refit_after_edit


@dataclass(frozen=True)
class RestoredCatalogue:
    """The catalogue adopted after Undo and the face to show, if any."""

    objects: object
    refit: bool = False
    face: str | None = None


class CatalogueEdits:
    """Publish catalogue Undo only after its recorded inputs have been restored."""

    def __init__(self, window):
        self.window = window

    def remember(self, label, root, undo, *, refit=False):
        """Register a saved object or face edit."""
        if undo is not None:
            self.remember_choice(label, root, partial(self._restore_objects, root, undo, refit))

    def remember_choice(self, label, root, restore, *, face=None, kind=None):
        """Register a saved choice and its scoped inverse."""
        self.window.edit_history.remember_operation(label, root, partial(self._reverse, root, label, restore),
                                                    face=face, kind=kind)

    @staticmethod
    def _restore_objects(root, undo, refit):
        return RestoredCatalogue(undo.apply(root), refit)

    def _reverse(self, root, label, restore, saved):
        window = self.window
        workspace = window.workspace
        status = f"Undoing {label.lower()} …"
        window.status_now(status, workspace=workspace)
        window.run_steps(status, self._restore_steps(root, restore, saved, workspace), workspace=workspace)

    def _restore_steps(self, root, restore, saved, workspace):
        window = self.window
        try:
            result = yield restore
        except (OSError, KeyError, ValueError) as error:
            window.status(f"Undo could not be saved: {error}", workspace=workspace)
            return
        saved()
        message = "Catalogue edit undone."
        measure = window.measure_page if workspace == "measure" else None
        if workspace == "register":
            window.register_panes.objects_tab.publish_object_edit(result.objects, completed=message)
        if measure is not None:
            measure.apply_objects(result.objects, refitting=result.refit)
            if result.face is not None:
                measure.browser.choose_face(result.face)
        if result.refit:
            try:
                record = yield partial(refit_after_edit, root)
            except (OSError, ValueError) as error:
                message += f" Measure could not finish: {error}"
            else:
                if measure is not None:
                    measure.faces.show_record(record)
        elif measure is not None:
            measure.faces.reload()
        if workspace != "register" or result.refit:
            window.status(message, workspace=workspace)
