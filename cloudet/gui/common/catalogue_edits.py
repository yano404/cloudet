"""Coordinate saved catalogue edits with the workspace that displays them."""

from dataclasses import dataclass
from functools import partial

from cloudet.gui.common.edit_history import UndoRecord
from cloudet.measure.survey_workflow import refit_after_edit


@dataclass(frozen=True)
class RestoredCatalogue:
    """The catalogue adopted after Undo and the face to show, if any."""

    objects: object
    refit: bool = False
    face: str | None = None


class CatalogueEdits:
    """Publish catalogue Undo results to the workspace that is displaying them."""

    def __init__(self, window):
        self.window = window
        self.listeners = {}

    def subscribe(self, workspace, restore, *, fitted=None, reload_fit=None):
        """Register the active workspace's handlers for a restored catalogue."""
        self.listeners[workspace] = restore, fitted, reload_fit

    def remember(self, label, root, undo, *, refit=False):
        """Register a saved object or face edit."""
        if undo is not None:
            self.remember_choice(label, root, lambda project: RestoredCatalogue(undo(project), refit))

    def remember_choice(self, label, root, restore, *, face=None, kind=None):
        """Register a saved choice and its scoped inverse."""
        scope = None if face is None else ("inspection", face)
        self.window.edit_history.record(UndoRecord(
            label, root, restore, partial(self._publish, root), scope=scope, kind=kind, background=True,
        ))

    def _publish(self, root, result, workspace):
        restore, fitted, reload_fit = self.listeners.get(workspace, (None, None, None))
        message = "Catalogue edit undone."
        if restore is not None:
            restore(result, message)
        if result.refit:
            try:
                record = yield partial(refit_after_edit, root)
            except (OSError, ValueError) as error:
                message += f" Measure could not finish: {error}"
            else:
                if fitted is not None:
                    fitted(record)
        elif reload_fit is not None:
            reload_fit()
        if workspace != "register" or result.refit:
            self.window.status(message, workspace=workspace)
