"""Coordinate saved catalogue edits with the workspace that displays them."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

from cloudet.data.object_storage import undo_catalogue_action
from cloudet.data.operations.catalogue_operations import catalogue_action_label
from cloudet.gui.common.edit_history import UndoRecord


@dataclass(frozen=True)
class RestoredCatalogue:
    """The catalogue adopted after Undo and the face to show, if any."""

    objects: object
    refit: Callable | None = None
    face: str | None = None


class CatalogueEdits:
    """Publish catalogue Undo results to the workspace that is displaying them."""

    def __init__(self, window, fit_after_undo):
        self.window = window
        self.fit_after_undo = fit_after_undo
        self.listeners = {}

    def subscribe(self, workspace, restore, *, fitted=None, reload_fit=None):
        """Register the active workspace's handlers for a restored catalogue."""
        self.listeners[workspace] = restore, fitted, reload_fit

    def saved_undo(self, root, operation):
        """Restore a catalogue action and refresh the currently visible workspace."""
        action = operation.kind.removeprefix("catalogue.")
        label = catalogue_action_label(operation)
        face = next((target.split(":", 1)[1] for target in operation.targets if target.startswith("face:")), None)
        restore = partial(self._restore_saved_catalogue, operation.identity, action, face)
        return UndoRecord(label, root, restore, self._publish, background=True)

    def _restore_saved_catalogue(self, operation, action, face, root):
        refit = self.fit_after_undo(root, action)
        objects = undo_catalogue_action(root, operation)
        return RestoredCatalogue(objects, refit, face)

    def _publish(self, result, workspace):
        restore, fitted, reload_fit = self.listeners.get(workspace, (None, None, None))
        message = "Catalogue edit undone."
        if restore is not None:
            restore(result, message)
        else:
            self.window.project_state.publish_objects(result.objects)
        if result.refit:
            try:
                record = yield result.refit
            except (OSError, ValueError) as error:
                message += f" Measure could not finish: {error}"
            else:
                if fitted is not None:
                    fitted(record)
        elif reload_fit is not None:
            reload_fit()
        if workspace != "register" or result.refit:
            self.window.status(message, workspace=workspace)
