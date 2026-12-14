"""Address saved catalogue actions by their permanent identity."""

from dataclasses import dataclass
from cloudet.data.operations.catalogue_operations import is_catalogue_edit
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.object_storage import undo_catalogue_action


@dataclass(frozen=True)
class SavedCatalogueUndo:
    """Address an edit by its permanent operation ID."""

    operation_id: str

    def __call__(self, root):
        return undo_catalogue_action(root, self.operation_id)


def latest_catalogue_undo(root):
    """Bind an editor's just-saved catalogue action to its replay-based inverse."""
    history = read_operation_history(root)
    operation = None if history is None else history.latest_action(is_catalogue_edit)
    return None if operation is None else SavedCatalogueUndo(operation.identity)
