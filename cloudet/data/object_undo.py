"""Restore the catalogue records touched by a reversible edit."""

from dataclasses import dataclass
from functools import partial

from cloudet.data.operations.catalogue_changes import apply_catalogue_changes, catalogue_changes
from cloudet.data.operations.catalogue_operations import is_catalogue_edit
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.files import project_writer, write_npy_atomic
from cloudet.data.objects import Objects
from cloudet.data.object_storage import (
    load_objects, object_catalogue_payload, objects_from_payload, objects_path, save_objects, undo_catalogue_action,
)


@dataclass(frozen=True)
class SavedCatalogueUndo:
    """Address an edit by its permanent operation ID."""

    operation_id: str

    def __call__(self, root):
        return undo_catalogue_action(root, self.operation_id)


def _restore_objects(before, after, removed_regions, root):
    """Restore changed records only when they still match the saved edit."""
    with project_writer(root):
        current = object_catalogue_payload(load_objects(root) or Objects())
        document = before if current == after else restore_catalogue(current, before, after)
        folder = objects_path(root).parent
        for name, points in removed_regions.items():
            path = folder / "picks" / name
            if not path.is_file():
                write_npy_atomic(path, points)
        restored = objects_from_payload(document, folder)
        save_objects(root, restored)
        return restored


def reversible_object_edit(root, edit, *, catalogue=None, before_objects=None, authored=False):
    """Run one catalogue change and return its guarded inverse."""
    with project_writer(root):
        if authored:
            previous = read_operation_history(root)
            result = edit()
            history = read_operation_history(root)
            if history == previous:
                return result, None
            return result, latest_catalogue_undo(root)
        regions = {}
        if before_objects is None:
            before_objects = load_objects(root) or Objects()
        before = object_catalogue_payload(before_objects, regions)
        result = edit()
        objects = result if catalogue is None else catalogue(result)
        retained = {}
        after = object_catalogue_payload(objects, retained)
        if before == after:
            return result, None
        removed = {name: points for name, points in regions.items() if name not in retained}
        return result, partial(_restore_objects, before, after, removed)


def latest_catalogue_undo(root):
    """Bind an editor's just-saved catalogue action to its replay-based inverse."""
    history = read_operation_history(root)
    operation = None if history is None else history.latest_action(is_catalogue_edit)
    return None if operation is None else SavedCatalogueUndo(operation.identity)


def _restore_edits(current, before, after):
    """Discard this edit's own entries while retaining later edits to other faces."""
    if before == after:
        return current
    if after[:len(before)] != before:
        if current == after:
            return before
        raise ValueError("The catalogue's edit history changed. Undo would replace those changes.")
    kept = list(reversed(current))
    for entry in reversed(after[len(before):]):
        try:
            kept.remove(entry)
        except ValueError:
            raise ValueError("This edit no longer appears in the catalogue's history.") from None
    return list(reversed(kept))


def restore_catalogue(current, before, after):
    """Restore scoped catalogue entries while preserving other records and their history."""
    document = apply_catalogue_changes(current, catalogue_changes(after, before), undoing=True)
    document["edits"] = _restore_edits(current["edits"], before["edits"], after["edits"])
    return document
