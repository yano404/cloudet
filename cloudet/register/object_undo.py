"""Undo a catalogue edit only while its saved result is still current."""

from dataclasses import dataclass

from cloudet.data.files import json_digest, project_writer, write_npy_atomic
from cloudet.data.objects import Objects
from cloudet.data.object_storage import from_json, load_objects, objects_path, save_objects, to_json


@dataclass(frozen=True)
class ObjectUndo:
    """The previous catalogue and any attachments removed by the edit."""

    before: dict
    result_digest: str
    removed_regions: dict

    def apply(self, root):
        """Restore the earlier catalogue without overwriting later edits."""
        with project_writer(root):
            current = load_objects(root) or Objects()
            if json_digest(to_json(current)) != self.result_digest:
                raise ValueError("The catalogue changed after this edit. Undo would replace those changes.")
            folder = objects_path(root).parent
            for name, points in self.removed_regions.items():
                path = folder / "picks" / name
                if not path.is_file():
                    write_npy_atomic(path, points)
            restored = from_json(self.before, folder)
            save_objects(root, restored)
            return restored


def reversible_object_edit(root, edit):
    """Run one catalogue change and return its guarded inverse."""
    with project_writer(root):
        regions = {}
        before = to_json(load_objects(root) or Objects(), regions)
        objects = edit()
        retained = {}
        after = to_json(objects, retained)
        if before == after:
            return objects, None
        removed = {name: points for name, points in regions.items() if name not in retained}
        return objects, ObjectUndo(before, json_digest(after), removed)
