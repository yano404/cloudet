"""Restore the catalogue records touched by a reversible edit."""

from dataclasses import dataclass

from cloudet.data.files import project_writer, write_npy_atomic
from cloudet.data.objects import Objects
from cloudet.data.object_storage import from_json, load_objects, objects_path, save_objects, to_json


@dataclass(frozen=True)
class ObjectUndo:
    """The catalogue snapshots and any attachments removed by one edit."""

    before: dict
    after: dict
    removed_regions: dict

    def apply(self, root):
        """Restore changed records only when they still match the saved edit."""
        with project_writer(root):
            current = to_json(load_objects(root) or Objects())
            document = self.before if current == self.after else restore_catalogue(current, self.before, self.after)
            folder = objects_path(root).parent
            for name, points in self.removed_regions.items():
                path = folder / "picks" / name
                if not path.is_file():
                    write_npy_atomic(path, points)
            restored = from_json(document, folder)
            save_objects(root, restored)
            return restored


def reversible_object_edit(root, edit, *, catalogue=None):
    """Run one catalogue change and return its guarded inverse."""
    with project_writer(root):
        regions = {}
        before = to_json(load_objects(root) or Objects(), regions)
        result = edit()
        objects = result if catalogue is None else catalogue(result)
        retained = {}
        after = to_json(objects, retained)
        if before == after:
            return result, None
        removed = {name: points for name, points in regions.items() if name not in retained}
        return result, ObjectUndo(before, after, removed)


def _owners(document):
    return {record["id"]: {key: value for key, value in record.items() if key != "faces"}
            for record in document["objects"]}


def _faces(document):
    faces = {face["id"]: (owner["id"], face) for owner in document["objects"] for face in owner["faces"]}
    faces.update({face["id"]: (None, face) for face in document["unassigned"]})
    return faces


def _restore_records(current, before, after, label):
    changed = {identity for identity in before.keys() | after.keys() if before.get(identity) != after.get(identity)}
    for identity in changed:
        if current.get(identity) != after.get(identity):
            raise ValueError(f"{label} {identity} changed after this edit. Undo would replace those changes.")
    order = [identity for identity in current if identity not in changed]
    previous_order = tuple(before)
    for index, identity in enumerate(previous_order):
        if identity not in changed:
            continue
        successor = next((key for key in previous_order[index + 1:] if key in order), None)
        if successor is None:
            order.append(identity)
        else:
            order.insert(order.index(successor), identity)
        current[identity] = before[identity]
    return {identity: current[identity] for identity in order}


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
    owners = _restore_records(_owners(current), _owners(before), _owners(after), "Object")
    faces = _restore_records(_faces(current), _faces(before), _faces(after), "Face")
    assembled = {identity: {**record, "faces": []} for identity, record in owners.items()}
    unassigned = []
    for owner, face in faces.values():
        if owner is None:
            unassigned.append(face)
        elif owner in assembled:
            assembled[owner]["faces"].append(face)
        else:
            raise ValueError(f"Object {owner} has since gained a face. Undo would remove it.")
    document = {**current, "objects": list(assembled.values()), "unassigned": unassigned}
    for field in ("origin", "proposals"):
        if before.get(field) != after.get(field):
            if current.get(field) != after.get(field):
                raise ValueError(f"Catalogue {field} changed after this edit.")
            if field in before:
                document[field] = before[field]
            else:
                document.pop(field, None)
    document["edits"] = _restore_edits(current["edits"], before["edits"], after["edits"])
    return document
