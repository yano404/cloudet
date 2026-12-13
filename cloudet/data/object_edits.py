"""Write hand and name-rule assignments in the project catalogue."""

from cloudet.data.files import project_writer
from cloudet.data.object_faces import Face
from cloudet.data.objects import Objects
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.records import edit_timestamp


def apply_marker_rows(root, rows, *, at=None):
    """Fill only still-empty rows with the destinations accepted in the preview."""
    with project_writer(root):
        photo = load_photogrammetry(root)
        known = {p.name for p in photo.points} if photo else set()
        objects = load_objects(root) or Objects()
        filled = {name for _, face in objects.faces() for name in face.photo}
        by_object = {o.name: o for o in objects.objects}
        used_ids = {o.id.casefold() for o in objects.objects}
        by_face = {}
        for obj, face in objects.faces():
            if obj:
                by_face[obj.id, face.name] = face
        count = 0
        for row in rows:
            target = row.suggestion
            if not target or row.name not in known or row.name in filled:
                continue
            obj = by_object.get(target.object_name)
            if obj is None:
                oid = target.symbol
                index = 2
                while oid.casefold() in used_ids:
                    oid = f"{target.symbol}_{index}"
                    index += 1
                obj = objects.add_object(target.object_name, oid=oid, symbol=target.symbol, at=at)
                by_object[obj.name] = obj
                used_ids.add(oid.casefold())
            face = by_face.get((obj.id, target.face_name))
            if face is None:
                face = objects.add_face(Face(f"{obj.id}_{target.direction}", target.face_name, target.direction,
                                             made={"by": "photo-names", "at": at or edit_timestamp()}), obj.id)
                by_face[obj.id, target.face_name] = face
            face.photo = tuple(sorted((*face.photo, row.name), key=lambda name: (len(name), name)))
            filled.add(row.name)
            objects.edits.append({"at": at or edit_timestamp(), "op": "assign photogrammetry by name rule",
                                  "target": row.name, "before": None, "after": face.id})
            proposal = objects.proposal(face.id)
            if proposal is not None:
                proposal["status"] = "stale (a point moved)"
            count += 1
        if count:
            save_objects(root, objects)
        return count


def photo_owners(objects, names):
    """Find the owners of the indicated points, including points without an object."""
    owners = set()
    for name in names:
        face = objects.face_of_photo(name)
        owner = objects.owner(face.id) if face is not None else None
        owners.add(owner.id if owner is not None else None)
    return owners


def add_catalogue_face(objects, owner, name, at):
    """Add a hand-named face to the catalogue and record the edit."""
    name = name.strip()
    face = objects.add_face(Face(name.replace(" ", "_"), name, made={"by": "hand", "at": at or edit_timestamp()}), owner)
    objects.edits.append({"at": at or edit_timestamp(), "op": "add face", "target": face.id,
                          "before": None, "after": {"name": face.name, "object": owner}})
    return face


def move_photo_points(root, objects, names, destination, at, from_face=None):
    """Move photo points after checking that the selected points still exist."""
    if from_face is not None and not set(objects.face(from_face).photo).issuperset(names):
        raise ValueError("The photogrammetry points have moved. Select their current face.")
    photo = load_photogrammetry(root)
    for name in names:
        if photo is None or photo.get(name) is None:
            raise ValueError(f"{name} is no longer a photogrammetry point.")
        objects.move_photo(name, destination, at=at, allow_unassigned=True)
