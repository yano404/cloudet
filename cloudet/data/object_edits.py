"""Write hand and name-rule assignments in the project catalogue."""

from copy import deepcopy

from cloudet.data.files import project_writer
from cloudet.data.object_faces import Face
from cloudet.data.operations.catalogue_rule_assignments import record_rule_assignments
from cloudet.data.object_storage import require_saved_object_version, save_objects
from cloudet.data.photo_edits import photogrammetry_digest
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.records import edit_entry, edit_timestamp
from cloudet.data.settings import load_settings


def apply_saved_name_rules(root, rows, objects, point_names, rules, expected_photo_digest):
    """Confirm the preview still uses the current rules, then record the assignments."""
    with project_writer(root):
        if load_settings(root).name_rules != rules:
            raise ValueError("Name rules changed before the assignments were saved. Open Name rules again.")
        return apply_marker_rows(root, rows, objects, point_names, expected_photo_digest=expected_photo_digest)


def apply_marker_rows(root, rows, objects, point_names, *, expected_photo_digest, at=None):
    """Save assignments to empty rows, returning the saved catalogue and the count."""
    with project_writer(root):
        require_saved_object_version(root, objects.saved_version)
        if photogrammetry_digest(root) != expected_photo_digest:
            raise ValueError("The photogrammetry points changed. Open the project again before assigning them.")
        updated = deepcopy(objects)
        action = record_rule_assignments(updated, rows, point_names, load_settings(root).name_rules, at=at)
        if action is not None:
            save_objects(root, updated, action=action)
        return updated, 0 if action is None else len(action.values["assignments"])


def photo_owners(objects, names):
    """Find the owners of the indicated points, including points without an object."""
    owners = set()
    for name in names:
        face = objects.face_of_photo(name)
        owner = objects.owner(face.id) if face is not None else None
        owners.add(owner.id if owner is not None else None)
    return owners


def shared_photo_owner(objects, names):
    """Identify the sole object eligible to own a face made from these points."""
    owners = photo_owners(objects, names)
    if len(owners) != 1:
        raise ValueError("Select photogrammetry points from one object.")
    return owners.pop()


def add_catalogue_face(objects, owner, name, at):
    """Add a hand-named face to the catalogue and record the edit."""
    name = name.strip()
    face = objects.add_face(Face(objects.allocate_face_id(), name, made={"by": "hand", "at": at or edit_timestamp()}), owner)
    objects.edits.append(edit_entry("add face", face.id, None, {"name": face.name, "object": owner}, at))
    return face


def move_photo_points(root, objects, names, destination, at, from_face=None):
    """Move photo points after checking that the selected points still exist."""
    require_current_photo_points(root, objects, names, from_face)
    for name in names:
        objects.move_photo(name, destination, at=at, allow_unassigned=True)


def require_current_photo_points(root, objects, names, from_face):
    """Reject points that have disappeared or left the face shown when selected."""
    if from_face is not None and not set(objects.face(from_face).photo).issuperset(names):
        raise ValueError("The photogrammetry points have moved. Select their current face.")
    photo = load_photogrammetry(root)
    for name in names:
        if photo is None or photo.get(name) is None:
            raise ValueError(f"{name} is no longer a photogrammetry point.")
