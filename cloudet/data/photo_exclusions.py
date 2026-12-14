"""Resolve photogrammetry exclusions against the project's object assignments."""

from dataclasses import dataclass

from cloudet.data.formats import OBJECTS, load_payload
from cloudet.data.operations.catalogue_records import objects_path


@dataclass(frozen=True)
class PhotoObject:
    """The identity, label and photogrammetry membership of one object."""

    id: str
    name: str
    points: frozenset[str]


def photo_objects_from_document(document):
    """Read the assignments without loading a face's saved point-cloud indices."""
    return tuple(
        PhotoObject(obj["id"], obj["name"], frozenset(point for face in (obj.get("faces") or ())
                                                     for point in (face.get("photo") or ())))
        for obj in (document.get("objects") or ())
    )


def photo_objects_from_assignments(objects):
    """Describe the photogrammetry membership of an already loaded catalogue."""
    return tuple(
        PhotoObject(owner.id, owner.name, frozenset(point for face in owner.faces for point in face.photo))
        for owner in objects.objects
    ) if objects is not None else ()


def read_photo_objects(root):
    """Read object labels and photogrammetry membership from the project."""
    try:
        document = load_payload(objects_path(root), OBJECTS)
    except FileNotFoundError:
        return ()
    return photo_objects_from_document(document)


def excluded_photo_points(root, object_ids):
    """Map excluded point names to the objects that exclude them."""
    if not object_ids:
        return {}
    return excluded_points_by_object(read_photo_objects(root), object_ids)


def excluded_points_by_object(objects, object_ids):
    """Map the points of the selected objects to their displayed labels."""
    selected = set(object_ids)
    return {name: obj.name for obj in objects if obj.id in selected for name in obj.points}


def photo_object_ids(root, names):
    """Resolve CLI names to unique object IDs."""
    labels = {}
    for obj in read_photo_objects(root):
        labels.setdefault(obj.name.casefold(), []).append(obj.id)
    selected = []
    for name in names:
        matching = labels.get(name.casefold(), ())
        if len(matching) != 1:
            issue = "No object named" if not matching else "More than one object named"
            raise ValueError(f"{issue} {name!r}. Choose a name from the project's Objects.")
        selected.append(matching[0])
    return tuple(dict.fromkeys(selected))
