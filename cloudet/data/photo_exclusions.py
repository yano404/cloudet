"""Resolve photogrammetry exclusions against the project's object assignments."""

from dataclasses import dataclass
import re

from cloudet.data.formats import OBJECTS, load_payload
from cloudet.data.object_storage import objects_path
from cloudet.data.photogrammetry import load_photogrammetry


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


# Only former exclusion settings used this spelling to infer ownership.
_OLD_POINT_NAME = re.compile(r"^([A-Za-z]+\d*[A-Za-z]+?)\d+$")


def migrate_photo_groups(root, groups):
    """Match each former group to exactly one object with the same recorded points."""
    if not groups or root is None:
        return (), groups
    try:
        photos = load_photogrammetry(root)
        objects = read_photo_objects(root)
    except (OSError, ValueError, KeyError, TypeError):
        return (), groups
    names = {point.name for point in photos.points} if photos is not None else set()
    former = {}
    for name in names:
        match = _OLD_POINT_NAME.match(name)
        group = match.group(1)[:-1] if match is not None else name
        former.setdefault(group, set()).add(name)
    kept = []
    unmapped = []
    for group in groups:
        points = former.get(group)
        matches = [obj.id for obj in objects if points and obj.points & names == points]
        if len(matches) == 1:
            kept.append(matches[0])
        else:
            unmapped.append(group)
    return tuple(dict.fromkeys(kept)), tuple(unmapped)
