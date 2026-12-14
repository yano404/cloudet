"""Record confirmed Mark links and replay the photo assignments they made."""

from dataclasses import dataclass, replace

from cloudet.data.object_face_records import source_from_record, source_to_record
from cloudet.data.object_faces import Source
from cloudet.data.operations.operation_updates import record_operation


ASSIGN_MARK = "catalogue.assign_mark_plane"
REMOVE_MARK = "catalogue.remove_mark_plane"
MARK_COMMANDS = (ASSIGN_MARK, REMOVE_MARK)


@dataclass(frozen=True)
class MarkLink:
    """The selected source and unclaimed photo points to place with it."""

    source: Source
    photos: tuple = ()

    def attach_mark_link(self, objects, face_id):
        """Keep the recorded membership and leave any other face's points alone."""
        face = objects.face(face_id)
        key = self.source.mark_key
        for _, other in objects.faces():
            if other is not face and any(source.mark_key == key for source in other.sources):
                raise ValueError(f"The Mark plane is already linked to {other.name}.")
        for name in self.photos:
            owner = objects.face_of_photo(name)
            if owner is not None and owner is not face:
                raise ValueError(f"{name} is already on {owner.name}.")
        if not any(source.mark_key == key for source in face.sources):
            face.sources.append(self.source)
        excluded = tuple(mark for mark in face.decisions.excluded_marks if mark != key)
        face.decisions = replace(face.decisions, approved=None, excluded_marks=excluded)
        for name in self.photos:
            objects.place_photo(name, face_id, allow_unassigned=True)

    def record_mark_assignment(self, face_id, *, workspace=None):
        """Retain the source and the actual points linked with it."""
        values = self.mark_link_values()
        targets = tuple(f"photo:{name}" for name in self.photos)
        return _record_mark(ASSIGN_MARK, face_id, self.source.mark_key, values, targets, workspace=workspace)

    def mark_link_values(self):
        """Save the exact source and memberships selected during the link."""
        return {"source": source_to_record(self.source), "photos": list(self.photos)}


def mark_link_from_values(values, face_id):
    """Decode a saved Mark source and its associated photogrammetry names."""
    source = source_from_record(values["source"], None, face_id)
    if source.mark_key is None:
        raise ValueError("The source must identify a Mark plane.")
    return MarkLink(source, tuple(values["photos"]))


def _record_mark(kind, face_id, key, values, other=(), *, workspace=None):
    scan, plane_id = key
    if workspace is not None:
        values = {**values, "workspace": workspace}
    return record_operation(kind, targets=(f"face:{face_id}", f"mark:{scan}:{plane_id}", *other), values=values)


def remove_mark_link(objects, face_id, key):
    """Release a plane and retain the decision to keep it off that face."""
    face = objects.face(face_id)
    face.sources = [source for source in face.sources if source.mark_key != key]
    excluded = tuple(dict.fromkeys((*face.decisions.excluded_marks, key)))
    face.decisions = replace(face.decisions, excluded_marks=excluded, approved=None)


def record_mark_removal(face_id, key, *, workspace=None):
    """Retain the original scan and plane that the operator released."""
    return _record_mark(REMOVE_MARK, face_id, key, {"mark": list(key)}, workspace=workspace)


def apply_mark_command(objects, operation, face_id):
    """Apply a link decision without reading current sticker or photo matches."""
    if operation.kind == ASSIGN_MARK:
        mark_link_from_values(operation.values, face_id).attach_mark_link(objects, face_id)
    else:
        scan, plane_id = operation.values["mark"]
        remove_mark_link(objects, face_id, (scan, plane_id))
