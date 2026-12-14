"""Record the original and selected faces of photogrammetry assignments."""

from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_history import PROJECT_SEED, is_project_input
from cloudet.data.operations.operation_replay import OperationStatus
from cloudet.data.operations.operation_updates import record_operation


MOVE_PHOTO = "catalogue.move_photo"
APPLY_NAME_RULES = "catalogue.apply_name_rules"
FACE_FROM_PHOTO = "catalogue.create_face_from_photo"
_EDIT_METHODS = {"move photogrammetry point": "hand", "assign photogrammetry by name rule": "rule"}


def _photo_face_id(objects, name):
    face = objects.face_of_photo(name)
    return None if face is None else face.id


def record_photo_move(objects, names, destination, *, workspace=None):
    """Move the selected points memorizing the face each point came from."""
    previous = previous_photo_faces(objects, names, destination)
    apply_photo_move(objects, destination, previous)
    before_faces = dict.fromkeys(face for face in previous.values() if face is not None)
    targets = (f"face:{destination}", *(f"photo:{name}" for name in previous),
               *(f"face:{face}" for face in before_faces))
    values = {"previous_faces": previous}
    if workspace is not None:
        values["workspace"] = workspace
    return record_operation(MOVE_PHOTO, targets=targets, values=values)


def previous_photo_faces(objects, names, destination):
    """Keep the source face of each selected point that would move."""
    previous = {name: _photo_face_id(objects, name) for name in names}
    return {name: face for name, face in previous.items() if face != destination}


def apply_photo_move(objects, destination, previous):
    """Move exactly the points that still belong to the recorded source faces."""
    for name, expected in previous.items():
        if _photo_face_id(objects, name) != expected:
            raise ValueError(f"{name} has moved since this assignment.")
    for name in previous:
        objects.place_photo(name, destination, allow_unassigned=True)
        objects.photo_assignment_methods[name] = "hand"


def photo_assignment_methods(history, outcomes):
    """Derive the source shown beside each assignment from its applied action."""
    applied = {outcome.identity for outcome in outcomes if outcome.status is OperationStatus.APPLIED}
    methods = {}
    for identity, operation in effective_actions(history).items():
        if identity not in applied:
            continue
        if operation.kind in (MOVE_PHOTO, FACE_FROM_PHOTO) and "previous_faces" in operation.values:
            methods.update(dict.fromkeys(operation.values["previous_faces"], "hand"))
        elif operation.kind == APPLY_NAME_RULES and "assignments" in operation.values:
            methods.update(dict.fromkeys(operation.values["assignments"], "rule"))
        else:
            methods.update(methods_from_photo_edits(_recorded_photo_edits(operation)))
    return methods


def _recorded_photo_edits(operation):
    if operation.kind == PROJECT_SEED or is_project_input(operation) and "catalogue" in operation.values:
        return operation.values["catalogue"]["edits"]
    values = operation.values.get("catalogue_changes", operation.values).get("edits", {})
    return values.get("append", values.get("after", ()))


def methods_from_photo_edits(edits):
    """Read the origins saved with catalogue assignments before commands."""
    return {edit["target"]: _EDIT_METHODS[edit["op"]] for edit in edits if edit.get("op") in _EDIT_METHODS}
