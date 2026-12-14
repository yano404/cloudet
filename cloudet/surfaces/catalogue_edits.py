"""Apply edits to objects from current project records.

Load assignment and level-fitting logic only for edits involving that geometry.
"""

from copy import deepcopy
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.object_edits import add_catalogue_face, move_photo_points, photo_owners, require_current_photo_points
from cloudet.data.objects import Objects
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, require_saved_object_version, save_objects
from cloudet.data.operations.catalogue_operations import CatalogueAction, has_catalogue_command, record_catalogue_command
from cloudet.data.operations.catalogue_photos import record_photo_move
from cloudet.data.photogrammetry import load_photogrammetry


def edit_objects(root: str | Path, op: str, target: str, value=None, *, at: str | None = None,
                 expected_version=ANY_OBJECTS_VERSION, from_face: str | None = None, notices=None, snapshot=None,
                 authored=False) -> Objects:
    """One change to the project's objects, written. ``target``: the object id, face id or photogrammetry name;
    ``value``: the new name, the face / object to move to, or the new object's name."""
    with project_writer(root):
        if snapshot is None:
            objects = load_objects(root, expected_version=expected_version) or Objects()
        else:
            require_saved_object_version(root, snapshot.saved_version)
            objects = deepcopy(snapshot)
        workspace = authored if isinstance(authored, str) else None
        if authored and op == "move photo":
            names = (target,) if isinstance(target, str) else tuple(target)
            require_current_photo_points(root, objects, names, from_face)
            action = record_photo_move(objects, names, value, workspace=workspace)
        elif authored and has_catalogue_command(op):
            action = record_catalogue_command(objects, op, target, value, workspace=workspace, at=at)
        else:
            _edit_objects(root, objects, op, target, value, at, from_face=from_face,
                          notices=[] if notices is None else notices)
            action = CatalogueAction(op.replace(" ", "_"), workspace=workspace) if authored else None
        save_objects(root, objects, action=action)
        return objects


def _edit_objects(root, objs, op, target, value, at, *, from_face, notices):
    if op == "rename object":
        objs.rename_object(target, value, at=at)
    elif op == "rename face":
        objs.rename_face(target, value, at=at)
    elif op == "delete face":
        objs.delete_face(target, at=at)
    elif op == "move photo":
        names = (target,) if isinstance(target, str) else target
        move_photo_points(root, objs, names, value, at, from_face)
    elif op == "move face":
        objs.move_face(target, value, at=at)
    elif op == "assume face error":
        objs.assume_face_error(target, value, at=at)
    elif op == "use photo point in face":
        name, use = value
        objs.set_face_photo_use(target, name, use, at=at)
    elif op in ("apply split", "reject split"):
        from cloudet.surfaces.level_proposals import level_proposals
        from cloudet.data.settings import load_settings
        points = load_photogrammetry(root)
        photo = {p.name: p.xyz for p in points.points} if points is not None else {}
        settings = load_settings(root)
        proposal = level_proposals(objs, photo, settings.rules, only=target, name_rules=settings.name_rules).get(target)
        if proposal is None:
            raise ValueError(f"{target}: no split is proposed")
        if value is not None and proposal != value:
            raise ValueError(f"{target}: split proposal changed. Select the face again.")
        recorded = objs.proposal(target)
        if recorded is None:
            objs.proposals.append(proposal)
        elif recorded is not proposal:
            recorded.clear()
            recorded.update(proposal)
        if op == "apply split":
            objs.apply_proposal(target, at=at)
        else:
            objs.reject_proposal(target, at=at)
    elif op == "undo split":
        objs.undo_split(target, at=at)
    elif op == "new object":
        objs.add_object(value, oid=target or None, at=at)
    elif op == "new face":
        add_catalogue_face(objs, target, value, at)
    elif op == "new face from photo":
        from cloudet.surfaces.face_links import FaceLinks

        owners = photo_owners(objs, target)
        if len(owners) != 1:
            raise ValueError("Select photogrammetry points from one object.")
        face = add_catalogue_face(objs, owners.pop(), value, at)
        move_photo_points(root, objs, target, face.id, at)
        FaceLinks.read(root).attach_for_photos(objs, target, face.id, notices, at=at)
    else:
        raise ValueError(f"unknown change {op!r}")
