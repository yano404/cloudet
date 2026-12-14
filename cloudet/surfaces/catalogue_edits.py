"""Apply edits to objects from current project records.

Load assignment and level-fitting logic only for edits involving that geometry.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from cloudet.data.files import project_writer
from cloudet.data.object_edits import add_catalogue_face, move_photo_points, require_current_photo_points, shared_photo_owner
from cloudet.data.objects import Objects
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, objects_path, require_saved_object_version, save_objects
from cloudet.data.operations.catalogue_operations import (
    CatalogueAction, has_catalogue_command, record_catalogue_command, replay_catalogue_operations,
)
from cloudet.data.operations.catalogue_photos import FACE_FROM_PHOTO, apply_photo_move, previous_photo_faces, record_photo_move
from cloudet.data.operations.catalogue_splits import record_level_split, record_split_rejection, record_split_restore
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.settings import load_settings
from cloudet.surfaces.face_links import FaceLinks
from cloudet.surfaces.level_proposals import level_proposals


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
        regions = None
        if op in ("apply split", "reject split"):
            proposal = _current_split_proposal(root, objects, target, value)
            if op == "apply split":
                action, regions = record_level_split(objects, target, proposal, workspace=workspace)
            else:
                action = record_split_rejection(objects, target, proposal, workspace=workspace)
        elif op == "undo split":
            history = read_operation_history(root)
            base = objects_path(root).parent
            receipts, replay_regions = {}, {}
            if history is not None:
                replay_catalogue_operations(history, base=base, regions=replay_regions, split_receipts=receipts)
            action = record_split_restore(objects, target, receipts, base, replay_regions, workspace=workspace)
        elif authored and op == "move photo":
            names = (target,) if isinstance(target, str) else tuple(target)
            require_current_photo_points(root, objects, names, from_face)
            action = record_photo_move(objects, names, value, workspace=workspace)
        elif authored and op == "new face from photo":
            names = tuple(target)
            require_current_photo_points(root, objects, names, None)
            owner = shared_photo_owner(objects, names)
            created = record_catalogue_command(objects, "new face", owner, value, at=at, workspace=workspace)
            action = _add_selected_photo_links(root, objects, names, created, [] if notices is None else notices)
        elif authored and has_catalogue_command(op):
            action = record_catalogue_command(objects, op, target, value, workspace=workspace, at=at)
        else:
            _edit_objects(root, objects, op, target, value, at, from_face=from_face,
                          notices=[] if notices is None else notices)
            action = CatalogueAction(op.replace(" ", "_"), workspace=workspace) if authored else None
        save_objects(root, objects, action=action, additional_regions=regions)
        return objects


def _add_selected_photo_links(root, objects, names, created, notices):
    face_id = created.creates[0].removeprefix("face:")
    previous = previous_photo_faces(objects, names, face_id)
    apply_photo_move(objects, face_id, previous)
    values = []
    targets = (*created.targets, *(f"photo:{point}" for point in previous))
    for link in FaceLinks.read(root).eligible_photo_links(objects, names, face_id, notices):
        link.attach_mark_link(objects, face_id)
        scan, plane_id = link.source.mark_key
        targets += (f"mark:{scan}:{plane_id}", *(f"photo:{point}" for point in link.photos))
        values.append(link.mark_link_values())
    return replace(created, kind=FACE_FROM_PHOTO, targets=targets,
                   values={**created.values, "previous_faces": previous, "mark_links": values})


def _current_split_proposal(root, objects, identity, expected):
    points = load_photogrammetry(root)
    photo = {point.name: point.xyz for point in points.points} if points is not None else {}
    settings = load_settings(root)
    proposal = level_proposals(objects, photo, settings.rules, only=identity, name_rules=settings.name_rules).get(identity)
    if proposal is None:
        raise ValueError(f"{identity}: no split is proposed")
    if expected is not None and proposal != expected:
        raise ValueError(f"{identity}: split proposal changed. Select the face again.")
    return proposal


def _edit_objects(root, objs, op, target, value, at, *, from_face, notices):
    if op == "rename object":
        objs.rename_object(target, value)
    elif op == "rename face":
        objs.rename_face(target, value)
    elif op == "delete face":
        objs.delete_face(target)
    elif op == "move photo":
        names = (target,) if isinstance(target, str) else target
        move_photo_points(root, objs, names, value, from_face=from_face)
    elif op == "move face":
        objs.move_face(target, value)
    elif op == "assume face error":
        objs.assume_face_error(target, value)
    elif op == "use photo point in face":
        name, use = value
        objs.set_face_photo_use(target, name, use)
    elif op == "new object":
        objs.add_object(value, oid=target or None)
    elif op == "new face":
        add_catalogue_face(objs, target, value, at)
    elif op == "new face from photo":
        face = add_catalogue_face(objs, shared_photo_owner(objs, target), value, at)
        move_photo_points(root, objs, target, face.id)
        FaceLinks.read(root).attach_for_photos(objs, target, face.id, notices)
    else:
        raise ValueError(f"unknown change {op!r}")
