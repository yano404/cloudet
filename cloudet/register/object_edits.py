"""Apply edits to objects from current project records.

Load assignment and level-fitting logic only for edits involving that geometry.
"""

from pathlib import Path
from dataclasses import replace

from cloudet.data.files import project_writer
from cloudet.data.object_faces import Face, Source
from cloudet.data.objects import Objects
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, save_objects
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


def save_mark_assignments(root, marks, before, assignments, *, at=None):
    """Save changes to the Mark sources of these planes, preserving all other sources."""
    from cloudet.register.assign import assign_mark_planes

    with project_writer(root):
        objs = load_objects(root) or Objects()
        if assign_mark_planes(objs, marks).given != before:
            raise ValueError("Mark plane assignments changed while the table was open. Open Mark planes… again.")
        by_key = {mark.key: mark for mark in marks}
        changes = {key: face for key, face in assignments.items() if face != before.get(key)}
        for key, fid in changes.items():
            mark = by_key[key]
            if key in before:
                source_face = objs.face(before[key])
                source_face.sources = [s for s in source_face.sources if s.mark_key != key]
            if fid is not None:
                face = objs.face(fid)
                face.sources.append(Source("mark", mark.scan, mark.plane_id,
                                           plane=mark.plane or None, fingerprint=mark.fingerprint))
                face.decisions = replace(face.decisions, excluded_marks=tuple(
                    excluded for excluded in face.decisions.excluded_marks if excluded != key))
            objs.edits.append({"at": at or edit_timestamp(), "op": "assign Mark plane", "target": list(key),
                               "before": before.get(key), "after": fid})
        if changes:
            save_objects(root, objs)
        return objs


def edit_objects(root: str | Path, op: str, target: str, value=None, *, at: str | None = None,
                 expected_version=ANY_OBJECTS_VERSION, from_face: str | None = None) -> Objects:
    """One change to the project's objects, written. ``target``: the object id, face id or photogrammetry name;
    ``value``: the new name, the face / object to move to, or the new object's name."""
    with project_writer(root):
        objects = load_objects(root, expected_version=expected_version) or Objects()
        return _edit_objects(root, objects, op, target, value, at, from_face=from_face)


def photo_owners(objects, names):
    """Find the owners of the indicated points, including points without an object."""
    owners = set()
    for name in names:
        face = objects.face_of_photo(name)
        owner = objects.owner(face.id) if face is not None else None
        owners.add(owner.id if owner is not None else None)
    return owners


def _add_face(objects, owner, name, at):
    name = name.strip()
    face = objects.add_face(Face(name.replace(" ", "_"), name, made={"by": "hand", "at": at or edit_timestamp()}), owner)
    objects.edits.append({"at": at or edit_timestamp(), "op": "add face", "target": face.id,
                          "before": None, "after": {"name": face.name, "object": owner}})
    return face


def _move_photo(root, objects, names, destination, at, from_face=None):
    if from_face is not None and not set(objects.face(from_face).photo).issuperset(names):
        raise ValueError("The photogrammetry points have moved. Select their current face.")
    photo = load_photogrammetry(root)
    for name in names:
        if photo is None or photo.get(name) is None:
            raise ValueError(f"{name} is no longer a photogrammetry point.")
        objects.move_photo(name, destination, at=at, allow_unassigned=True)


def _edit_objects(root, objs, op, target, value, at, *, from_face):
    if op == "rename object":
        objs.rename_object(target, value, at=at)
    elif op == "rename face":
        objs.rename_face(target, value, at=at)
    elif op == "delete face":
        objs.delete_face(target, at=at)
    elif op == "move photo":
        names = (target,) if isinstance(target, str) else target
        _move_photo(root, objs, names, value, at, from_face)
    elif op == "move face":
        objs.move_face(target, value, at=at)
    elif op == "assume face error":
        objs.assume_face_error(target, value, at=at)
    elif op == "use photo point in face":
        name, use = value
        objs.set_face_photo_use(target, name, use, at=at)
    elif op in ("apply split", "reject split"):
        from cloudet.register.plane_levels import level_proposals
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
        _add_face(objs, target, value, at)
    elif op == "new face from photo":
        owners = photo_owners(objs, target)
        if len(owners) != 1:
            raise ValueError("Select photogrammetry points from one object.")
        face = _add_face(objs, owners.pop(), value, at)
        _move_photo(root, objs, target, face.id, at)
    else:
        raise ValueError(f"unknown change {op!r}")
    save_objects(root, objs)
    return objs
