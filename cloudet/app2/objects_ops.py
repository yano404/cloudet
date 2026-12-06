"""Operations for editing the new window's objects and face assignments."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.objects.model import Face, Obj, Objects, Source, load_objects, now, save_objects

__all__ = ["OPS", "create_objects", "edit_objects", "proposal_flag", "proposal_rows", "proposal_text"]

OPS = ("rename object", "rename face", "move photo", "move face", "apply split", "reject split", "undo split",
       "new object", "new face")


def proposal_flag(pr: dict) -> str:
    """The new window's words for a split proposed (the tree's second column; the old window keeps its own)."""
    offs = [lv["offset_mm"] for lv in pr.get("levels", [])]
    n = len(offs)
    if pr.get("parallel"):
        return f"{n} levels {max(offs) - min(offs) if offs else 0.0:.1f} mm apart · split into {n} faces?"
    return f"{n} levels, {max((lv['angle_deg'] or 0.0) for lv in pr['levels']):.1f}° apart · split into {n} faces?"


def proposal_text(pr: dict) -> str:
    offs = [lv["offset_mm"] for lv in pr.get("levels", [])]
    sep = max(offs) - min(offs) if offs else 0.0
    parts = " · ".join(f"{len(p)} ({', '.join(p[:3])}{'…' if len(p) > 3 else ''})" for p in pr.get("parts", []))
    flat = [lv for lv in pr.get("levels", []) if lv.get("line")]
    line = f"; {len(flat)} level(s) along a line: no plane, no angle" if flat else ""
    n = len(offs)
    if pr.get("parallel"):
        return f"{n} levels {sep:.1f} mm apart · split into {n} faces? ({parts}){line}"
    ang = max((lv["angle_deg"] or 0.0) for lv in pr["levels"])
    return f"{n} levels, {ang:.1f}° apart · split into {n} faces? ({parts}){line}"


def name_proposal(root: str | Path, base: Objects, rules, *, at: str | None = None, values=None):
    """Propose only new objects and faces for currently unassigned points."""
    from cloudet.objects.photo import step_proposal
    from cloudet.registration.photogrammetry import load_photogrammetry

    if not rules.configured:
        raise ValueError("Set the name pattern and rules in Rules & values first.")
    photo = load_photogrammetry(root)
    assigned = {name for _, face in base.faces() for name in face.photo}
    by_face = {}
    notes = []
    for point in photo.points if photo else ():
        if point.name in assigned:
            continue
        match, problem = rules.interpret(point.name)
        if match is None:
            notes.append(f"{point.name}: {problem}")
            continue
        key = (match.object_name, match.face_name or "")
        by_face.setdefault(key, []).append((match, point))

    result = Objects()
    used_ids = {obj.id.casefold() for obj in base.objects}
    used_objects = {obj.name.casefold() for obj in base.objects}
    used_faces = {face.name.casefold() for _, face in base.faces()}
    face_ids = {face.id.casefold() for _, face in base.faces()}
    added = {}
    for (object_name, face_label), points in sorted(by_face.items()):
        first, _ = points[0]
        symbol, direction = first.symbol, first.direction
        if object_name not in added and (symbol.casefold() in used_ids or object_name.casefold() in used_objects):
            notes.append(f"{object_name} › {face_label}: object already exists")
            continue
        name = f"{object_name} {face_label}"
        _, _, face_number = face_label.rpartition(" ")
        fid = f"{symbol}_{direction}" + (face_number if face_number.isdecimal() else "")
        if face_label and (name.casefold() in used_faces or fid.casefold() in face_ids):
            notes.append(f"{name}: face already exists")
            continue
        if object_name not in added:
            added[object_name] = Obj(symbol, object_name, symbol)
            result.objects.append(added[object_name])
            used_ids.add(symbol.casefold())
            used_objects.add(object_name.casefold())
        if not face_label:
            continue
        used_faces.add(name.casefold())
        face_ids.add(fid.casefold())
        ordered = sorted((p for _, p in points), key=lambda p: (len(p.name), p.name))
        names = [p.name for p in ordered]
        face = Face(fid, name, direction, tuple(names), made={"by": "photo-names", "at": at or now()})
        added[object_name].faces.append(face)
        proposal = step_proposal(fid, names, np.asarray([p.xyz for p in ordered]), values=values)
        if proposal is not None:
            result.proposals.append(proposal)
    return result, notes


def proposal_rows(objs: Objects) -> list[tuple[str, str, str]]:
    proposals = {p["face"]: p for p in objs.proposals}
    rows = []
    for obj in objs.objects:
        if not obj.faces:
            rows.append((obj.name, "0", "The pattern identifies the object. Choose faces for its points by hand."))
        for face in obj.faces:
            note = proposal_text(proposals[face.id]) if face.id in proposals else ""
            rows.append((f"{obj.name} › {face.name}", str(len(face.photo)), note))
    return rows


def create_objects(root: str | Path, base: Objects, additions: Objects, *, at: str | None = None) -> Objects:
    """Save exactly the previewed additions if the underlying objects are unchanged."""
    if (load_objects(root) or Objects()) != base:
        raise ValueError("Objects changed during preview. Open Create from names… again.")
    if not additions.objects:
        return base
    base.objects.extend(additions.objects)
    base.proposals.extend(additions.proposals)
    base.edits.append({"at": at or now(), "op": "create from photogrammetry names", "target": "",
                       "before": None, "after": {"objects": [o.id for o in additions.objects]}})
    save_objects(root, base)
    return base


def save_mark_assignments(root, marks, before, assignments, *, at=None):
    """Save changes to the Mark sources of these planes, preserving all other sources."""
    from cloudet.objects.assign import assign_mark_faces

    objs = load_objects(root) or Objects()
    if assign_mark_faces(objs, marks).given != before:
        raise ValueError("Mark face assignments changed while the table was open. Open Mark faces… again.")
    by_key = {mark.key: mark for mark in marks}
    changes = {key: face for key, face in assignments.items() if face != before.get(key)}
    for key, fid in changes.items():
        mark = by_key[key]
        if key in before:
            source_face = objs.face(before[key])
            source_face.sources = [s for s in source_face.sources if s.mark_key != key]
        if fid is not None:
            objs.face(fid).sources.append(Source("mark", mark.scan, mark.group_id, mark.plane_index,
                                                group=mark.group or None))
        objs.edits.append({"at": at or now(), "op": "assign Mark face", "target": list(key),
                           "before": before.get(key), "after": fid})
    if changes:
        save_objects(root, objs)
    return objs


def edit_objects(root: str | Path, op: str, target: str, value=None, *, at: str | None = None) -> Objects:
    """One change to the project's objects, written. ``target``: the object id, face id or photogrammetry name;
    ``value``: the new name, the face / object to move to, or the new object's name."""
    objs = load_objects(root) or Objects()
    if op == "rename object":
        objs.rename_object(target, value, at=at)
    elif op == "rename face":
        objs.rename_face(target, value, at=at)
    elif op == "move photo":
        from cloudet.registration.photogrammetry import load_photogrammetry

        names = (target,) if isinstance(target, str) else target
        photo = load_photogrammetry(root)
        for name in names:
            known = photo is not None and photo.get(name) is not None
            objs.move_photo(name, value, at=at, allow_unassigned=known)
    elif op == "move face":
        objs.move_face(target, value, at=at)
    elif op == "apply split":
        objs.apply_proposal(target, at=at)
    elif op == "reject split":
        objs.reject_proposal(target, at=at)
    elif op == "undo split":
        objs.undo_split(target, at=at)
    elif op == "new object":
        objs.add_object(value, oid=target or None, at=at)
    elif op == "new face":
        name = value.strip()
        face = objs.add_face(Face(name.replace(" ", "_"), name, made={"by": "hand", "at": at or now()}), target)
        objs.edits.append({"at": at or now(), "op": "add face", "target": face.id,
                          "before": None, "after": {"name": face.name, "object": target}})
    else:
        raise ValueError(f"unknown change {op!r}")
    save_objects(root, objs)
    return objs
