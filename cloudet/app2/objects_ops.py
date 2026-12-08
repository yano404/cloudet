"""Operations for editing the new window's objects and face assignments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cloudet.objects.model import Face, Obj, Objects, Source, load_objects, now, save_objects
from cloudet.project.name_rules import NameMatch

__all__ = ["OPS", "apply_marker_rows", "edit_objects", "marker_rows", "proposal_flag", "proposal_text"]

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


@dataclass(frozen=True)
class MarkerRow:
    name: str
    target: str = ""
    number: int | None = None
    source: str = ""
    note: str = ""
    suggestion: NameMatch | None = None
    problem: str = ""


def marker_rows(rules, names, objects):
    assigned = {name: (obj, face) for obj, face in objects.faces() for name in face.photo}
    provenance = {}
    for edit in objects.edits:
        if edit.get("op") == "move photogrammetry point":
            provenance[edit["target"]] = "hand"
        elif edit.get("op") == "assign photogrammetry by name rule":
            provenance[edit["target"]] = "rule"
    rows = []
    for name in dict.fromkeys(names):
        match, issue = rules.interpret(name)
        suggestion = match if match is not None and match.face_name is not None else None
        if name in assigned:
            obj, face = assigned[name]
            label = face.name
            object_name = obj.name if obj else "Unassigned"
            source = provenance.get(name, "rule" if face.made.get("by") == "photo-names" else "hand")
            note = issue
            if suggestion and (suggestion.object_name, suggestion.face_name) != (object_name, label):
                note = f"The rule reads {suggestion.object_name} › {suggestion.face_name}; kept as assigned."
            name_number = match.marker if match else None
            rows.append(MarkerRow(name, f"{object_name} › {label}", name_number, source, note))
        elif suggestion:
            rows.append(MarkerRow(name, f"{match.object_name} › {match.face_name}", match.marker,
                                  "rule", match.note, suggestion))
        elif match:
            rows.append(MarkerRow(name, match.object_name, match.marker, note="The pattern reads an object only."))
        else:
            status = "two faces" if " in two faces:" in issue else "not read"
            rows.append(MarkerRow(name, note=issue, problem=status))
    return rows


def apply_marker_rows(root, rows, *, at=None):
    """Fill only still-empty rows with the destinations accepted in the preview."""
    from cloudet.registration.photogrammetry import load_photogrammetry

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
            obj = Obj(oid, target.object_name, target.symbol)
            objects.objects.append(obj)
            by_object[obj.name] = obj
            used_ids.add(oid.casefold())
        face = by_face.get((obj.id, target.face_name))
        if face is None:
            face = objects.add_face(Face(f"{obj.id}_{target.direction}", target.face_name, target.direction,
                                         made={"by": "photo-names", "at": at or now()}), obj.id)
            by_face[obj.id, target.face_name] = face
        face.photo = tuple(sorted((*face.photo, row.name), key=lambda name: (len(name), name)))
        filled.add(row.name)
        objects.edits.append({"at": at or now(), "op": "assign photogrammetry by name rule",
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
                                                group=mark.group or None, fingerprint=mark.fingerprint))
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
    elif op in ("apply split", "reject split"):
        from cloudet.objects.plane_levels import level_proposals
        from cloudet.project.store import load_settings
        from cloudet.registration.photogrammetry import load_photogrammetry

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
        name = value.strip()
        face = objs.add_face(Face(name.replace(" ", "_"), name, made={"by": "hand", "at": at or now()}), target)
        objs.edits.append({"at": at or now(), "op": "add face", "target": face.id,
                          "before": None, "after": {"name": face.name, "object": target}})
    else:
        raise ValueError(f"unknown change {op!r}")
    save_objects(root, objs)
    return objs
