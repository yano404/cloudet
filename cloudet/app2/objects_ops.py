"""R1c's operations on the project's objects (``objects/objects.json``, the data layer's :mod:`cloudet.objects.model`;
objects.json is the truth: the new window never writes faces.json). No Qt here.

* :func:`proposal_rows` / :func:`create_objects`: the objects and faces made from the photogrammetry names (with
  faces.json's names migrated, as ``cloudet objects`` shows them), shown as a table, then written.
* :func:`edit_objects`: one hand change (rename, move a sticker to another face, move a face, confirm or turn down
  a split proposed, undo a split, a new object), checked, written whole; each kept in ``edits`` with when and the
  value before (the model does that).
"""

from __future__ import annotations

from pathlib import Path

from cloudet.objects.model import Objects, load_objects, now, save_objects

__all__ = ["OPS", "create_objects", "edit_objects", "proposal_flag", "proposal_rows", "proposal_text"]

OPS = ("rename object", "rename face", "move photo", "move face", "apply split", "reject split", "undo split",
       "new object")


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


def proposal_rows(view) -> list[tuple[str, str, str]]:
    """(object › face, points, note) per face of the objects made from the names (``view``: a ProjectView)."""
    prop = {p["face"]: p for p in view.objects.proposals if p.get("status") == "proposed"}
    rows = []
    for o in view.objects.objects:
        for f in o.faces:
            note = proposal_text(prop[f.id]) if f.id in prop else "✓ one plane"
            rows.append((f"{o.name} › {f.name}", str(len(f.photo)), note))
    for f in view.objects.unassigned:
        rows.append((f"Unassigned › {f.name}", str(len(f.photo)), (f.made or {}).get("by", "")))
    return rows


def create_objects(root: str | Path, *, at: str | None = None) -> Objects:
    """Write objects.json from the photogrammetry names (and faces.json's names migrated); refused when there is
    one already (it is the truth: edit it, do not make it again)."""
    from cloudet.objects.project import project_view

    root = Path(root)
    if load_objects(root) is not None:
        raise ValueError("objects/objects.json exists: edit its objects (it is not made again)")
    view = project_view(root)
    objs = view.objects
    objs.edits.append({"at": at or now(), "op": "create from photogrammetry names", "target": "",
                       "before": None, "after": {"objects": len(objs.objects), "notes": list(view.notes)}})
    save_objects(root, objs)
    return objs


def edit_objects(root: str | Path, op: str, target: str, value=None, *, at: str | None = None) -> Objects:
    """One change to the project's objects, written. ``target``: the object id, face id or photogrammetry name;
    ``value``: the new name, the face / object to move to, or the new object's name."""
    objs = load_objects(root)
    if objs is None:
        raise ValueError("no objects yet: Create objects from names first")
    if op == "rename object":
        objs.rename_object(target, value, at=at)
    elif op == "rename face":
        objs.rename_face(target, value, at=at)
    elif op == "move photo":
        objs.move_photo(target, value, at=at)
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
    else:
        raise ValueError(f"unknown change {op!r}")
    save_objects(root, objs)
    return objs
