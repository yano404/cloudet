"""Operations for editing the new window's objects and face assignments."""

from __future__ import annotations

from dataclasses import dataclass

from cloudet.data.name_rules import NameMatch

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
