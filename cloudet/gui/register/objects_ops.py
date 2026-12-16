"""Edit objects and face assignments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from cloudet.data.catalogue_record_rules import require_current_level_proposal
from cloudet.data.name_rules import NameMatch
from cloudet.data.operations.catalogue_photos import methods_from_photo_edits
from cloudet.data.operations.catalogue_splits import proposal_photo_groups
from cloudet.surfaces.level_proposals import largest_level_angle

__all__ = ["OPS", "name_rule_marker_rows", "proposal_flag", "proposal_text"]

OPS = ("rename object", "rename face", "move photo", "move face", "apply split", "reject split", "undo split",
       "new object", "new face")


def proposal_flag(pr: dict) -> str:
    """Describe a possible split in the face tree."""
    require_current_level_proposal(pr)
    levels = pr.get("levels", [])
    offsets = [level["offset_mm"] for level in levels]
    count = len(offsets)
    separation = max(offsets) - min(offsets) if offsets else 0.0
    angle = largest_level_angle(levels)
    if angle is None:
        return f"{count} levels {separation:.1f} mm apart, tilt unavailable · split into {count} faces?"
    if pr.get("parallel"):
        return f"{count} levels {separation:.1f} mm apart · split into {count} faces?"
    return f"{count} levels, {angle:.1f}° apart · split into {count} faces?"


def proposal_text(pr: dict) -> str:
    """Describe the proposed level groups and any that only determine a line."""
    parts = " · ".join(f"{len(p)} ({', '.join(p[:3])}{'…' if len(p) > 3 else ''})"
                       for p in proposal_photo_groups(pr))
    flat = [lv for lv in pr.get("levels", []) if lv.get("line")]
    line = f"; {len(flat)} level(s) along a line: no plane, no angle" if flat else ""
    return f"{proposal_flag(pr)} ({parts}){line}"


@dataclass(frozen=True)
class NameRuleRow:
    name: str
    target: str = ""
    number: int | None = None
    source: str = ""
    note: str = ""
    suggestion: NameMatch | None = None
    problem: str = ""
    target_face: tuple[str, str] | None = None
    conflicts_assignment: bool = False


def name_rule_marker_rows(rules, names, objects):
    """Show current assignments and the rules' suggestions for empty rows."""
    assigned = {name: (obj, face) for obj, face in objects.faces() for name in face.photo}
    object_names = Counter(obj.name for obj in objects.objects)
    provenance = {**methods_from_photo_edits(objects.edits), **objects.photo_assignment_methods}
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
            conflicts = suggestion is not None and (suggestion.object_name, suggestion.face_name) != (object_name, label)
            if conflicts:
                note = f"The rule reads {suggestion.object_name} › {suggestion.face_name}; kept as assigned."
            name_number = match.marker if match else None
            rows.append(NameRuleRow(name, f"{object_name} › {label}", name_number, source, note,
                                    target_face=(object_name, label), conflicts_assignment=conflicts))
        elif suggestion and object_names[match.object_name] > 1:
            rows.append(NameRuleRow(name, note=f"Several objects are named {match.object_name}.",
                                    problem="object name is shared"))
        elif suggestion:
            rows.append(NameRuleRow(name, f"{match.object_name} › {match.face_name}", match.marker,
                                  "rule", match.note, suggestion, target_face=(match.object_name, match.face_name)))
        elif match:
            rows.append(NameRuleRow(name, match.object_name, match.marker, note="The pattern reads an object only.",
                                    problem="no face in the pattern"))
        else:
            status = "two faces" if " in two faces:" in issue else "not read"
            rows.append(NameRuleRow(name, note=issue, problem=status))
    return rows
