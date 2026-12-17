"""Geometry of proposed splits of faces into levels."""

from functools import lru_cache

import numpy as np

from cloudet.core.plane_levels import height_reference_plane, split_by_height
from cloudet.data.catalogue_record_rules import require_current_level_proposal
from cloudet.data.operations.catalogue_splits import proposal_photo_groups
from cloudet.data.rules import RuleValues


_CACHED_SPLITS = 128  # Maximum distinct photo configurations retained across proposals.
_CACHED_PHOTO_POINTS = 128  # Bound the coordinate bytes retained for each split.


@lru_cache(maxsize=_CACHED_SPLITS)
def _split_photo_rows(coordinates: bytes, dtype: np.dtype, gap_mm: float, thickness_mm: float):
    points = np.frombuffer(coordinates, dtype=dtype).reshape(-1, 3)
    return tuple(split_by_height(points, gap_mm=gap_mm, level_mm=thickness_mm))


def _on_a_line(points: np.ndarray, line_mm) -> bool:
    """Tell whether the RMS spread across the points' line is within tolerance."""
    singular_values = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return float(singular_values[1]) / np.sqrt(len(points)) <= line_mm


def largest_level_angle(levels) -> float | None:
    """Find the largest difference in tilt when at least two levels have planes."""
    angles = [level["angle_deg"] for level in levels if level.get("angle_deg") is not None]
    return max(angles) if len(angles) > 1 else None


def proposed_level_geometry(proposal: dict) -> tuple[int, float, float | None, bool]:
    """Describe the saved levels using their recorded parallel decision."""
    require_current_level_proposal(proposal)
    levels = proposal.get("levels", [])
    offsets = [level["offset_mm"] for level in levels]
    separation = max(offsets) - min(offsets) if offsets else 0.0
    return len(levels), separation, largest_level_angle(levels), bool(proposal.get("parallel"))


def propose_levels(face_id: str, names: list[str], points: np.ndarray, *, values=None, gap_mm=None) -> dict | None:
    """Propose splitting assigned photogrammetry points using only their geometry."""
    if len(points) < 4:
        return None
    rules = values or RuleValues()
    gap = rules.step_gap_mm if gap_mm is None else gap_mm
    cacheable = (points.shape == (len(points), 3) and len(points) <= _CACHED_PHOTO_POINTS
                 and points.flags.c_contiguous and points.flags.aligned and points.dtype.kind in "fiu")
    if cacheable:
        parts = _split_photo_rows(points.tobytes(), points.dtype, gap, rules.step_plane_mm)
    else:
        parts = split_by_height(points, gap_mm=gap, level_mm=rules.step_plane_mm)
    if len(parts) < 2:
        return None
    largest_index = max(range(len(parts)), key=lambda number: len(parts[number]))
    levels = [points[members] for members in parts]
    largest = levels[largest_index]
    if len(largest) < 3 or _on_a_line(largest, rules.step_line_mm):
        return None
    try:
        reference_normal, reference_centre = height_reference_plane(largest)
    except ValueError:
        return None
    out = []
    for number, (members, level_points) in enumerate(zip(parts, levels)):
        rec = {"photo": [names[i] for i in members], "n": int(len(members)),
               "offset_mm": round(float(np.mean((level_points - reference_centre) @ reference_normal)), 3)}
        rec["line"] = bool(len(members) >= 3 and _on_a_line(level_points, rules.step_line_mm))
        if len(members) >= 3 and not rec["line"]:
            normal, centre = ((reference_normal, reference_centre) if number == largest_index
                              else height_reference_plane(level_points))
            rec["flatness_mm"] = round(float(np.abs((level_points - centre) @ normal).max()), 3)
            cosine = min(1.0, abs(float(normal @ reference_normal)))
            rec["angle_deg"] = float(np.degrees(np.arccos(cosine)))
        else:
            # one or two points, or points along one line: no plane of their own, so no
            # angle (a plane through a line takes any tilt about it: an angle shown would be an artefact)
            rec["flatness_mm"] = None
            rec["angle_deg"] = None
        out.append(rec)
    angle = largest_level_angle(out)
    for level in out:
        if level["angle_deg"] is not None:
            level["angle_deg"] = round(level["angle_deg"], 2)
    return {
        "face": face_id, "status": "proposed", "rule": f"split_by_height (levels {gap:g} mm apart, each within {rules.step_plane_mm:g} mm)",
        "parallel": angle is not None and angle <= rules.step_parallel_deg,
        "levels_without_plane": [r["photo"] for r in out if r["n"] < 3 or r["line"]],
        "levels": out,
        "distance_mm": {name: round(float((points[index] - reference_centre) @ reference_normal), 3)
                        for index, name in enumerate(names)},
    }


def _name_rule_evidence(proposal, names, rules):
    if rules is None or not rules.configured:
        return {}
    by_face = {}
    for name in names:
        match, _ = rules.interpret(name)
        if match is None or match.face_name is None or match.marker is None:
            return {}
        by_face.setdefault((match.object_name, match.face_name), []).append(name)
    groups = sorted(sorted(points) for points in by_face.values())
    return {"follows_name_rules": sorted(sorted(part) for part in proposal_photo_groups(proposal)) == groups}


def level_proposals(objects, photo, values, *, only=None, name_rules=None):
    """Compute current suggestions for faces with all of their photo coordinates."""
    decided = {p["face"] for p in objects.proposals if p.get("status") != "proposed"}
    proposals = {}
    for _, face in objects.faces():
        if only is not None and face.id != only:
            continue
        if face.id in decided and objects.proposal(face.id) is None:
            continue
        if any(name not in photo for name in face.photo):
            continue
        points = np.asarray([photo[name] for name in face.photo], float)
        current = propose_levels(face.id, face.photo, points, values=values)
        if current is not None:
            current.update(_name_rule_evidence(current, face.photo, name_rules))
            proposals[face.id] = current
    return proposals
