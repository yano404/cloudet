"""Geometry of proposed splits of faces into levels."""

from itertools import combinations

import numpy as np

from cloudet.data.constants import STEP_GAP_MM, STEP_PLANE_MM
from cloudet.data.rules import RuleValues


def _plane(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    k = int(np.argmax(np.abs(n)))
    return (n if n[k] > 0 else -n), c


def _on_a_line(Q: np.ndarray, line_mm) -> bool:
    """The points lie along one straight line (their spread across it within LINE_MM rms)."""
    s = np.linalg.svd(Q - Q.mean(axis=0), compute_uv=False)
    return float(s[1]) / np.sqrt(len(Q)) <= line_mm


def height_reference_plane(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the least-squares plane normal and center used to measure step heights."""
    c = P.mean(axis=0)
    n = np.linalg.eigh((P - c).T @ (P - c))[1][:, 0]
    return n, c


def _levels(h: np.ndarray, gap_mm: float) -> list[np.ndarray]:
    order = np.argsort(h)
    return np.split(order, np.flatnonzero(np.diff(h[order]) > gap_mm) + 1)


def split_by_height(P: np.ndarray, gap_mm: float = STEP_GAP_MM, level_mm: float = STEP_PLANE_MM) -> list[np.ndarray]:
    """The stickers (points P) as faces: one when they lie within ``gap_mm`` / 2 of their plane; otherwise
    the normal (of their plane or of a plane through three of them) along which their heights fall into the
    fewest levels — neighbours more than ``gap_mm`` apart, each level within ``level_mm`` — and the levels.
    (Their own plane alone is tilted by a step whose levels sit on different sides.) Returns index arrays."""
    idx = np.arange(len(P))
    if len(P) < 4:
        return [idx]
    n, c = height_reference_plane(P)
    r = (P - c) @ n
    if np.abs(r).max() <= gap_mm / 2:
        return [idx]
    best = None
    for tri in [None, *combinations(range(len(P)), 3)]:
        if tri is None:
            m = n
        else:
            m = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
            if np.linalg.norm(m) < 1e-9:
                continue
            m = m / np.linalg.norm(m)
        h = P @ m
        levels = _levels(h, gap_mm)
        if any(np.ptp(h[lv]) > level_mm for lv in levels) or len(levels) < 1:
            continue
        spread = float(sum(np.var(h[lv]) * len(lv) for lv in levels))
        key = (len(levels), spread)
        if best is None or key < best[0]:
            best = (key, levels)
    if best is None:  # no normal gives tidy levels: one face (its fit says how far the stickers scatter)
        return [idx]
    return sorted((np.sort(lv) for lv in best[1]), key=lambda lv: int(lv[0]))  # in the stickers' order


def propose_levels(face_id: str, names: list[str], P: np.ndarray, *, values=None, gap_mm=None) -> dict | None:
    """Propose splitting assigned photogrammetry points using only their geometry."""
    if len(P) < 4:
        return None
    rules = values or RuleValues()
    gap = rules.step_gap_mm if gap_mm is None else gap_mm
    parts = split_by_height(P, gap_mm=gap, level_mm=rules.step_plane_mm)
    if len(parts) < 2:
        return None
    big = max(parts, key=len)
    n0, c0 = _plane(P[big])
    out = []
    for lv in parts:
        Q = P[lv]
        rec = {"photo": [names[i] for i in lv], "n": int(len(lv)),
               "offset_mm": round(float(np.mean((Q - c0) @ n0)), 3)}
        rec["line"] = bool(len(lv) >= 3 and _on_a_line(Q, rules.step_line_mm))
        if len(lv) >= 3 and not rec["line"]:
            n, c = _plane(Q)
            rec["flatness_mm"] = round(float(np.abs((Q - c) @ n).max()), 3)
            rec["angle_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(float(n @ n0)))))), 2)
        else:
            # one or two points, or points along one line: no plane of their own, so no
            # angle (a plane through a line takes any tilt about it: an angle shown would be an artefact)
            rec["flatness_mm"] = None
            rec["angle_deg"] = None
        out.append(rec)
    angles = [r["angle_deg"] for r in out if r["angle_deg"] is not None]
    return {
        "face": face_id, "status": "proposed", "rule": f"split_by_height (levels {gap:g} mm apart, each within {rules.step_plane_mm:g} mm)",
        # parallel planes (a step): every level of three or more points within PARALLEL_DEG of the largest
        "parallel": all(a <= rules.step_parallel_deg for a in angles),
        "levels_without_plane": [r["photo"] for r in out if r["n"] < 3 or r["line"]],
        "parts": [r["photo"] for r in out], "levels": out,
        "distance_mm": {names[i]: round(float((P[i] - c0) @ n0), 3) for i in range(len(names))},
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
    return {"follows_name_rules": sorted(sorted(part) for part in proposal["parts"]) == groups}


def level_proposals(objects, photo, values, *, only=None, name_rules=None):
    """Current suggestions, retaining saved decisions and the legacy proposal when coordinates are absent."""
    decided = {p["face"] for p in objects.proposals if p.get("status") != "proposed"}
    proposals = {}
    for _, face in objects.faces():
        if only is not None and face.id != only:
            continue
        current = objects.proposal(face.id)
        if current is None and face.id in decided:
            continue
        has_coordinates = all(name in photo for name in face.photo)
        if has_coordinates:
            points = np.asarray([photo[name] for name in face.photo], float)
            current = propose_levels(face.id, face.photo, points, values=values)
        if current is not None:
            current = {key: value for key, value in current.items()
                       if key not in ("face_numbers", "follows_face_numbers", "follows_name_rules")}
            current.update(_name_rule_evidence(current, face.photo, name_rules))
            proposals[face.id] = current
    return proposals
