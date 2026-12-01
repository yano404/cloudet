"""Objects and faces made from the photogrammetry names (Z + symbol + direction + numbers): one object per
symbol (named after the table's detector), one face per symbol and direction. Faces whose points lie on two or
more parallel planes (Block One's downstream flange, Panel One's left plate) are not split here: the split found from the
points (:func:`cloudet.registration.sticker_faces.split_by_height`, as From stickers… splits) is proposed with
its evidence — each point's distance from the planes — and a person applies it (:meth:`Objects.split_face`).
The face number in the names is shown beside it, not used.
"""

from __future__ import annotations

import numpy as np

from cloudet.objects.model import Face, Obj, Objects, now
from cloudet.objects.names import DIRECTIONS, parse_photo_name

__all__ = ["objects_from_photo", "step_proposal", "ONE_PLANE_MM", "PARALLEL_DEG"]

PARALLEL_DEG = 1.0  # a proposal's levels are a step (parallel planes) when their planes are within this
ONE_PLANE_MM = 1.0  # a face's points farther than this from their plane are said (not one flat face)
LINE_MM = 2.0  # a level whose points lie within this (rms) of one straight line has no plane: no angle given


def _plane(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    k = int(np.argmax(np.abs(n)))
    return (n if n[k] > 0 else -n), c


def _on_a_line(Q: np.ndarray) -> bool:
    """The points lie along one straight line (their spread across it within LINE_MM rms)."""
    s = np.linalg.svd(Q - Q.mean(axis=0), compute_uv=False)
    return float(s[1]) / np.sqrt(len(Q)) <= LINE_MM


def step_proposal(face_id: str, names: list[str], P: np.ndarray) -> dict | None:
    """The proposal for one face: None when its points lie on one plane (within the splitter's 1.5 mm) or are
    too few; else its parts with each point's distance from the plane of the largest part, each part's own
    flatness, the parts' separation along that plane's normal and their angle, and whether the parts follow the
    names' face numbers."""
    from cloudet.registration.sticker_faces import split_by_height

    if len(P) < 4:
        return None
    parts = split_by_height(P)
    if len(parts) < 2:
        return None
    big = max(parts, key=len)
    n0, c0 = _plane(P[big])
    out = []
    for lv in parts:
        Q = P[lv]
        rec = {"photo": [names[i] for i in lv], "n": int(len(lv)),
               "offset_mm": round(float(np.mean((Q - c0) @ n0)), 3)}
        rec["line"] = bool(len(lv) >= 3 and _on_a_line(Q))
        if len(lv) >= 3 and not rec["line"]:
            n, c = _plane(Q)
            rec["flatness_mm"] = round(float(np.abs((Q - c) @ n).max()), 3)
            rec["angle_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(float(n @ n0)))))), 2)
        else:
            # one or two points, or points along one line (Rail's ZTXL21…25): no plane of their own, so no
            # angle (a plane through a line takes any tilt about it: an angle shown would be an artefact)
            rec["flatness_mm"] = None
            rec["angle_deg"] = None
        out.append(rec)
    digits = {}
    for nm in names:
        pn = parse_photo_name(nm)
        digits.setdefault(pn.face_number if pn else None, []).append(nm)
    by_digit = sorted(sorted(v) for v in digits.values())
    angles = [r["angle_deg"] for r in out if r["angle_deg"] is not None]
    return {
        "face": face_id, "status": "proposed", "rule": "split_by_height (levels 3 mm apart, each within 1 mm)",
        # parallel planes (a step): every level of three or more points within PARALLEL_DEG of the largest
        "parallel": all(a <= PARALLEL_DEG for a in angles),
        "levels_without_plane": [r["photo"] for r in out if r["n"] < 3 or r["line"]],
        "parts": [r["photo"] for r in out], "levels": out,
        "distance_mm": {names[i]: round(float((P[i] - c0) @ n0), 3) for i in range(len(names))},
        "follows_face_numbers": sorted(sorted(r["photo"]) for r in out) == by_digit,
        "face_numbers": {str(k): sorted(v) for k, v in sorted(digits.items(), key=lambda x: str(x[0]))},
    }


def objects_from_photo(points: dict, *, at: str | None = None) -> tuple[Objects, list[str]]:
    """``points``: name -> xyz (any one frame). Returns the objects (each face's points, the proposals) and the
    notices: names not following the rule (left out), symbols not in the table, faces not flat."""
    at = at or now()
    notes, groups, symbols = [], {}, {}
    for name in sorted(points, key=lambda s: (len(s), s)):
        pn = parse_photo_name(name)
        if pn is None:
            notes.append(f"{name}: not Z + symbol + direction + numbers; left out")
            continue
        groups.setdefault((pn.symbol, pn.direction), []).append(name)
        symbols.setdefault(pn.symbol, pn)
    objs = Objects()
    for sym in sorted(symbols):
        pn = symbols[sym]
        if not pn.known:
            notes.append(f"symbol {sym!r} ({', '.join(n for (s, _d), ns in groups.items() if s == sym for n in ns[:2])}…) "
                         "is not in the table: an object of its own name (which detector it is: not decided)")
        o = Obj(sym, pn.detector, sym)
        for (s, d), names in sorted(groups.items(), key=lambda x: (x[0][0], "LRTUDB".index(x[0][1]))):
            if s != sym:
                continue
            fid = f"{sym}_{d}"
            o.faces.append(Face(fid, fid, d, tuple(names), [], {"by": "photo-names", "at": at,
                                                                  "rule": f"{pn.written}{d}… → {DIRECTIONS[d]} face"}))
            P = np.array([points[n] for n in names], dtype=np.float64)
            pr = step_proposal(fid, names, P)
            if pr is not None:
                objs.proposals.append(pr)
            elif len(P) >= 3:
                n, c = _plane(P)
                worst = float(np.abs((P - c) @ n).max())
                if worst > ONE_PLANE_MM:
                    notes.append(f"{fid}: its points are {worst:.1f} mm from their plane (not one flat face)")
        objs.objects.append(o)
    return objs, notes
