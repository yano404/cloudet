"""Objects and faces made from the photogrammetry names (Z + symbol + direction + numbers): one object per
symbol (named after the table's detector), one face per symbol and direction. Faces whose points lie on two or
more parallel planes (Block One's downstream flange, Panel One's left plate) are not split here: the split found from the
points (:func:`cloudet.registration.sticker_faces.split_by_height`, as From stickers… splits) is proposed with
its evidence — each point's distance from the planes — and a person applies it (:meth:`Objects.split_face`).
The face number in the names is shown beside it, not used.
"""

from __future__ import annotations

import numpy as np

from cloudet.objects.plane_levels import _plane
from cloudet.objects.model import Face, Obj, Objects, now
from cloudet.ui.legacy_objects.names import DIRECTIONS, parse_photo_name

__all__ = ["objects_from_photo", "step_proposal", "ONE_PLANE_MM", "PARALLEL_DEG"]

from cloudet.project.rules import RuleValues, STEP_PARALLEL_DEG as PARALLEL_DEG, STEP_PLANE_MM as ONE_PLANE_MM


def step_proposal(face_id: str, names: list[str], P: np.ndarray, *, values=None) -> dict | None:
    """The geometric split with the old window's comparison to the names' face numbers."""
    from cloudet.objects.plane_levels import propose_levels

    rules = values or RuleValues()
    proposal = propose_levels(face_id, names, P, values=rules, gap_mm=rules.step_gap_mm)
    if proposal is None:
        return None
    digits = {}
    for nm in names:
        pn = parse_photo_name(nm)
        digits.setdefault(pn.face_number if pn else None, []).append(nm)
    by_digit = sorted(sorted(v) for v in digits.values())
    proposal["follows_face_numbers"] = sorted(sorted(part) for part in proposal["parts"]) == by_digit
    proposal["face_numbers"] = {str(k): sorted(v) for k, v in sorted(digits.items(), key=lambda x: str(x[0]))}
    return proposal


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
