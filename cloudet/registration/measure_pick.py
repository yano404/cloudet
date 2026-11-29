"""A face picked once on every scan (Measure, stage 1): each scan's pick as a plane of its own frame.

Measure's P (:func:`cloudet.registration.face_gap.face_gap_project`) gives the face's pick on every scan
that sees it: the seed scan's points (``face.uvh`` / ``face.index``) and the others' regions
(``face.regions``), all in the face's u, v, h. :func:`pick_members` turns each into what a Measure group
holds: the source-cloud vertex numbers and a plane fitted to them in the scan's own (exported) frame (Mark's
robust fit), with its inliers. The window saves them as groups named after the face in
``measure/<scan>/groups`` and maps the name to them in ``measure/faces.json``
(:func:`faces_with_pick`). GUI-independent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PickMember", "faces_with_pick", "pick_members"]

MIN_PICK_POINTS = 10


@dataclass(frozen=True)
class PickMember:
    scan: str
    indices: np.ndarray  # vertex numbers in the scan's source cloud
    plane: dict  # the fit entry (plane_index 0): normal, d (scan frame), n_points, mad_sigma_mm, inlier_local …

    @property
    def fingerprint(self) -> str:
        from cloudet.registration.named_faces import plane_fingerprint

        return plane_fingerprint(self.plane["normal"], self.plane["d"], self.plane["n_points"])


def pick_members(face, transforms: dict) -> dict[str, PickMember]:
    """Each scan's pick of ``face`` as a plane of the scan's own frame (``transforms``: scan → 4×4, exported
    → registered). The normal faces the camera of the pick. Scans with fewer than ``MIN_PICK_POINTS``
    points in their pick are left out."""
    from cloudet.core.plane import robust_fit_plane

    picks = {face.scan: (face.uvh, face.index)}
    picks.update({s: (r.uvh, r.index) for s, r in face.regions.items()})
    out = {}
    for sid, (uvh, idx) in picks.items():
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) < MIN_PICK_POINTS or sid not in transforms:
            continue
        uvh = np.asarray(uvh, dtype=np.float64)
        T = np.asarray(transforms[sid], dtype=np.float64)
        world = face.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2])
        local = (world - T[:3, 3]) @ T[:3, :3]
        res = robust_fit_plane(local)
        n = np.asarray(res.plane.normal, dtype=np.float64)
        k = float(np.linalg.norm(n))
        n, d = n / k, float(res.plane.d) / k
        if (T[:3, :3] @ n) @ face.n < 0:  # towards the camera, as the face's n
            n, d = -n, -d
        mask = np.asarray(res.inlier_mask, dtype=bool)
        resid = local[mask] @ n + d
        mad = float(1.4826 * np.median(np.abs(resid - np.median(resid)))) if len(resid) else 0.0
        out[sid] = PickMember(sid, idx, {
            "plane_index": 0, "normal": n.tolist(), "d": d, "n_points": int(mask.sum()),
            "status": "ok", "reasons": ["measure_pick"], "mad_sigma_mm": mad, "threshold_mm": float(res.threshold),
            "inlier_local": np.flatnonzero(mask).astype(np.int64),
        })
    return out


def faces_with_pick(faces, name: str, members: dict, phase: str = "measure"):
    """``faces`` (NamedFaces) with ``name`` mapped to exactly ``members`` (its earlier members dropped: a
    re-pick replaces them); each member is the group named ``name`` of its scan, plane 0."""
    from cloudet.registration.named_faces import FaceMember, NamedFaces

    name = str(name).strip()
    if not name:
        raise ValueError("a face needs a name")
    if not members:
        raise ValueError(f"{name}: no scan's pick to save")
    out = dict(faces.faces)
    out.pop(name, None)
    new = tuple(FaceMember(m.scan, phase, name, 0, m.fingerprint) for m in members.values())
    keys = {m.key for m in new}
    for other, ms in list(out.items()):  # a group belongs to one name
        kept = tuple(m for m in ms if m.key not in keys)
        if kept:
            out[other] = kept
        else:
            out.pop(other)
    out[name] = new
    return NamedFaces(out)
