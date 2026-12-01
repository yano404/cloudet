"""The overlaps (ICP edges) as the new window's Scans tab shows them (layout design R2), and the review of one overlap
(R3): its scans' surface differences at the joint solution and with this overlap alone. No Qt here.

Rows: every computed pair that overlaps, with the ICP's blocks and inliers, the adjustment in use's χ²/dof and
leave-one-out test, whether the next Adjust uses it (ICP result, settings, the overlaps left out by a decision:
:func:`cloudet.registration.inputs.edge_acceptance`) and, where it differs, what the adjustment in use did ("*",
as the current window's table).

Review: :func:`cloudet.registration.overlap.check_overlap_points` (each point of one scan against the other's local
planes, gathered per block) twice on the ICP's thinned clouds — the scans placed by the joint solution, and the
source placed onto the target by this overlap's ICP transform alone — and the cubes grouped into faces by their
normals (within FACE_DEG). Left large, right small: the surfaces can be matched, other observations pull the scans
apart; both large: the overlap itself (the faces chosen, mirror faces) is suspect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["FACE_DEG", "OverlapRow", "ReviewFace", "OverlapReview", "group_faces", "judge", "overlap_rows",
           "review_overlap", "review_overlap_points"]

FACE_DEG = 10.0  # cubes whose normals are within this, and ...
FACE_MM = 20.0  # ... whose centres lie within this of the face's plane, are one face (parallel walls apart are two)
MIN_CUBES = 3  # a face with fewer cubes is shown, not judged (one cube can be one stripe of the passes)
LARGE_UM = 100.0  # a face whose median is beyond this is "large" (the LLP passes' ±100–200 µm stripes are the
# limit that can be told apart, layout design R3: the cubes' spread is not judged)


@dataclass
class OverlapRow:
    source: str
    target: str
    status: str  # ICP: ok | failed | no_overlap
    blocks: int | None
    inliers: int | None
    rms_um: float | None
    used_next: bool  # the next Adjust uses it
    why: str  # why not (ICP, settings, or "excluded <date>: <reason>")
    excluded: bool  # left out by a decision (recorded)
    in_use: bool | None  # the adjustment in use used it (None: no adjustment, or the pair not in it)
    in_use_reason: str = ""
    chi2_dof: float | None = None
    test_chi2: float | None = None
    test_dof: int | None = None
    test_p: float | None = None

    @property
    def pair(self) -> tuple[str, str]:
        return self.source, self.target

    @property
    def differs(self) -> bool:
        return self.in_use is not None and self.in_use != self.used_next

    def label(self) -> str:
        return f"{_short(self.source)} ↔ {_short(self.target)}"

    def flag(self) -> str:
        """The tree's flag column: excluded / not used / the test, and "*" where the adjustment in use differs."""
        if self.excluded:
            text = "excluded"
        elif not self.used_next:
            text = "not used"
        elif self.test_p is not None and self.test_p < 0.01:
            text = f"⚠ p {self.test_p:.2g}"
        else:
            text = "✓"
        return text + (" *" if self.differs else "")


def _short(sid: str) -> str:
    return sid[5:] if sid.startswith("scan_") else sid


def overlap_rows(edges, params, exclusions, doc: dict | None) -> list[OverlapRow]:
    """One row per computed pair that overlaps (``edges``: the EdgeSet; ``doc``: the adjustment in use)."""
    from cloudet.registration.inputs import edge_acceptance

    in_use = {(e["source"], e["target"]): e for e in (doc or {}).get("edges", [])}
    excluded = {e.pair for e in exclusions}
    out = []
    for (a, b), rec in (edges.records.items() if edges is not None else ()):
        if rec.status == "no_overlap":
            continue
        ok, why = edge_acceptance(rec, params, exclusions)
        r = rec.result
        d = in_use.get((a, b), {})
        t = d.get("test") if d.get("used") else None
        out.append(OverlapRow(
            a, b, rec.status, None if r is None else int(r.n_blocks), None if r is None else int(r.n_inliers),
            None if r is None else float(r.rmse_mm) * 1e3, bool(ok), why or rec.message,
            frozenset((a, b)) in excluded, (bool(d["used"]) if d else None), str(d.get("reason", "")),
            (d["chi2"] / d["dof"]) if d.get("dof") else None,
            None if not t else float(t["chi2"]), None if not t else int(t["dof"]), None if not t else float(t["p"])))
    return out


# ---------------------------------------------------------------------- R3


@dataclass
class ReviewFace:
    normal: tuple
    joint: list = field(default_factory=list)  # (centre xyz, median µm, n points) per cube
    alone: list = field(default_factory=list)

    def median(self, which: str) -> float | None:
        cells = getattr(self, which)
        if not cells:
            return None
        w = np.array([c[2] for c in cells], float)
        m = np.array([c[1] for c in cells], float)
        order = np.argsort(m)
        cw = np.cumsum(w[order])
        return float(m[order][np.searchsorted(cw, cw[-1] / 2)])  # weighted by the points

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Two directions in the face (u, v) for its map: u the most horizontal one."""
        n = np.asarray(self.normal, float)
        z = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(z, n)
        u /= np.linalg.norm(u)
        return u, np.cross(n, u)


@dataclass
class OverlapReview:
    source: str
    target: str
    faces: list  # ReviewFace, most points first
    joint_summary: dict
    alone_summary: dict
    hint: str
    hint_level: str  # "ok" | "pulled" | "overlap" | "?"


def group_faces(cells_joint, cells_alone, max_deg: float = FACE_DEG, max_mm: float = FACE_MM) -> list[ReviewFace]:
    """The cubes of both checks grouped into faces by their normals and their planes (the larger faces first)."""
    faces: list[ReviewFace] = []
    cos = np.cos(np.radians(max_deg))

    def add(c, which):
        n = np.asarray(c.normal, float)
        x = np.asarray(c.center, float)
        for f in faces:
            fn = np.asarray(f.normal, float)
            x0 = np.asarray((f.joint or f.alone)[0][0], float)
            if abs(float(np.dot(n, fn))) >= cos and abs(float(np.dot(x - x0, fn))) <= max_mm:
                getattr(f, which).append((tuple(c.center), float(c.median_um), int(c.n_b)))
                return
        f = ReviewFace(tuple(n))
        getattr(f, which).append((tuple(c.center), float(c.median_um), int(c.n_b)))
        faces.append(f)

    for c in sorted(cells_joint, key=lambda c: -c.n_b):
        add(c, "joint")
    for c in cells_alone:
        add(c, "alone")
    return sorted(faces, key=lambda f: -sum(x[2] for x in f.joint + f.alone))


def _all(faces, which) -> dict:
    m = np.array([x[1] for f in faces for x in getattr(f, which)], float)
    if not len(m):
        return {"n_cells": 0}
    return {"n_cells": int(len(m)), "median_um": float(np.median(m)), "rms_um": float(np.sqrt(np.mean(m ** 2)))}


def judge(faces) -> tuple[str, str]:
    """The card's hint: which map is large (faces' medians, all cubes' RMS)."""
    j, a = _all(faces, "joint"), _all(faces, "alone")
    if not j.get("n_cells") or not a.get("n_cells"):
        return "?", "no common faces found (too little overlap in the thinned clouds)"
    judged = [f for f in faces if len(f.joint) >= MIN_CUBES or len(f.alone) >= MIN_CUBES] or faces
    jm = max((abs(f.median("joint")) for f in judged if len(f.joint) >= MIN_CUBES), default=0.0)
    am = max((abs(f.median("alone")) for f in judged if len(f.alone) >= MIN_CUBES), default=0.0)
    # the faces' medians only: the cubes' spread is mostly the LLP passes' stripes (±100–200 µm), not a pose
    big_j = jm > LARGE_UM
    big_a = am > LARGE_UM
    meds = ", ".join(f"{f.median('joint'):+.0f}" for f in faces if f.joint)
    alone = ", ".join(f"{f.median('alone'):+.0f}" for f in faces if f.alone)
    if big_j and not big_a:
        return "pulled", (f"Joint solution: faces differ by {meds} µm. This overlap alone: median {a['median_um']:+.0f}, "
                          f"RMS {a['rms_um']:.0f} µm → the surfaces can be matched; other observations pull the two "
                          "scans apart (find them with Check).")
    if big_j and big_a:
        return "overlap", (f"Both large (joint: {meds} µm; alone: {alone} µm) → suspect the overlap "
                           "itself (the faces chosen, mirror faces).")
    if big_a:
        return "?", (f"Only this overlap alone is large ({alone} µm): the ICP result does not match the "
                     "surfaces as the joint solution does (look at the ICP's faces).")
    return "ok", f"Both small (faces, joint: {meds} µm; alone: {alone} µm)."


def review_overlap_points(source: str, target: str, src_xyz, tgt_xyz, T_source, T_target, icp_transform, pose, *,
                          local_mm: float = 20.0, block_mm: float = 100.0, overlap_mm: float = 3.0) -> OverlapReview:
    """The review from the two scans' points (each in its own exported frame). ``icp_transform``: the overlap's
    ICP result (source → target's frame)."""
    from cloudet.registration.overlap import check_overlap_points

    src_xyz, tgt_xyz = np.asarray(src_xyz, float), np.asarray(tgt_xyz, float)
    A = tgt_xyz @ T_target[:3, :3].T + T_target[:3, 3]
    B_joint = src_xyz @ T_source[:3, :3].T + T_source[:3, 3]
    M = T_target @ np.asarray(icp_transform, float)
    B_alone = src_xyz @ M[:3, :3].T + M[:3, 3]
    kw = dict(block_mm=block_mm, overlap_mm=overlap_mm, local_mm=local_mm, min_local_points=10, min_points=30)
    joint = check_overlap_points(target, source, A, B_joint, pose, **kw)
    alone = check_overlap_points(target, source, A, B_alone, pose, **kw)
    faces = group_faces(joint.cells, alone.cells)
    level, hint = judge(faces)
    return OverlapReview(source, target, faces, _all(faces, "joint"), _all(faces, "alone"), hint, level)


def review_overlap(root: str | Path, source: str, target: str) -> OverlapReview:
    """The review of the computed overlap source → target of a registered project (reads the ICP's thinned clouds
    and the adjustment in use; writes nothing but a missing thinned cloud's cache, as Compute overlaps does)."""
    from cloudet.project.store import load_settings
    from cloudet.registration.edges import _thinned_cloud, load_edges
    from cloudet.registration.edge_cache import scan_cloud_identity
    from cloudet.registration.propagate import load_pose_covariance
    from cloudet.registration.scans import load_scans

    root = Path(root)
    params = load_settings(root).registration
    scans = load_scans(root)
    edges = load_edges(root, scans)
    rec = None if edges is None else edges.records.get((source, target))
    if rec is None or rec.result is None:
        raise ValueError(f"no ICP result for {source} → {target} (Compute overlaps)")
    pose = load_pose_covariance(root)
    for s in (source, target):
        if s not in pose.transforms:
            raise ValueError(f"{s} is not registered (Adjust first)")
    by_id = {s.id: s for s in scans.scans}
    pts = {s: _thinned_cloud(root, by_id[s], params.voxel_mm, scan_cloud_identity(root, by_id[s]))
           for s in (source, target)}
    return review_overlap_points(source, target, pts[source], pts[target], pose.transforms[source],
                                 pose.transforms[target], rec.result.transform, pose,
                                 block_mm=float(params.block_mm), overlap_mm=float(params.overlap_mm))
