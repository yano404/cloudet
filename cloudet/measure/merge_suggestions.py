"""Merge suggestions."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import numpy as np
from cloudet.core.se3 import rotate_vector, transform_point, transform_rows
from cloudet.measure.saved_faces import load_face_planes
from cloudet.data.pose_files import load_pose_covariance


def suggest_face_merges(root: str | Path, phase: str = "measure", *, phases: tuple | None = None,
                        max_angle_deg: float = 1.0, max_gap_mm: float = 2.0, require_overlap: bool = True,
                        params=None) -> list[dict]:
    """Faces of different scans that look like one face, as recipe face specs to merge (nothing is
    merged by this; a person decides). The rule of ``evaluate-faces --estimate-delta``: normals within
    ``max_angle_deg``, ``max_gap_mm`` apart along the normal and, with ``require_overlap``, each centre
    within the other's extent; without it, one plane seen in places that do not overlap (as the
    non-overlapping plane ties; then use a tighter angle and gap). ``phases``: the phases whose
    planes are compared (default: ``phase``'s only; Mark's are "register"). Each candidate: the angle,
    the difference n_A · (c_B − c_A) (µm), the centres' distance, the overlap (the smaller fraction of
    one face's extent inside the other's) and the ratio of the difference to its predicted 1σ."""
    from cloudet.data.store import load_settings
    from cloudet.core.pose_uncertainty import PlaneObservation, plane_pair_gap

    root = Path(root)
    params = params or load_settings(root).registration
    pose = load_pose_covariance(root)
    planes = []
    for ph in (phases or (phase,)):
        planes += [(p, ph) for p in load_face_planes(root, ph) if p.scan in pose.transforms]
    reg = {}
    for p, ph in planes:
        T = pose.transforms[p.scan]
        reg[id(p)] = (rotate_vector(T, p.normal), transform_point(T, p.center), transform_rows(T, p.corners))

    def uv(c, k):
        e1, e2 = k[1] - k[0], k[3] - k[0]
        q = c - k[0]
        return float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)

    def inside(c, k):
        u, v = uv(c, k)
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    def fraction_in(ka, kb):
        grid = [ka[0] + s1 * (ka[1] - ka[0]) + s2 * (ka[3] - ka[0]) for s1 in np.linspace(0.05, 0.95, 7)
                for s2 in np.linspace(0.05, 0.95, 7)]
        return float(np.mean([inside(g, kb) for g in grid]))

    def label(p, ph):
        return p.label if ph == "measure" else f"{ph}:{p.label}"

    cos_min = float(np.cos(np.radians(max_angle_deg)))
    out = []
    for (pa, pha), (pb, phb) in combinations(planes, 2):
        na, ca, ka = reg[id(pa)]
        nb, cb, kb = reg[id(pb)]
        if pa.scan == pb.scan or abs(float(na @ nb)) < cos_min or abs(float(na @ (cb - ca))) > max_gap_mm:
            continue
        overlap = min(fraction_in(ka, kb), fraction_in(kb, ka))
        if require_overlap and not (inside(ca, kb) and inside(cb, ka)):
            continue
        oa = PlaneObservation(pa.scan, pa.normal, pa.center, n_points=pa.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pa.sigma_point_mm)
        ob = PlaneObservation(pb.scan, pb.normal, pb.center, n_points=pb.n_points, face_sigma_mm=params.face_sigma_mm,
                              sigma_point_mm=pb.sigma_point_mm)
        g = plane_pair_gap(ob, oa, pose)  # n_A · (c_B − c_A) and its 1σ
        out.append({"faces": [label(pa, pha), label(pb, phb)], "gap_mm": g.gap_mm,
                    "angle_deg": float(np.degrees(np.arccos(min(1.0, abs(float(na @ nb)))))),
                    "centre_distance_mm": float(np.linalg.norm(cb - ca)), "overlap": overlap,
                    "sigma_mm": g.sigma_mm, "ratio": g.gap_mm / g.sigma_mm if g.sigma_mm > 0 else float("nan"),
                    "spec": {"from": "group", "kind": "plane", "scans": [
                        {"scan": p.scan, "phase": ph, "name": p.group, "plane_index": p.plane_index}
                        for p, ph in ((pa, pha), (pb, phb))]}})
    return out
