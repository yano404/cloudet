"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal.

For the detector faces (marker-handoff §6e): every plane of the Measure groups
(``measure/<scan>/groups/``, read only) is a face; for each pair (A, B) the
signed distance of a point of A to plane B along ``n_B`` and its posterior
1σ (:func:`cloudet.registration.propagate.plane_pair_gap`), evaluated at A's
centre and A's four corners (the largest is reported), split into:

* **scan connection**: the registration's pose covariance with the cross
  blocks between scans (zero for two faces of one scan);
* **plane fit**: per face δ² (``long_sigma_mm``: surface-correlated, not
  reduced by the number of points) + σ_point² / N;
* **photogrammetry** (when the registration uses it): the part of the scan
  connection a perfect photogrammetry would remove (the difference of the
  variances).

GUI-independent; ``cloudet evaluate-faces`` prints it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.core.plyio import read_ply_xyz
from cloudet.registration.propagate import PlaneObservation, PoseCovariance, load_pose_covariance, plane_pair_gap

__all__ = ["FacePair", "FacePlane", "FaceReport", "evaluate_faces", "load_face_planes"]

DOMINANT = ("scan connection", "plane fit", "photogrammetry")


@dataclass(frozen=True)
class FacePlane:
    """A fitted plane of a group, in its scan's exported frame: inlier
    centroid, normal, the four corners of its inlier extent (in-plane
    principal axes), point count and per-point noise."""

    scan: str
    group: str
    plane_index: int
    normal: np.ndarray
    center: np.ndarray
    corners: np.ndarray
    n_points: int
    sigma_point_mm: float

    @property
    def label(self) -> str:
        return f"{self.scan}/{self.group}/p{self.plane_index}"


@dataclass(frozen=True)
class FacePair:
    a: str
    b: str
    same_scan: bool
    gap_mm: float
    angle_deg: float
    sigma_um: float
    pose_um: float
    fit_um: float
    photo_um: float | None
    worst_point: str

    @property
    def dominant(self) -> str:
        """The largest of scan connection (less its photogrammetry share), plane fit, photogrammetry."""
        photo2 = (self.photo_um or 0.0) ** 2
        parts = {"scan connection": self.pose_um ** 2 - photo2, "plane fit": self.fit_um ** 2,
                 "photogrammetry": photo2}
        return max(DOMINANT, key=lambda k: parts[k])


@dataclass
class FaceReport:
    planes: list[FacePlane]
    pairs: list[FacePair]
    limit_um: float
    delta_mm: float
    phase: str
    photogrammetry: bool = False
    notes: list[str] = field(default_factory=list)

    def over_limit(self) -> list[FacePair]:
        return sorted((p for p in self.pairs if p.sigma_um > self.limit_um), key=lambda p: -p.sigma_um)

    def to_json(self) -> dict:
        return {
            "phase": self.phase, "limit_um": self.limit_um, "delta_mm": self.delta_mm,
            "photogrammetry": self.photogrammetry, "notes": self.notes,
            "faces": [{"label": p.label, "scan": p.scan, "n_points": p.n_points, "sigma_point_mm": p.sigma_point_mm,
                       "center": p.center.tolist(), "normal": p.normal.tolist()} for p in self.planes],
            "pairs": [{"a": p.a, "b": p.b, "same_scan": p.same_scan, "gap_mm": p.gap_mm, "angle_deg": p.angle_deg,
                       "sigma_um": p.sigma_um, "pose_um": p.pose_um, "fit_um": p.fit_um, "photo_um": p.photo_um,
                       "worst_point": p.worst_point, "dominant": p.dominant} for p in self.pairs],
        }


def _groups_dir(root: Path, scan: str, phase: str) -> Path:
    from cloudet.registration.multiscan import phase_dir

    return phase_dir(root, scan, phase) / "groups"


def load_face_planes(root: str | Path, phase: str = "measure") -> list[FacePlane]:
    """Every fitted plane of the ``phase`` groups of every enabled scan (read
    only: group JSON, the group's point file and the plane's inlier indices)."""
    from cloudet.registration.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    out = []
    for s in scans.enabled():
        gdir = _groups_dir(root, s.id, phase)
        for f in sorted(gdir.glob("group_*.json")) if gdir.is_dir() else []:
            doc = json.loads(f.read_text(encoding="utf-8"))
            planes = (doc.get("fit") or {}).get("planes") or []
            if not planes:
                continue
            ply = gdir / str(doc.get("ply_file") or f.with_suffix(".ply").name)
            gidx_file = gdir / str(doc.get("indices_file") or "")
            if not ply.is_file():
                continue
            pts = read_ply_xyz(ply)
            gidx = np.load(gidx_file) if doc.get("indices_file") and gidx_file.is_file() else None
            for p in planes:
                n = np.asarray(p["normal"], dtype=np.float64)
                n /= np.linalg.norm(n)
                inl = pts
                ifile = gdir / str(p.get("inlier_indices_file") or "")
                if gidx is not None and p.get("inlier_indices_file") and ifile.is_file():
                    mask = np.isin(gidx, np.load(ifile))
                    if mask.any():
                        inl = pts[mask]
                c = inl.mean(axis=0)
                c = c - (n @ c + float(p.get("d", -(n @ c)))) * n  # onto the fitted plane
                u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
                u /= np.linalg.norm(u)
                w = np.cross(n, u)
                q = (inl - c) @ np.c_[u, w]
                _, _, vt = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)
                a1 = vt[0, 0] * u + vt[0, 1] * w
                a2 = np.cross(n, a1)
                e1, e2 = (inl - c) @ a1, (inl - c) @ a2
                corners = np.array([c + s1 * a1 + s2 * a2 for s1, s2 in
                                    ((e1.min(), e2.min()), (e1.max(), e2.min()), (e1.max(), e2.max()), (e1.min(), e2.max()))])
                out.append(FacePlane(
                    scan=s.id, group=str(doc.get("name", f"G{doc.get('group_id')}")), plane_index=int(p.get("plane_index", 0)),
                    normal=n, center=c, corners=corners, n_points=int(p.get("n_points") or len(inl)),
                    sigma_point_mm=float(p.get("mad_sigma_mm") or 0.05),
                ))
    return out


def _perfect_photogrammetry_pose(root: Path, params) -> PoseCovariance | None:
    """The pose covariance with the registration's photogrammetry made perfect
    (its covariance ×1e-6, held), or None when it uses none."""
    from cloudet.registration.adjust import adjust
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import photogrammetry_observations
    from cloudet.registration.run import held_classes, load_edges, with_sticker_sigmas
    from cloudet.registration.scans import load_scans

    markers = load_markers(root)
    photo = photogrammetry_observations(root, params, markers)
    if photo is None:
        return None
    scans = load_scans(root)
    edges = load_edges(root, scans)
    use = []
    for _p, rec in (edges.records.items() if edges else []):
        ok, _why = rec.acceptance(params)
        if ok:
            r = rec.result
            info = r.with_long_sigma(params.long_sigma_mm) if params.long_sigma_mm > 0 else None
            use.append(r.to_edge(rec.source, rec.target, information=info))
    perfect = replace(photo, covariance=photo.covariance * 1e-6)
    held = tuple(held_classes(params)) + ("photogrammetry",)
    a = adjust(scans, with_sticker_sigmas(markers, params), use, centers=(edges.centers if edges else None) or None,
               variance_components=params.variance_components, fixed_variance=held, photogrammetry=perfect)
    return PoseCovariance(a.covariance, a.origin, a.scan_columns, a.transforms)


def evaluate_faces(
    root: str | Path,
    *,
    phase: str = "measure",
    params=None,
    limit_um: float = 100.0,
    corners: bool = True,
    delta_mm: float | None = None,
) -> FaceReport:
    """Every pair of faces of ``phase`` with the 1σ of their relative position
    along the normal and its breakdown (see the module docstring), from the
    project's saved registration. ``params``: RegistrationParams (default:
    the project's settings); ``delta_mm`` defaults to its ``long_sigma_mm``."""
    from cloudet.project.store import load_settings

    root = Path(root)
    params = params or load_settings(root).registration
    delta = float(params.long_sigma_mm if delta_mm is None else delta_mm)
    planes = load_face_planes(root, phase)
    pose = load_pose_covariance(root)
    notes = []
    perfect = None
    reg = json.loads((root / "registration" / "transforms.json").read_text(encoding="utf-8"))
    if params.use_photogrammetry and (reg.get("photogrammetry") or {}).get("points"):
        perfect = _perfect_photogrammetry_pose(root, params)
    obs = {p.label: PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points, delta_mm=delta,
                                     sigma_point_mm=p.sigma_point_mm) for p in planes}
    pairs = []
    for pa, pb in combinations(planes, 2):
        if pa.scan not in pose.transforms or pb.scan not in pose.transforms:
            notes.append(f"{pa.label}–{pb.label}: a scan without a registration")
            continue
        Ta = pose.transforms[pa.scan]
        pts = [("centre", pa.center)] + ([(f"corner {k + 1}", c) for k, c in enumerate(pa.corners)] if corners else [])
        best = None
        for where, x in pts:
            xw = Ta[:3, :3] @ x + Ta[:3, 3]
            g = plane_pair_gap(obs[pa.label], obs[pb.label], pose, point_a=xw)
            if best is None or g.var_mm2 > best[1].var_mm2:
                best = (where, g, xw)
        where, g, xw = best
        photo_um = None
        if perfect is not None:
            gp = plane_pair_gap(obs[pa.label], obs[pb.label], perfect, point_a=xw)
            photo_um = float(np.sqrt(max(g.var_pose_mm2 - gp.var_pose_mm2, 0.0))) * 1e3
        na = Ta[:3, :3] @ pa.normal
        cos = abs(float(na @ g.normal_b))
        pairs.append(FacePair(
            a=pa.label, b=pb.label, same_scan=pa.scan == pb.scan, gap_mm=g.gap_mm,
            angle_deg=float(np.degrees(np.arccos(min(1.0, cos)))), sigma_um=g.sigma_mm * 1e3,
            pose_um=g.sigma_pose_mm * 1e3, fit_um=g.sigma_fit_mm * 1e3, photo_um=photo_um, worst_point=where,
        ))
    return FaceReport(planes, pairs, float(limit_um), delta, phase, perfect is not None, notes)
