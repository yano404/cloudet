"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal.

For the detector faces (marker-handoff §6e): every plane of the Measure groups
(``measure/<scan>/groups/``, read only) is a face; for each pair (A, B) the
signed distance of a point of A to plane B along ``n_B`` and its posterior
1σ (:func:`cloudet.core.pose_uncertainty.plane_pair_gap`), evaluated at A's
centre and A's four corners (the largest is reported), split into:

* **scan connection**: the registration's pose covariance with the cross
  blocks between scans (zero for two faces of one scan);
* **plane fit**: per face σ_surface² (``face_sigma_mm``: surface-correlated, not
  reduced by the number of points) + σ_point² / N;
* **photogrammetry** (when the registration uses it): the part of the scan
  connection a perfect photogrammetry would remove (the difference of the
  variances).

GUI-independent; ``cloudet evaluate-faces`` prints it. :func:`estimate_delta`
measures surface error itself from the faces (``cloudet evaluate-faces --estimate-delta``;
see the section "measuring surface error" below).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.data.registration_files import transforms_path
from cloudet.core.plane_uncertainty import delta_from_gaps, region_offsets
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.core.plyio import read_ply_xyz
from cloudet.core.pose_uncertainty import PlaneObservation, PoseCovariance, plane_pair_gap
from cloudet.data.pose_files import load_pose_covariance
from cloudet.data.formats import TRANSFORMS, load_payload

__all__ = [
    "DeltaEstimate", "FacePair", "FacePlane", "FaceReport", "delta_from_gaps", "estimate_delta", "evaluate_faces",
    "load_face_planes", "region_offsets",
]


from cloudet.measure.fitted_face_inputs import (
    FacePlane,
    entry_face_plane,
    face_planes,
    face_planes_shown,
    load_face_planes,
    scan_groups_dir,
)
from cloudet.measure.surface_error import DeltaEstimate, _edge_pairs, _pose_without, estimate_delta

DOMINANT = ("scan connection", "plane fit", "photogrammetry")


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
    face_sigma_mm: float
    phase: str
    photogrammetry: bool = False
    notes: list[str] = field(default_factory=list)

    def over_limit(self) -> list[FacePair]:
        return sorted((p for p in self.pairs if p.sigma_um > self.limit_um), key=lambda p: -p.sigma_um)

    def to_json(self) -> dict:
        return {
            "phase": self.phase, "limit_um": self.limit_um, "face_sigma_mm": self.face_sigma_mm,
            "photogrammetry": self.photogrammetry, "notes": self.notes,
            "faces": [{"label": p.label, "scan": p.scan, "n_points": p.n_points, "sigma_point_mm": p.sigma_point_mm,
                       "center": p.center.tolist(), "normal": p.normal.tolist()} for p in self.planes],
            "pairs": [{"a": p.a, "b": p.b, "same_scan": p.same_scan, "gap_mm": p.gap_mm, "angle_deg": p.angle_deg,
                       "sigma_um": p.sigma_um, "pose_um": p.pose_um, "fit_um": p.fit_um, "photo_um": p.photo_um,
                       "worst_point": p.worst_point, "dominant": p.dominant} for p in self.pairs],
        }


def _perfect_photogrammetry_pose(root: Path, params) -> PoseCovariance | None:
    """The pose covariance with the registration's photogrammetry made perfect
    (its covariance ×1e-6, held), or None when it uses none, by adjusting again (as the adjustment in
    use). Not used by the reports any more (they read the covariance saved with the adjustment,
    photo_share.py); kept as the independent reference the tests compare that with."""
    from cloudet.register.run import held_classes, inputs_in_use

    used, inp = inputs_in_use(root, params)
    if inp.photogrammetry is None:
        return None
    perfect = replace(inp.photogrammetry, covariance=inp.photogrammetry.covariance * 1e-6)
    a = inp.adjust(used, photogrammetry=perfect, fixed_variance=tuple(held_classes(used)) + ("photogrammetry",))
    return PoseCovariance(a.covariance, a.origin, a.scan_columns, a.transforms)


def evaluate_faces(
    root: str | Path,
    *,
    phase: str = "measure",
    params=None,
    limit_um: float = 100.0,
    corners: bool = True,
    face_sigma_mm: float | None = None,
) -> FaceReport:
    """Every pair of faces of ``phase`` with the 1σ of their relative position
    along the normal and its breakdown (see the module docstring), from the
    project's saved registration. ``params``: RegistrationParams (default:
    the project's settings); ``face_sigma_mm`` defaults to its ``face_sigma_mm``."""
    from cloudet.data.store import load_settings

    root = Path(root)
    params = params or load_settings(root).registration
    delta = float(params.face_sigma_mm if face_sigma_mm is None else face_sigma_mm)
    planes = load_face_planes(root, phase)
    pose = load_pose_covariance(root)
    notes = []
    perfect = None
    reg = load_payload(transforms_path(root), TRANSFORMS)
    if params.use_photogrammetry and (reg.get("photogrammetry") or {}).get("points"):
        from cloudet.register.photo_share import load_perfect_photogrammetry_pose

        perfect, why = load_perfect_photogrammetry_pose(root, reg, pose)  # saved with the adjustment
        if why:
            notes.append(f"photogrammetry share not given: {why}")
    obs = {p.label: PlaneObservation(p.scan, p.normal, p.center, n_points=p.n_points, face_sigma_mm=delta,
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
            xw = transform_point(Ta, x)
            g = plane_pair_gap(obs[pa.label], obs[pb.label], pose, point_a=xw)
            if best is None or g.var_mm2 > best[1].var_mm2:
                best = (where, g, xw)
        where, g, xw = best
        photo_um = None
        if perfect is not None:
            gp = plane_pair_gap(obs[pa.label], obs[pb.label], perfect, point_a=xw)
            photo_um = float(np.sqrt(max(g.var_pose_mm2 - gp.var_pose_mm2, 0.0))) * 1e3
        na = rotate_vector(Ta, pa.normal)
        cos = abs(float(na @ g.normal_b))
        pairs.append(FacePair(
            a=pa.label, b=pb.label, same_scan=pa.scan == pb.scan, gap_mm=g.gap_mm,
            angle_deg=float(np.degrees(np.arccos(min(1.0, cos)))), sigma_um=g.sigma_mm * 1e3,
            pose_um=g.sigma_pose_mm * 1e3, fit_um=g.sigma_fit_mm * 1e3, photo_um=photo_um, worst_point=where,
        ))
    return FaceReport(planes, pairs, float(limit_um), delta, phase, perfect is not None, notes)


#
# surface error is the error of a fitted face's position along its normal that more points
# do not reduce (surface-correlated scanner errors). It is measured two ways:
#
# * faces seen by 2+ scans: the same face fitted in each scan, after the
#   registration without the ICP edge between the two scans (that edge
#   aligned these very faces, so with it their gaps are residuals). For a pair, the gap g (A's centre to plane B along n_B) has
#   E[g²] = v0 + (1 + cos²)·σ_surface², v0 the pose and point-noise variance the
#   registration and the fits give (surface error left out). σ_surface² is the weighted moment
#   estimate Σ w (g² − v0) / Σ w (1 + cos²), w = 1 / (v0 + 2σ_surface²)², iterated;
#   its 1σ assumes independent Gaussian gaps (pairs sharing a scan are not
#   independent, so it is optimistic).
# * faces seen by one scan: the face cut into a grid of regions in its plane;
#   each region's mean offset from the whole face's fitted plane along the
#   normal. Their scatter (K − 3 degrees of freedom: the plane took 3) less
#   the point noise σ²/N_r of each region is σ_surface² at the region scale, taken as
#   the face's surface error (not divided by the number of regions: a deformation of the
#   face is not averaged away by fitting it).
