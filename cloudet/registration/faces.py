"""Pairs of fitted faces across scans: the 1σ of their relative position along the normal.

For the detector faces (marker-handoff §6e): every plane of the Measure groups
(``measure/<scan>/groups/``, read only) is a face; for each pair (A, B) the
signed distance of a point of A to plane B along ``n_B`` and its posterior
1σ (:func:`cloudet.registration.propagate.plane_pair_gap`), evaluated at A's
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

import json
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from cloudet.core.plyio import read_ply_xyz
from cloudet.registration.propagate import PlaneObservation, PoseCovariance, load_pose_covariance, plane_pair_gap
from cloudet.project.group_files import scan_group_files, warn_unreadable

__all__ = [
    "DeltaEstimate", "FacePair", "FacePlane", "FaceReport", "delta_from_gaps", "estimate_delta", "evaluate_faces",
    "load_face_planes", "region_offsets",
]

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


def scan_groups_dir(root: Path, scan: str, phase: str) -> Path:
    from cloudet.registration.multiscan import phase_dir

    return phase_dir(root, scan, phase) / "groups"


def load_face_planes(root: str | Path, phase: str = "measure") -> list[FacePlane]:
    """Every fitted plane of the ``phase`` groups of every enabled scan (read
    only: group JSON, the group's point file and the plane's inlier indices)."""
    return [p for p, _pts, _known in face_planes(root, phase)]


def face_planes(root: str | Path, phase: str, scans_only=None) -> list[tuple[FacePlane, np.ndarray, bool]]:
    """:func:`load_face_planes` with each plane's inlier points (scan frame)
    and whether they are its inliers (False: its inlier indices are missing,
    the points are the whole group's). ``scans_only``: only these scan ids."""
    from cloudet.registration.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    out = []
    only = None if scans_only is None else set(scans_only)
    for s in scans.enabled():
        if only is not None and s.id not in only:
            continue
        gdir = scan_groups_dir(root, s.id, phase)
        found, bad = scan_group_files(gdir.parent)
        warn_unreadable(gdir.parent, bad)
        for g in found:
            doc = g.doc
            planes = (doc.get("fit") or {}).get("planes") or []
            if not planes or g.ply is None:
                continue
            pts = read_ply_xyz(g.ply)
            gidx = np.load(g.indices) if g.indices is not None else None
            for k, p in enumerate(planes):
                ifile = g.inliers.get(("planes", int(p.get("plane_index", k))))
                mask = np.isin(gidx, np.load(ifile)) if gidx is not None and ifile is not None else None
                face, inl, known = entry_face_plane(s.id, str(doc.get("name", f"G{doc.get('group_id')}")), p, pts, mask)
                out.append((face, inl, known))
    return out


def face_planes_shown(root: str | Path, phase: str, keys, thin: int = 20_000, *, read_only: bool = False
                      ) -> list[tuple[FacePlane, np.ndarray, bool, int]]:
    """The planes ``keys`` ((scan, group, plane_index)) of ``phase`` to show, each with at most about ``thin`` of
    its inlier points (scan frame; every k-th of its inlier list, read from the group's files memory-mapped, not
    the whole group), whether they are its inliers (as :func:`face_planes`) and its inlier count (the length of its
    inlier list; the group's point count when not known). For the view and the tree only: the plane's centre and
    corners are of those points, not all of them — the computations read :func:`face_planes`. ``read_only``: the
    groups' folders are read as they are (a save that stopped half way is not recovered: nothing is written)."""
    from cloudet.core.plyio import read_ply_count, read_ply_xyz_rows
    from cloudet.registration.scans import load_scans

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    want: dict = {}
    for sid, group, k in keys:
        want.setdefault(sid, {}).setdefault(str(group), set()).add(int(k))
    out = []
    for s in scans.enabled():
        if s.id not in want:
            continue
        gdir = scan_groups_dir(root, s.id, phase)
        if read_only:
            from cloudet.project.group_files import scan_groups_folder

            found, bad = scan_groups_folder(gdir)
        else:
            found, bad = scan_group_files(gdir.parent)
        warn_unreadable(gdir.parent, bad)
        for g in found:
            doc = g.doc
            name = str(doc.get("name", f"G{doc.get('group_id')}"))
            ks = want[s.id].get(name)
            planes = (doc.get("fit") or {}).get("planes") or []
            if not ks or not planes or g.ply is None:
                continue
            n_vertex = read_ply_count(g.ply)
            inv = None  # the group's row of each source index (read once per group, when a plane needs it)
            for k, p in enumerate(planes):
                kk = int(p.get("plane_index", k))
                if kk not in ks:
                    continue
                ifile = g.inliers.get(("planes", kk))
                rows, known = None, False
                if g.indices is not None and ifile is not None:
                    inl = np.load(ifile, mmap_mode="r")
                    if len(inl):
                        if inv is None:
                            gidx = np.load(g.indices)
                            inv = np.full(int(gidx.max()) + 1 if len(gidx) else 0, -1, dtype=np.int64)
                            inv[gidx[::-1]] = np.arange(len(gidx) - 1, -1, -1)  # the first row of each index
                        sel = np.asarray(inl[::max(1, -(-len(inl) // thin))], dtype=np.int64)
                        sel = sel[(sel >= 0) & (sel < len(inv))]
                        r = inv[sel]
                        r = np.unique(r[r >= 0])
                        if len(r):
                            rows, known, n_in = r, True, len(inl)
                if rows is None:  # inliers not known: the group's points (as face_planes)
                    rows, n_in = np.arange(0, n_vertex, max(1, -(-n_vertex // thin))), n_vertex
                pts = read_ply_xyz_rows(g.ply, rows)
                face, shown, _ = entry_face_plane(s.id, name, p, pts, np.ones(len(pts), dtype=bool) if known else None)
                out.append((face, shown, known, n_in))
    return out


def entry_face_plane(scan: str, group: str, p: dict, pts: np.ndarray, mask: np.ndarray | None
                     ) -> tuple[FacePlane, np.ndarray, bool]:
    """A group's plane entry ``p`` (normal, d, plane_index, n_points, mad_sigma_mm) as a :class:`FacePlane`, with
    its inlier points (``pts``, the group's points in the scan frame, where ``mask``) and whether they are its
    inliers (False: no mask, or an empty one — the points are the whole group's). Also for planes not saved yet
    (Measure's Fit before Save All, D95)."""
    n = np.asarray(p["normal"], dtype=np.float64)
    n /= np.linalg.norm(n)
    inl, known = pts, False
    if mask is not None and mask.any():
        inl, known = pts[mask], True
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
    return FacePlane(
        scan=scan, group=group, plane_index=int(p.get("plane_index", 0)),
        normal=n, center=c, corners=corners, n_points=int(p.get("n_points") or len(inl)),
        sigma_point_mm=float(p.get("mad_sigma_mm") or 0.05),
    ), inl, known


def _perfect_photogrammetry_pose(root: Path, params) -> PoseCovariance | None:
    """The pose covariance with the registration's photogrammetry made perfect
    (its covariance ×1e-6, held), or None when it uses none, by adjusting again (as the adjustment in
    use). Not used by the reports any more (they read the covariance saved with the adjustment,
    photo_share.py); kept as the independent reference the tests compare that with."""
    from cloudet.registration.run import held_classes, inputs_in_use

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
    from cloudet.project.store import load_settings

    root = Path(root)
    params = params or load_settings(root).registration
    delta = float(params.face_sigma_mm if face_sigma_mm is None else face_sigma_mm)
    planes = load_face_planes(root, phase)
    pose = load_pose_covariance(root)
    notes = []
    perfect = None
    reg = json.loads((root / "registration" / "transforms.json").read_text(encoding="utf-8"))
    if params.use_photogrammetry and (reg.get("photogrammetry") or {}).get("points"):
        from cloudet.registration.photo_share import load_perfect_photogrammetry_pose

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


# --- measuring surface error -------------------------------------------------------------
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


@dataclass(frozen=True)
class DeltaPair:
    a: str
    b: str
    gap_um: float
    v0_um: float  # sqrt of the pose + point-noise variance (no surface error)
    cos2: float


@dataclass(frozen=True)
class DeltaRegions:
    face: str
    n_regions: int
    scatter_um: float   # sqrt of Σ offset² / (K − 3)
    noise_um: float     # sqrt of the mean σ²/N_r
    delta_um: float     # sqrt(max(scatter² − noise², 0))
    single_scan: bool


@dataclass
class DeltaEstimate:
    pairs: list[DeltaPair]
    regions: list[DeltaRegions]
    multi_delta_um: float | None
    multi_sigma_um: float | None      # 1σ of the surface error estimate (from that of σ_surface²)
    single_delta_um: float | None     # pooled over the faces seen by one scan
    all_regions_delta_um: float | None  # pooled over every face (a cross-check of the two ways)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"multi_delta_um": self.multi_delta_um, "multi_sigma_um": self.multi_sigma_um,
                "single_delta_um": self.single_delta_um, "all_regions_delta_um": self.all_regions_delta_um,
                "notes": self.notes,
                "pairs": [vars(p) for p in self.pairs], "regions": [vars(r) for r in self.regions]}


def delta_from_gaps(g_mm, v0_mm2, cos2=None, *, rounds: int = 50) -> tuple[float, float]:
    """``(σ_surface², 1σ of σ_surface²)`` (mm²) from gaps ``g`` with known variances ``v0``
    besides surface error (see above). σ_surface² is held at ≥ 0."""
    g2 = np.asarray(g_mm, dtype=np.float64) ** 2
    v0 = np.asarray(v0_mm2, dtype=np.float64)
    k = np.ones_like(v0) * 2.0 if cos2 is None else 1.0 + np.asarray(cos2, dtype=np.float64)
    d2 = 0.0
    for _ in range(rounds):
        w = 1.0 / (v0 + k * d2) ** 2
        new = max(float(np.sum(w * (g2 - v0)) / np.sum(w * k)), 0.0)
        if abs(new - d2) <= 1e-12:
            d2 = new
            break
        d2 = new
    w = 1.0 / (v0 + k * d2) ** 2
    # Var(g²) = 2 (v0 + kσ_surface²)² for a Gaussian gap; with these weights the estimate's variance is 2 / (Σ w k)²·Σ w
    se = float(np.sqrt(2.0 * np.sum(w)) / np.sum(w * k))
    return d2, se


def region_offsets(points: np.ndarray, plane: FacePlane, *, grid: int = 3, min_points: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (mm, along the normal) of the regions of a ``grid`` × ``grid``
    cut of the face's inlier extent from the face's own least-squares plane,
    and each region's point count (regions with fewer than ``min_points``
    are left out)."""
    pts = np.asarray(points, dtype=np.float64)
    n, c = plane.normal, plane.center
    a1 = plane.corners[1] - plane.corners[0]
    a2 = plane.corners[3] - plane.corners[0]
    L1, L2 = float(np.linalg.norm(a1)), float(np.linalg.norm(a2))
    if L1 <= 0 or L2 <= 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    a1, a2 = a1 / L1, a2 / L2
    q = pts - plane.corners[0]
    s1, s2 = q @ a1, q @ a2
    h = (pts - c) @ n
    A = np.c_[np.ones(len(pts)), s1, s2]  # the face's own plane (offset + two tilts) about n
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)
    r = h - A @ coef
    i1 = np.clip((s1 / L1 * grid).astype(int), 0, grid - 1)
    i2 = np.clip((s2 / L2 * grid).astype(int), 0, grid - 1)
    cell = i1 * grid + i2
    off, cnt = [], []
    for k in range(grid * grid):
        m = cell == k
        if int(m.sum()) >= min_points:
            off.append(float(r[m].mean()))
            cnt.append(int(m.sum()))
    return np.asarray(off), np.asarray(cnt, dtype=int)


def _pose_without(root: Path, params, pair: frozenset) -> PoseCovariance:
    """The registration's pose covariance with the accepted edge between the two scans of ``pair``
    left out, everything else as the adjustment in use has it (its kinds of observation, its scans
    left out: :func:`cloudet.registration.run.in_use`)."""
    from cloudet.registration.run import inputs_in_use

    used, inp = inputs_in_use(root, params)
    inp.edges = [e for e in inp.edges if frozenset((e.source, e.target)) != pair]
    a = inp.adjust(used)
    return PoseCovariance(a.covariance, a.origin, a.scan_columns, a.transforms)


def _edge_pairs(root: Path, params) -> set[frozenset]:
    """The scan pairs whose ICP edge the adjustment in use used."""
    from cloudet.registration.run import edge_pairs_in_use

    return edge_pairs_in_use(root, params)


def estimate_delta(
    root: str | Path,
    *,
    phase: str = "measure",
    params=None,
    max_angle_deg: float = 1.0,
    max_gap_mm: float = 2.0,
    grid: int = 3,
    min_points: int = 50,
) -> DeltaEstimate:
    """surface error measured from the project's faces (see above): the same face in two
    scans (normals within ``max_angle_deg``, ``max_gap_mm`` apart along the
    normal, each one's centre within the other's extent), and the regions of
    faces seen by one scan. Read only.

    The faces where two scans overlap are what their ICP edge aligned, so
    the registration has already made their gaps small: each pair's gap and
    pose variance come from the adjustment without the edge between its two
    scans (redone here; a pair whose scans that would leave unlinked is left
    out, said). Normals are fitted with either sign, so a plate's two sides
    closer than ``max_gap_mm`` would pass as one face: keep it below the
    thickness of such plates."""
    from cloudet.project.store import load_settings

    root = Path(root)
    params = params or load_settings(root).registration
    faces = face_planes(root, phase)
    pose = load_pose_covariance(root)
    notes: list[str] = []
    reg = {}
    for k, (p, _pts, _known) in enumerate(faces):
        if p.scan not in pose.transforms:
            notes.append(f"{p.label}: its scan has no registration (not compared, not counted as seen by one scan)")
            continue
        T = pose.transforms[p.scan]
        reg[k] = (T[:3, :3] @ p.normal, T[:3, :3] @ p.center + T[:3, 3], p.corners @ T[:3, :3].T + T[:3, 3])

    def inside(c, corners):
        e1, e2 = corners[1] - corners[0], corners[3] - corners[0]
        q = c - corners[0]
        u, v = float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)
        return 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0

    cos_min = float(np.cos(np.radians(max_angle_deg)))
    found: list[tuple[int, int, float]] = []
    for (ia, (na, ca, ka)), (ib, (nb, cb, kb)) in combinations(reg.items(), 2):
        pa, pb = faces[ia][0], faces[ib][0]
        if pa.scan == pb.scan or abs(float(na @ nb)) < cos_min or abs(float(nb @ (ca - cb))) > max_gap_mm:
            continue
        if inside(ca, kb) and inside(cb, ka):
            found.append((ia, ib, float(na @ nb) ** 2))
    with_edge = _edge_pairs(root, params) if found else set()
    poses: dict[frozenset, PoseCovariance | None] = {}
    pairs, matched = [], set()
    for ia, ib, cos2 in found:
        pa, pb = faces[ia][0], faces[ib][0]
        key = frozenset((pa.scan, pb.scan))
        if key not in poses:
            try:
                poses[key] = _pose_without(root, params, key) if key in with_edge else pose
            except ValueError as e:
                poses[key] = None
                notes.append(f"{pa.scan}–{pb.scan}: without their edge the scans are not linked ({e}); "
                             "their faces are not compared")
        matched |= {ia, ib}  # seen by 2+ scans, compared or not
        pk = poses[key]
        if pk is None:
            continue
        oa = PlaneObservation(pa.scan, pa.normal, pa.center, n_points=pa.n_points, face_sigma_mm=0.0,
                              sigma_point_mm=pa.sigma_point_mm)
        ob = PlaneObservation(pb.scan, pb.normal, pb.center, n_points=pb.n_points, face_sigma_mm=0.0,
                              sigma_point_mm=pb.sigma_point_mm)
        g = plane_pair_gap(oa, ob, pk)
        pairs.append(DeltaPair(pa.label, pb.label, g.gap_mm * 1e3, float(np.sqrt(g.var_mm2)) * 1e3, cos2))
    multi = sigma = None
    if pairs:
        d2, se = delta_from_gaps([p.gap_um / 1e3 for p in pairs], [(p.v0_um / 1e3) ** 2 for p in pairs],
                                 [p.cos2 for p in pairs])
        multi = float(np.sqrt(d2)) * 1e3
        # Convert the variance uncertainty to a standard deviation by taking the difference of square roots.
        sigma = float(np.sqrt(d2 + se) - np.sqrt(d2)) * 1e3
        if np.median([p.v0_um for p in pairs]) > 2.0 * max(multi, 1e-9):
            notes.append("faces in 2+ scans: the pose and noise terms are more than twice the surface error; "
                         "surface error is poorly determined there (see its 1σ)")
    regions = []
    for k, (p, pts, known) in enumerate(faces):
        if not known:
            notes.append(f"{p.label}: its inlier indices are missing (the group's points would mix other "
                         "faces into the regions): not used for the regions")
            continue
        off, cnt = region_offsets(pts, p, grid=grid, min_points=min_points)
        if len(off) < 4:
            notes.append(f"{p.label}: {len(off)} regions with {min_points}+ points; 4 are needed")
            continue
        scatter2 = float(np.sum(off ** 2) / (len(off) - 3))
        noise2 = float(np.mean(p.sigma_point_mm ** 2 / cnt))
        regions.append(DeltaRegions(p.label, len(off), float(np.sqrt(scatter2)) * 1e3, float(np.sqrt(noise2)) * 1e3,
                                    float(np.sqrt(max(scatter2 - noise2, 0.0))) * 1e3,
                                    k in reg and k not in matched))

    def pooled(rr):
        dof = np.array([r.n_regions - 3 for r in rr], dtype=np.float64)
        if not len(rr) or dof.sum() <= 0:
            return None
        v = np.array([(r.scatter_um ** 2 - r.noise_um ** 2) for r in rr])
        return float(np.sqrt(max(float(np.sum(dof * v) / dof.sum()), 0.0)))

    return DeltaEstimate(pairs, regions, multi, sigma, pooled([r for r in regions if r.single_scan]),
                         pooled(regions), notes)
