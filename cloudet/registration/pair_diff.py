"""The gap between two registered scans' surfaces at one place (design notes §3, §5).

For a place x clicked on the registered view of scans A and B (read only: clouds, Mark's planes,
``transforms.json``, ``covariance.npz``):

* datum P: A's Mark plane at x (within 1 mm of it and inside its extent; the one with most points),
  else a plane fitted at x on A's points the way Mark's pick does (not saved); A's points: P's
  (a Mark plane's inliers, from the source cloud by its ``_p0_indices``);
* the normal n faces the camera (+ near, − far); u is the camera's right projected on P,
  v = n × u (the screen's up): the map is seen as the 3D view was;
* bins of 5 mm in u, v over P where A has points; B's points: in those bins, within ±3 mm of P,
  their local surface within 10° of n (a wall crossing P is left out);
* h_A, h_B: per bin, the median height above P of A's and B's points (bins with fewer than 10:
  none); d = h_B − h_A where both are. P is the ruler: its position and small tilt errors enter
  h_A and h_B alike and cancel in d; A's own unevenness cancels too, leaving the surfaces' gap;
* summary: median, count, spread of d; the tilt difference (robust linear fit of d over u, v);
  the predicted 1σ of the gap at the range's centre from the two scans' relative pose covariance
  (blocks between them included), and with each scan's surface error δ (common within a
  ``block_mm`` square); the same for the tilt;
* section: one bin row (or column): the raw points of its bins and the bins' medians, the same
  points the map's values are made of (the map's colour is the gap between the two lines).

GUI-independent; ``cloudet pair-diff`` writes the map, the section and json.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.propagate import PoseCovariance, gap_pose_variance, scan_block

__all__ = ["Datum", "PairDiff", "Section", "bin_of", "find_datum", "pair_difference", "section", "words"]

BIN_MM = 5.0
BAND_MM = 3.0
MAX_ANGLE_DEG = 10.0
MIN_POINTS = 10
FEW_BINS = 20


@dataclass(frozen=True)
class Datum:
    """The datum plane P (registered frame) and A's points on it."""

    scan: str
    source: str  # "mark" (a Mark plane) or "fit" (fitted at the click, not saved)
    group: str | None
    plane_index: int | None
    normal: np.ndarray  # registered frame, as fitted (not yet facing the camera)
    center: np.ndarray
    points: np.ndarray  # A's points of P, registered frame
    mad_um: float
    status: str
    fingerprint: str

    @property
    def label(self) -> str:
        return f"{self.scan}/{self.group}/p{self.plane_index}" if self.source == "mark" else f"{self.scan} (fitted here)"


@dataclass(frozen=True)
class PairDiff:
    a: str
    b: str
    datum: Datum
    origin: np.ndarray  # P's point under the click: u = v = 0
    n: np.ndarray  # facing the camera
    u: np.ndarray
    v: np.ndarray
    bin_mm: float
    bins_i: np.ndarray  # every bin with A's points (footprint), u index
    bins_j: np.ndarray  # v index
    h_a: np.ndarray  # per footprint bin (mm; nan without enough points)
    h_b: np.ndarray
    d: np.ndarray  # h_b − h_a (mm; nan where either is missing)
    a_uvh: np.ndarray  # A's points: u, v, h (mm)
    b_uvh: np.ndarray  # B's points used
    summary: dict = field(default_factory=dict)

    @property
    def has(self) -> np.ndarray:
        return np.isfinite(self.d)


@dataclass(frozen=True)
class Section:
    along: str  # "u" (a row) or "v" (a column)
    index: int  # the row's j (or the column's i)
    a_s: np.ndarray  # raw points: position along the line (mm) and height (µm)
    a_h: np.ndarray
    b_s: np.ndarray
    b_h: np.ndarray
    bins_s: np.ndarray  # the bins' centres along the line (mm)
    h_a: np.ndarray  # the bins' medians (µm; nan where none)
    h_b: np.ndarray
    gap_um: np.ndarray  # the bins' d (µm): the map's values, the same numbers
    d_median_um: float | None


def words(d_um: float | None) -> str:
    """The sign of a gap in words: B behind A (farther from you) or in front (nearer)."""
    if d_um is None or not np.isfinite(d_um):
        return ""
    return "B behind A (farther from you)" if d_um < 0 else "B in front of A (nearer to you)"


# --------------------------------------------------------------------------- datum


def _source_path(root: Path, scan: str) -> Path:
    from cloudet.registration.scans import load_scans, resolve_cloud_path

    s = next((x for x in load_scans(root).scans if x.id == scan), None)
    if s is None:
        raise KeyError(f"{scan} is not a scan of this project")
    return resolve_cloud_path(root, s)


def _source_cloud(root: Path, scan: str) -> np.ndarray:
    from cloudet.core.plyio import read_ply_xyz

    return read_ply_xyz(_source_path(root, scan))


def _mark_planes(root: Path, scan: str) -> list[dict]:
    """A's Mark planes: the plane (exported frame), its inliers' source-cloud indices, quality."""
    from cloudet.project.group_files import scan_group_files
    from cloudet.registration.faces import _face_planes, _groups_dir
    from cloudet.registration.named_faces import plane_fingerprint

    files = {}
    found, _bad = scan_group_files(_groups_dir(root, scan, "register").parent)
    for g in found:
        files[str(g.doc.get("name", f"G{g.doc.get('group_id')}"))] = g
    out = []
    for p, _pts, known in _face_planes(root, "register", [scan]):
        g = files.get(p.group)
        ifile = None if g is None else g.inliers.get(("planes", p.plane_index))
        if not known or ifile is None:
            continue
        entry = next((x for x in (g.doc.get("fit") or {}).get("planes") or []
                      if int(x.get("plane_index", 0)) == p.plane_index), {})
        out.append({"plane": p, "indices": ifile, "mad_um": float(entry.get("mad_sigma_mm") or p.sigma_point_mm) * 1e3,
                    "status": str(entry.get("status", "")),
                    "fingerprint": plane_fingerprint(p.normal, float(entry.get("d", -(p.normal @ p.center))), p.n_points)})
    return out


def find_datum(root: str | Path, a: str, x_reg, *, transforms: dict, cloud_a: np.ndarray | None = None,
               planes: list[dict] | None = None, detection=None) -> Datum:
    """P at the registered point ``x_reg`` (§5.2). ``cloud_a``: A's source cloud (exported frame),
    read when not given; ``planes``: A's Mark planes (:func:`_mark_planes`), read when not given.
    Raises ValueError("A does not see this place") when A has no point within 3 mm of it."""
    root = Path(root)
    T = np.asarray(transforms[a], dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    x = R.T @ (np.asarray(x_reg, dtype=np.float64) - t)  # A's exported frame
    cloud_a = _source_cloud(root, a) if cloud_a is None else cloud_a
    box = np.all(np.abs(cloud_a - x) <= 300.0, axis=1)
    near_idx = np.flatnonzero(box)
    near = cloud_a[near_idx]
    if not len(near) or float(np.min(np.linalg.norm(near - x, axis=1))) > BAND_MM:
        raise ValueError("A does not see this place (no point of A within 3 mm): swap A and B to take B's surface")
    planes = _mark_planes(root, a) if planes is None else planes
    hits = []
    for m in planes:
        p = m["plane"]
        if abs(float(p.normal @ (x - p.center))) > 1.0:
            continue
        e1, e2 = p.corners[1] - p.corners[0], p.corners[3] - p.corners[0]
        q = x - p.corners[0]
        s1, s2 = float(q @ e1) / float(e1 @ e1), float(q @ e2) / float(e2 @ e2)
        if 0.0 <= s1 <= 1.0 and 0.0 <= s2 <= 1.0:
            hits.append(m)
    if hits:
        m = max(hits, key=lambda h: h["plane"].n_points)
        p = m["plane"]
        idx = np.load(m["indices"])
        pts = cloud_a[idx] @ R.T + t
        return Datum(a, "mark", p.group, p.plane_index, R @ p.normal, R @ p.center + t, pts, m["mad_um"], m["status"],
                     m["fingerprint"])
    from cloudet.fit.picking import PickParams, pick_plane_region
    from cloudet.registration.named_faces import plane_fingerprint

    det = detection or PickParams()  # the project's settings.detection when given (as Mark's pick)
    r = float(det.local_radius_mm)
    nb = np.flatnonzero(np.linalg.norm(near - x, axis=1) <= r)
    if len(nb) < 10:
        raise ValueError("A does not see this place well enough to fit a plane here")
    idx, plane = pick_plane_region(near, x, nb, det)
    pts_e = near[np.asarray(idx, dtype=np.int64)]
    h = pts_e @ plane.normal + plane.d
    mad = 1.4826 * float(np.median(np.abs(h - np.median(h)))) * 1e3
    c = pts_e.mean(axis=0)
    return Datum(a, "fit", None, None, R @ plane.normal, R @ c + t, pts_e @ R.T + t, mad, "",
                 plane_fingerprint(plane.normal, plane.d, len(pts_e)))


# --------------------------------------------------------------------------- the gap


def _axes(datum: Datum, x_reg, view_dir, view_up) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(datum.normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    vd = np.asarray(view_dir, dtype=np.float64)  # from the camera into the scene
    vd = vd / np.linalg.norm(vd)
    if n @ vd > 0:
        n = -n  # facing the camera: + is near
    up = np.asarray(view_up, dtype=np.float64)
    right = np.cross(vd, up)
    u = right - (right @ n) * n
    if np.linalg.norm(u) < 1e-9:  # looking along the plane's in-plane right: take up instead
        u = np.cross(up - (up @ n) * n, n)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    x = np.asarray(x_reg, dtype=np.float64)
    origin = x - ((x - datum.center) @ n) * n
    return origin, n, u, v


def _local_normals_ok(pts: np.ndarray, n: np.ndarray, max_angle_deg: float) -> np.ndarray:
    """Whether each point's local surface (its 10 mm voxel and neighbours, as overlap.py) faces as n."""
    from cloudet.registration.overlap import _key, _local_planes

    if not len(pts):
        return np.zeros(0, dtype=bool)
    keys, _c, normal, planar = _local_planes(pts, 10.0, 20, 0.3)
    k = _key(np.floor(pts / 10.0).astype(np.int64))
    pos = np.searchsorted(keys, k)
    return planar[pos] & (np.abs(normal[pos] @ n) >= np.cos(np.radians(max_angle_deg)))


def _bin_medians(i: np.ndarray, j: np.ndarray, h: np.ndarray, bi: np.ndarray, bj: np.ndarray,
                 min_points: int) -> np.ndarray:
    """Per bin (bi, bj): the median of h over its points (nan with fewer than min_points)."""
    out = np.full(len(bi), np.nan)
    if not len(h):
        return out
    key = i.astype(np.int64) * 2_000_003 + j
    order = np.argsort(key, kind="stable")
    ks, hs = key[order], h[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    ukeys = ks[starts]
    want = bi.astype(np.int64) * 2_000_003 + bj
    pos = np.searchsorted(ukeys, want)
    for q, (p, w) in enumerate(zip(pos, want)):
        if p < len(ukeys) and ukeys[p] == w and ends[p] - starts[p] >= min_points:
            out[q] = float(np.median(hs[starts[p]:ends[p]]))
    return out


def pair_difference(datum: Datum, cloud_b_reg: np.ndarray, x_reg, view_dir, view_up, *, b: str,
                    pose: PoseCovariance | None = None, delta_mm: float = 0.05, block_mm: float = 100.0,
                    bin_mm: float = BIN_MM, band_mm: float = BAND_MM, max_angle_deg: float = MAX_ANGLE_DEG,
                    min_points: int = MIN_POINTS) -> PairDiff:
    """The gap of B's surface from A's at the place (§3, §5.3). ``cloud_b_reg``: B's source cloud in the
    registered frame (may be the whole cloud); ``view_dir`` (camera → scene) and ``view_up``: the
    camera at the click; ``pose``: for the predicted 1σ."""
    origin, n, u, v = _axes(datum, x_reg, view_dir, view_up)

    def uvh(P):
        r = np.asarray(P, dtype=np.float64) - origin
        return np.c_[r @ u, r @ v, r @ n]

    A = uvh(datum.points)
    ia, ja = np.floor(A[:, 0] / bin_mm).astype(np.int64), np.floor(A[:, 1] / bin_mm).astype(np.int64)
    foot = np.unique(np.c_[ia, ja], axis=0)
    bi, bj = foot[:, 0], foot[:, 1]
    # B: near P (band), in the footprint, facing as n
    keep = []
    for s0 in range(0, len(cloud_b_reg), 2_000_000):
        q = np.asarray(cloud_b_reg[s0:s0 + 2_000_000], dtype=np.float64)
        keep.append(q[np.abs((q - origin) @ n) <= band_mm])
    Bp = np.concatenate(keep) if keep else np.zeros((0, 3))
    Bu = uvh(Bp)
    ib, jb = np.floor(Bu[:, 0] / bin_mm).astype(np.int64), np.floor(Bu[:, 1] / bin_mm).astype(np.int64)
    fkeys = np.sort(bi * 2_000_003 + bj)
    kb = ib * 2_000_003 + jb
    pos = np.clip(np.searchsorted(fkeys, kb), 0, max(len(fkeys) - 1, 0))
    inside = (fkeys[pos] == kb) if len(fkeys) else np.zeros(len(kb), dtype=bool)
    Bp, Bu, ib, jb = Bp[inside], Bu[inside], ib[inside], jb[inside]
    ok = _local_normals_ok(Bp, n, max_angle_deg)
    Bu, ib, jb = Bu[ok], ib[ok], jb[ok]
    h_a = _bin_medians(ia, ja, A[:, 2], bi, bj, min_points)
    h_b = _bin_medians(ib, jb, Bu[:, 2], bi, bj, min_points)
    d = h_b - h_a
    res = PairDiff(datum.scan, b, datum, origin, n, u, v, bin_mm, bi, bj, h_a, h_b, d, A, Bu)
    summary = _summary(res, pose, delta_mm, block_mm)
    return PairDiff(datum.scan, b, datum, origin, n, u, v, bin_mm, bi, bj, h_a, h_b, d, A, Bu, summary)


def _summary(r: PairDiff, pose: PoseCovariance | None, delta_mm: float, block_mm: float) -> dict:
    out: dict = {"n_footprint_bins": int(len(r.d)), "n_points_a": int(len(r.a_uvh)),
                 "n_points_b": int(len(r.b_uvh)), "datum": r.datum.label, "datum_mad_um": r.datum.mad_um,
                 "datum_status": r.datum.status, "normal": r.n.tolist()}
    out.update(gap_summary(r.d, r.bins_i, r.bins_j, r.bin_mm, r.origin, r.n, r.u, r.v, a=r.a, b=r.b, pose=pose,
                           delta_mm=delta_mm, block_mm=block_mm, n_points_b=len(r.b_uvh)))
    if "note" in out and out["note"] == "this scan does not see this face":
        out["note"] = "B does not see this face"
    if "median_um" in out:
        out["words"] = words(out["median_um"])
    return out


def gap_summary(d: np.ndarray, bins_i: np.ndarray, bins_j: np.ndarray, bin_mm: float, origin, n, u, v, *, a: str,
                b: str, pose: PoseCovariance | None, delta_mm: float, block_mm: float, n_points_b: int) -> dict:
    """The summary of one gap d = h_b − h_a over the bins (mm, nan without a value): count, median,
    spread (1.4826 MAD), the tilt difference (robust linear fit over u, v), the predicted 1σ at the
    bins' centre along n from a's and b's relative pose covariance (cross blocks included) and with
    each scan's surface error δ (common within a block_mm square); the same for the tilt."""
    origin, n, u, v = (np.asarray(x, dtype=np.float64) for x in (origin, n, u, v))
    has = np.isfinite(d)
    out: dict = {"n_bins": int(has.sum()), "few_bins": bool(has.sum() < FEW_BINS)}
    if not has.any():
        out["note"] = "this scan does not see this face" if not n_points_b else "no bin has enough points of both"
        return out
    dd = d[has]
    med = float(np.median(dd))
    out.update(median_um=med * 1e3, spread_um=1.4826 * float(np.median(np.abs(dd - med))) * 1e3)
    cu = (bins_i[has] + 0.5) * bin_mm
    cv = (bins_j[has] + 0.5) * bin_mm
    X = np.c_[np.ones(len(dd)), cu - cu.mean(), cv - cv.mean()]
    use = np.ones(len(dd), dtype=bool)
    if len(dd) >= 3 and np.linalg.matrix_rank(X) == 3:
        for _ in range(3):  # robust: bins off the fitted plane by > 3 × 1.4826 MAD are left out
            coef = np.linalg.lstsq(X[use], dd[use], rcond=None)[0]
            res = dd - X @ coef
            mad = 1.4826 * float(np.median(np.abs(res[use] - np.median(res[use]))))
            new = np.abs(res) <= max(3.0 * mad, 1e-6)
            if new.sum() < 3 or np.linalg.matrix_rank(X[new]) < 3 or (new == use).all():
                break
            use = new
        out.update(tilt_u_urad=float(coef[1]) * 1e6, tilt_v_urad=float(coef[2]) * 1e6,
                   tilt_urad=float(np.hypot(coef[1], coef[2])) * 1e6, tilt_bins=int(use.sum()))
    centre = origin + cu.mean() * u + cv.mean() * v
    out["centre"] = centre.tolist()
    if pose is not None:
        var = gap_pose_variance(centre, centre, n, pose, b, a)
        out["sigma_um"] = float(np.sqrt(var)) * 1e3
        out["sigma_delta_um"] = float(np.sqrt(var + 2 * delta_mm ** 2)) * 1e3
        if "tilt_urad" in out:
            # the fit's 3 × 3 covariance only: L (3 × N) times the bins' gap covariance, never N × N
            L = np.linalg.pinv(X[use])
            C = np.c_[cu, cv][use]
            P3 = origin + C[:, :1] * u + C[:, 1:] * v
            J = np.c_[np.cross(P3 - pose.origin, n), np.tile(n, (len(P3), 1))]  # gap per bin over the pose (6)
            Q = scan_block(pose, a, a) + scan_block(pose, b, b) - scan_block(pose, a, b) - scan_block(pose, b, a)
            LJ = L @ J
            Cg = LJ @ Q @ LJ.T
            # each scan's surface error δ, common within a block_mm square: sum L's columns per square
            cell = np.floor(C / block_mm).astype(np.int64)
            _u, ids = np.unique(cell, axis=0, return_inverse=True)
            W = np.zeros((3, len(_u)))
            np.add.at(W.T, ids.ravel(), L.T)
            Cgd = Cg + 2 * delta_mm ** 2 * (W @ W.T)
            for name, M in (("tilt_sigma_urad", Cg), ("tilt_sigma_delta_urad", Cgd)):
                out[name] = float(np.sqrt(max(np.linalg.eigvalsh(M[1:, 1:]).max(), 0.0))) * 1e6
    return out


# --------------------------------------------------------------------------- section


def section(r: PairDiff, *, row: int | None = None, col: int | None = None) -> Section:
    """The raw points of one bin row (``row``: v index j; along u) or column (``col``: u index i;
    along v) and the bins' medians: the very points the map's values are made of."""
    if (row is None) == (col is None):
        raise ValueError("give a row or a column")
    along = "u" if row is not None else "v"
    k = row if row is not None else col

    def pick(uvh):
        idx = np.floor(uvh[:, 1 if along == "u" else 0] / r.bin_mm).astype(np.int64) == k
        s = uvh[idx, 0 if along == "u" else 1]
        h = uvh[idx, 2] * 1e3
        bins = np.floor(s / r.bin_mm).astype(np.int64)
        # only the points of footprint bins (B's are; A's are by construction)
        return s, h, bins

    a_s, a_h, _ = pick(r.a_uvh)
    b_s, b_h, _ = pick(r.b_uvh)
    sel = (r.bins_j == k) if along == "u" else (r.bins_i == k)
    other = r.bins_i[sel] if along == "u" else r.bins_j[sel]
    order = np.argsort(other)
    bins_s = (other[order] + 0.5) * r.bin_mm
    h_a = r.h_a[sel][order] * 1e3
    h_b = r.h_b[sel][order] * 1e3
    gap = r.d[sel][order] * 1e3
    d = gap[np.isfinite(gap)]
    return Section(along, int(k), a_s, a_h, b_s, b_h, bins_s, h_a, h_b, gap, float(np.median(d)) if len(d) else None)


def bin_of(r: PairDiff, u_mm: float, v_mm: float) -> tuple[int, int]:
    return int(np.floor(u_mm / r.bin_mm)), int(np.floor(v_mm / r.bin_mm))


# --------------------------------------------------------------------------- pictures (CLI)


def save_pictures(r: PairDiff, sec: Section, out_dir: str | Path, *, lim_um: float = 400.0) -> list[Path]:
    """The map (u right, v up, as the view was) and the section as png (matplotlib), and json."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pair_{r.a}_{r.b}"
    s = r.summary
    head = (f"{r.b} − {r.a} (datum {r.datum.label}, mad {r.datum.mad_um:.0f} µm {r.datum.status})\n"
            + (f"median {s['median_um']:+.0f} µm: {s['words']}, {s['n_bins']} bins of {r.bin_mm:g} mm"
               if "median_um" in s else s.get("note", "")))
    # map
    fig, ax = plt.subplots(figsize=(7, 7))
    has = r.has
    if has.any():
        i, j = r.bins_i, r.bins_j
        grid = np.full((j.max() - j.min() + 1, i.max() - i.min() + 1), np.nan)
        grid[j[has] - j.min(), i[has] - i.min()] = r.d[has] * 1e3
        extent = (i.min() * r.bin_mm, (i.max() + 1) * r.bin_mm, j.min() * r.bin_mm, (j.max() + 1) * r.bin_mm)
        foot = np.full(grid.shape, np.nan)  # the datum's range (A's points): light grey under the gaps
        foot[j - j.min(), i - i.min()] = 1.0
        ax.imshow(foot, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=6, interpolation="nearest")
        im = ax.imshow(grid, origin="lower", extent=extent, cmap="RdBu_r", vmin=-lim_um, vmax=lim_um,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label("B − A (µm):  blue = B behind A (farther),  red = B in front (nearer)")
        if sec.along == "u":
            ax.axhline((sec.index + 0.5) * r.bin_mm, color="k", lw=1)
        else:
            ax.axvline((sec.index + 0.5) * r.bin_mm, color="k", lw=1)
    ax.set_aspect("equal")
    ax.set_xlabel("u (mm), right on the screen")
    ax.set_ylabel("v (mm), up on the screen")
    ax.set_title(head + "\n(grey: the datum's range without a gap: B is not seen there)", fontsize=9)
    fig.tight_layout()
    p_map = out / f"{stem}_map.png"
    fig.savefig(p_map, dpi=110)
    plt.close(fig)
    # section
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for name, (ss, hh), lines, col in ((r.a, (sec.a_s, sec.a_h), sec.h_a, "tab:blue"),
                                       (r.b, (sec.b_s, sec.b_h), sec.h_b, "tab:orange")):
        if len(ss):
            k = np.random.default_rng(0).choice(len(ss), min(len(ss), 6000), replace=False)
            ax.scatter(ss[k], hh[k], s=1.5, c=col, alpha=0.35, rasterized=True)
        ax.plot(sec.bins_s, lines, "-", color=col, lw=2, label=f"{name}: median per bin")
    ax.set_xlabel(f"{sec.along} (mm)")
    ax.set_ylabel("height above the datum (µm), up = nearer to you")
    where = f"bin row v ∈ [{sec.index * r.bin_mm:g}, {(sec.index + 1) * r.bin_mm:g}) mm" if sec.along == "u" else \
        f"bin column u ∈ [{sec.index * r.bin_mm:g}, {(sec.index + 1) * r.bin_mm:g}) mm"
    gap = (f"gap median {sec.d_median_um:+.0f} µm: {words(sec.d_median_um)}" if sec.d_median_um is not None
           else "no bin with both")
    ax.set_title(f"section: {where} — raw points of these bins and their medians; {gap}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p_sec = out / f"{stem}_section.png"
    fig.savefig(p_sec, dpi=110)
    plt.close(fig)
    p_json = out / f"{stem}.json"
    p_json.write_text(json.dumps({
        "a": r.a, "b": r.b, "summary": s, "origin": r.origin.tolist(), "n": r.n.tolist(), "u": r.u.tolist(),
        "v": r.v.tolist(), "bin_mm": r.bin_mm,
        "bins": [{"i": int(a), "j": int(b), "h_a_um": float(x) * 1e3, "h_b_um": float(y) * 1e3, "d_um": float(z) * 1e3}
                 for a, b, x, y, z in zip(r.bins_i, r.bins_j, r.h_a, r.h_b, r.d) if np.isfinite(z)],
        "section": {"along": sec.along, "index": sec.index, "d_median_um": sec.d_median_um},
    }, indent=1), encoding="utf-8")
    return [p_map, p_sec, p_json]


def pair_diff_project(root: str | Path, a: str, b: str, x_reg, view_dir, view_up, *, clouds: dict | None = None,
                      planes: dict | None = None, params=None) -> PairDiff:
    """The whole computation on a registered project (read only), as the GUI does it: P, both scans'
    source clouds (``clouds``: by scan id, exported frame; filled with those read), the gap."""
    from cloudet.project.store import load_settings
    from cloudet.registration.propagate import load_pose_covariance

    root = Path(root)
    settings = load_settings(root)
    params = params or settings.registration
    pose = load_pose_covariance(root)
    for s in (a, b):
        if s not in pose.transforms:
            raise KeyError(f"{s} is not in the registration (transforms.json)")
    clouds = {} if clouds is None else clouds
    for s in (a, b):
        if s not in clouds:
            clouds[s] = _source_cloud(root, s)
    planes = {} if planes is None else planes
    if a not in planes:
        planes[a] = _mark_planes(root, a)
    datum = find_datum(root, a, x_reg, transforms=pose.transforms, cloud_a=clouds[a], planes=planes[a],
                       detection=settings.detection)
    Tb = pose.transforms[b]
    cloud_b = clouds[b] @ Tb[:3, :3].T + Tb[:3, 3]
    return pair_difference(datum, cloud_b, x_reg, view_dir, view_up, b=b, pose=pose,
                           delta_mm=float(params.long_sigma_mm), block_mm=float(params.block_mm))
