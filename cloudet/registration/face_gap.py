"""Register: how the surfaces of the shown scans lie against each other on one picked face, treating every scan alike.

For a pick on the registered view (read only: source clouds, ``transforms.json``, ``covariance.npz``):

* the scan the pick landed on gives only the seed: Mark's pick on its points around the pick
  (``pick_plane_region``, the project's ``settings.detection``; a cube read, never the whole cloud);
* every other shown scan seeing that pick is read within ±10 mm of its plane and picked as Mark does,
  from its point on the seed's pick nearest the pick; a pick within 10° is the same face
  (:func:`scan_region`);
* face F (:func:`common_face`): P the mean of the scans' own planes (each fitted to its pick, weighted
  by the bins it covers); n facing the camera, u the camera's right on P, v = n × u; the range: the
  union of the picks' 5 mm bins. It does not depend on which scan's point was picked;
* each scan's height per bin h_s: from its pick's points, or from its band points (within ±3 mm of
  P, local surface within 10° of n: :func:`band_points`) when it has no pick;
* d_s per bin = h_s − the median of the other scans' h there; its summary (:func:`compare_scans`):
  the median, bins, spread, tilt, the predicted 1σ from the poses and the error of a face over the overlap
  and how many of it; and each scan's one-to-one gaps to every other scan;
* a section (:func:`point_section`): every scan's points within ±band of a line along u or v, their
  heights, and a moving median along the line of the same points.

GUI-independent; ``cloudet face-gap`` writes json and pictures with the same functions.
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.project.rules import SAME_PLANE_DEG as SAME_FACE_DEG, SAME_PLANE_MM as SAME_FACE_MM
from cloudet.registration.propagate import PoseCovariance, scan_block
from cloudet.registration.scans import scan_cloud_path

BIN_MM = 5.0  # the bins over the face (mm)
BAND_MM = 3.0  # a scan's points within this distance of the plane
MAX_ANGLE_DEG = 10.0  # their local surface within this angle of the face's normal
MIN_POINTS = 10  # a bin's median with fewer points: none
FEW_BINS = 20  # a gap over fewer bins: "few bins"

__all__ = ["CUBE_MM", "CropCache", "Face", "Gap", "Region", "RegionRefused", "common_face", "compare_scans", "scan_heights", "scan_region", "spread_per_bin", "PointSection", "band_points", "datum_words",
           "face_gap_project", "gap_summary", "local_normals_exact",
           "line_extent", "scan_plane",
           "height_range", "moving_median", "pick_face", "shown_points", "point_section", "seen_count", "step_line", "thin", "words",
           "ZOOMS"]

CUBE_MM = 1500.0  # the cube read around a pick (a side)
MAX_CUBE_MM = 3000.0  # a face reaching the cube's faces is read again in a cube twice as large, up to this (D84)
MAX_CACHED_POINTS = 60_000_000  # all crops held together
MAX_BLOCK_CROP_POINTS = 25_000_000  # crops read from block caches (cheap to read again) held beyond those in use
EDGE_MM = 10.0  # F within this of the cube's faces: "the face goes beyond the range read"
ZOOMS = (10, 30, 100, 300, 1000)
SECTION_BAND_MM = 1.0  # the section's points: within this of its line
SMOOTH_MM = 5.0  # the section's moving median: window along the line
SHOWN_POINTS = 300_000  # the zoomed view draws at most this many points per scan
PLANE_STEPS_UM = (10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0)  # the zoomed view's planes: spacings
SCREEN_MIN = 20  # a scan with fewer display points on the face is taken not to see it (its cloud is not read)
SCREEN_MARGIN_MM = 10.0  # the range's box is widened by this for that count


def words(d_um: float | None, surface: str = "plane") -> str:
    """A gap's sign in words: behind (farther from you) or in front (nearer); on a cylinder: inside or outside."""
    if d_um is None or not np.isfinite(d_um):
        return ""
    if surface == "cylinder":
        return "inside (nearer the axis)" if d_um < 0 else "outside (farther from the axis)"
    return "behind (farther)" if d_um < 0 else "in front (nearer)"


def height_words(face) -> str:
    """What a face's heights are, in words: from its plane, or radial from its cylinder."""
    if getattr(face, "surface", "plane") == "cylinder":
        return "their radial differences from the cylinder (+ outside)"
    return "their heights from the face's plane"


# --------------------------------------------------------------------------- reading around a pick


@dataclass(frozen=True)
class Crop:
    scan: str
    centre: np.ndarray  # registered frame
    cube_mm: float
    points: np.ndarray  # float32, the cloud's own (exported) frame, relative to ``offset``
    index: np.ndarray  # their vertex numbers in the source cloud (the acquisition order)
    source: tuple = ()  # (path, mtime_ns, size) of the file read
    T: np.ndarray | None = None  # the transform the cube was placed with
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))  # mm, exported frame
    via: str = "file"  # "blocks": read from the block cache; "file": through the source cloud

    def exported(self) -> np.ndarray:
        """The points in the cloud's own frame (float64)."""
        P = self.points.astype(np.float64)
        P += self.offset
        return P

    def registered(self, T: np.ndarray) -> np.ndarray:
        P = self.exported() @ T[:3, :3].T
        P += T[:3, 3]
        return P

    def holds(self, x) -> bool:
        """Whether a pick at x keeps its face well inside: within the cube's central half."""
        return bool(np.all(np.abs(np.asarray(x, dtype=np.float64) - self.centre) <= self.cube_mm / 4.0))

    def covers(self, lo, hi) -> bool:
        """Whether the box [lo, hi] (registered frame) lies inside the cube."""
        half = self.cube_mm / 2.0
        return bool(np.all(np.asarray(lo) >= self.centre - half) and np.all(np.asarray(hi) <= self.centre + half))


def _identity(path: Path) -> tuple:
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def read_crop(path: str | Path, scan: str, T: np.ndarray, centre, cube_mm: float = CUBE_MM, *, blocks=None) -> Crop:
    """A scan's source points in the cube about ``centre`` (registered frame): from the scan's block
    cache (``blocks``: only the blocks meeting the cube) or through the whole file in chunks. Kept as
    float32 relative to the cube's centre in the cloud's frame (0.06 µm at 1 m)."""
    from cloudet.core.plyio import read_ply_xyz_in_box

    path = Path(path)
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    c = np.asarray(centre, dtype=np.float64)
    half = cube_mm / 2.0
    c_e = R.T @ (c - t)
    offset = np.round(c_e)
    r_e = half * np.sqrt(3.0)

    def inside(xyz):  # xyz in the cloud's frame (float64)
        m = np.all(np.abs(xyz - c_e) <= r_e, axis=1)  # cheap prefilter in the file's frame
        if m.any():
            q = xyz[m] @ R.T + t
            m[m] = np.all(np.abs(q - c) <= half, axis=1)
        return m

    if blocks is not None:
        ext = np.abs(R).T @ np.full(3, half)  # the turned cube's box in the cloud's frame
        rel, idx = blocks.read(c_e - ext, c_e + ext, offset)
        # the cube test in float32 about the cube's centre (it only decides in or out: 0.1 µm does not matter)
        Rt = R.T.astype(np.float32)
        d0 = (c_e - offset).astype(np.float32)
        keep = np.zeros(len(rel), dtype=bool)
        for a in range(0, len(rel), 4_000_000):
            q = (rel[a:a + 4_000_000] - d0) @ Rt
            np.abs(q, out=q)
            keep[a:a + 4_000_000] = q.max(axis=1) <= half
        pts, idx, via = rel[keep], idx[keep], "blocks"
    else:
        xyz, idx = read_ply_xyz_in_box(path, inside)
        pts, via = (xyz - offset).astype(np.float32), "file"
    idx = np.asarray(idx)
    return Crop(scan, c, float(cube_mm), pts, idx.astype(np.int32 if len(idx) and idx.max() < 2**31 else np.int64),
                _identity(path), T.copy(), offset, via)


def read_slab(path: str | Path, scan: str, T: np.ndarray, origin, n, u, v, us, vs, band_mm: float, blocks=None) -> Crop:
    """A scan's points within ±``band_mm`` of the plane (``origin``, normal ``n``) over u in ``us`` and v
    in ``vs`` (registered frame, mm): from its block cache, only the blocks the plane passes through;
    without one, through the whole file in chunks (only the slab's points are kept)."""
    from cloudet.core.plyio import read_ply_xyz_in_box

    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    origin, n, u, v = (np.asarray(a, dtype=np.float64) for a in (origin, n, u, v))
    corners = np.array([origin + a * u + b * v + h * n for a in us for b in vs for h in (-band_mm, band_mm)])
    n_e, o_e = R.T @ n, R.T @ (origin - t)
    u_e, v_e = R.T @ u, R.T @ v
    offset = np.round(o_e)
    d0 = (o_e - offset).astype(np.float32)
    A = np.c_[u_e, v_e, n_e].astype(np.float32)

    def inside(rel):  # points relative to ``offset`` in the cloud's frame (float32 is enough to decide)
        q = (np.asarray(rel, dtype=np.float32) - d0) @ A  # u, v, h
        return ((np.abs(q[:, 2]) <= band_mm) & (q[:, 0] >= us[0]) & (q[:, 0] <= us[1])
                & (q[:, 1] >= vs[0]) & (q[:, 1] <= vs[1]))

    if blocks is not None:
        ce = (corners - t) @ R  # the cloud's frame
        pos = blocks.positions(ce.min(axis=0), ce.max(axis=0))
        if len(pos):  # only the blocks the plane passes through
            half = blocks.block_mm / 2.0
            centre = np.array([blocks.corner(q) for q in pos]) + half
            pos = pos[np.abs((centre - o_e) @ n_e) <= half * np.abs(n_e).sum() + band_mm]
        rel, idx = blocks.read_positions(pos, offset)
        keep = np.zeros(len(rel), dtype=bool)
        for k in range(0, len(rel), 4_000_000):
            keep[k:k + 4_000_000] = inside(rel[k:k + 4_000_000])
        pts, idx, via = rel[keep], np.asarray(idx[keep]), "blocks"
    else:
        xyz, idx = read_ply_xyz_in_box(path, lambda xyz: inside(xyz - offset))
        pts, idx, via = (xyz - offset).astype(np.float32), np.asarray(idx), "file"
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    return Crop(scan, (lo + hi) / 2.0, float(np.max(hi - lo)), pts, idx.astype(np.int64), _identity(Path(path)),
                T.copy(), offset, via)


def read_face_slab(path: str | Path, scan: str, T: np.ndarray, face, blocks, *, band_mm: float = BAND_MM) -> Crop:
    """From a scan's block cache, only its points that may be on the face: in the blocks the face's plane
    passes through, within ±(band + 0.5 mm) of P and over the range's box (widened by a bin). What
    :func:`band_points` takes from them is what it takes from a whole crop."""
    b = face.bin_mm
    us = (face.bins_i.min() * b - b, (face.bins_i.max() + 1) * b + b)
    vs = (face.bins_j.min() * b - b, (face.bins_j.max() + 1) * b + b)
    return read_slab(path, scan, T, face.origin, face.n, face.u, face.v, us, vs, band_mm + 0.5, blocks)


PICK_SLAB_MM = 10.0  # another scan is read for its own pick within this of S's plane (over the cube's u, v)


def read_pick_slab(root: str | Path, scan: str, T: np.ndarray, face, x, *, cube_mm: float = CUBE_MM,
                   band_mm: float = PICK_SLAB_MM, use_blocks: bool = True, read_only: bool = False) -> Crop:
    """Another scan's points for its own pick of the face: within ±``band_mm`` of P over the cube's width
    about the pick (u, v), from its block cache when it has one. Not held by any cache."""
    from cloudet.registration.block_cache import load_blocks

    path = scan_cloud_path(Path(root), scan)
    blocks = load_blocks(root, scan, path, write_memo=not read_only) if use_blocks else None
    r = np.asarray(x, dtype=np.float64) - face.origin
    cu, cv, half = float(r @ face.u), float(r @ face.v), cube_mm / 2.0
    return read_slab(path, scan, T, face.origin, face.n, face.u, face.v, (cu - half, cu + half), (cv - half, cv + half),
                     band_mm, blocks)


class CropCache:
    """Crops of the scans' source clouds around picks. A crop is reused only when it was read from the
    same file (path, mtime, size) with the same transform, and its cube holds what is asked: a pick's
    central half (S) or a face's whole box (another scan). The crops the current computation uses
    (since :meth:`begin`) are never dropped; others go oldest first when all together hold more than
    ``max_points``. Not thread-safe: one reader (the window's one worker) at a time."""

    def __init__(self, max_points: int = MAX_CACHED_POINTS, *, use_blocks: bool = True, read_only: bool = False,
                 max_block_points: int = MAX_BLOCK_CROP_POINTS):
        self.max_points = int(max_points)
        self.max_block_points = int(max_block_points)
        self.use_blocks = bool(use_blocks)  # read through each scan's block cache when it has a valid one
        self.read_only = bool(read_only)  # write nothing (not even a cloud's hash memo) while reading
        self._crops: OrderedDict = OrderedDict()
        self._in_use: set = set()

    def begin(self) -> None:
        """A new computation: nothing is in use yet."""
        self._in_use = set()

    def get(self, root: str | Path, scan: str, T: np.ndarray, x=None, cube_mm: float = CUBE_MM, *, need=None) -> Crop:
        """The crop of ``scan`` holding a pick at ``x`` (central half) or the box ``need`` = (lo, hi)."""

        path = scan_cloud_path(Path(root), scan)
        ident = _identity(path)
        T = np.asarray(T, dtype=np.float64)
        for key, c in self._crops.items():
            if (c.scan == scan and c.source == ident and c.T is not None and np.allclose(c.T, T, atol=1e-12, rtol=0)
                    and (c.covers(*need) if need is not None else (c.cube_mm >= cube_mm and c.holds(x)))):
                self._crops.move_to_end(key)
                self._in_use.add(key)
                return c
        from cloudet.registration.block_cache import load_blocks

        blocks = load_blocks(root, scan, path, write_memo=not self.read_only) if self.use_blocks else None
        if need is not None:  # the box (with blocks: only it, they are cheap to read again; else a cube to reuse)
            lo, hi = (np.asarray(v, dtype=np.float64) for v in need)
            span = float(np.max(hi - lo)) + 10.0
            centre, size = (lo + hi) / 2.0, (span if blocks is not None else max(cube_mm, span))
        else:
            centre, size = np.asarray(x, dtype=np.float64), cube_mm
        crop = read_crop(path, scan, T, centre, size, blocks=blocks)
        key = (scan, ident, tuple(np.round(crop.centre, 3)), size, T.tobytes())
        self._crops[key] = crop
        self._in_use.add(key)
        self._evict()
        return crop

    def _evict(self) -> None:
        """Oldest first, never one in use: crops read from block caches beyond ``max_block_points`` (they
        are cheap to read again, and held memory is taken from the system's file cache), then any beyond
        ``max_points``."""
        def total(via=None):
            return sum(len(c.points) for c in self._crops.values() if via is None or c.via == via)

        for old in [k for k, c in self._crops.items() if k not in self._in_use and c.via == "blocks"]:
            if total("blocks") <= self.max_block_points:
                break
            del self._crops[old]
        for old in [k for k in self._crops if k not in self._in_use]:
            if total() <= self.max_points:
                break
            del self._crops[old]

    def get_face(self, root: str | Path, scan: str, T: np.ndarray, face, cube_mm: float = CUBE_MM) -> Crop:
        """Another scan's points for a face: from its block cache, the face's slab only (read each
        time: cheap, and not held); without one, the crop holding the face's whole box (:meth:`get`)."""
        from cloudet.registration.block_cache import load_blocks

        path = scan_cloud_path(Path(root), scan)
        blocks = load_blocks(root, scan, path, write_memo=not self.read_only) if self.use_blocks else None
        if blocks is None:
            return self.get(root, scan, T, cube_mm=cube_mm, need=face.box())
        return read_face_slab(path, scan, T, face, blocks)

    def sizes(self) -> dict:
        return {f"{c.scan}@{np.round(c.centre).astype(int).tolist()}": int(len(c.points)) for c in self._crops.values()}

    def points(self) -> int:
        return int(sum(len(c.points) for c in self._crops.values()))

    def nbytes(self) -> int:
        return int(sum(c.points.nbytes + c.index.nbytes for c in self._crops.values()))

    def clear(self) -> None:
        self._crops.clear()
        self._in_use = set()


# --------------------------------------------------------------------------- the gap of one scan


def _combination(pose: PoseCovariance, coeffs: dict) -> np.ndarray:
    """The 6 × 6 pose covariance of Σ c_s · (scan s's twist): Σ_s Σ_t c_s c_t C[s, t] (cross blocks included)."""
    Q = np.zeros((6, 6))
    for s, cs in coeffs.items():
        for t, ct in coeffs.items():
            if cs and ct:
                Q += cs * ct * scan_block(pose, s, t, include_cross=True)
    return Q


def gap_summary(d: np.ndarray, bins_i: np.ndarray, bins_j: np.ndarray, bin_mm: float, origin, n, u, v, *, a: str,
                b: str, pose: PoseCovariance | None, face_gap_surface_sigma_mm: float, face_gap_block_mm: float, n_points_b: int,
                coeffs: dict | None = None) -> dict:
    """The summary of one gap d over the bins (mm, nan without a value): count, median, spread (1.4826
    MAD), the tilt difference (robust linear fit over u, v), the predicted 1σ at the bins' centre along
    n from the pose covariance of the scans d combines (cross blocks included) and with each scan's
    surface error (common within a square of side face_gap_block_mm); the same for the tilt. d combines the scans'
    heights as ``coeffs`` ({scan: c}, d = Σ c_s h_s); default d = h_b − h_a."""
    coeffs = {b: 1.0, a: -1.0} if coeffs is None else dict(coeffs)
    c2 = float(sum(c * c for c in coeffs.values()))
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
        jc = np.r_[np.cross(centre - pose.origin, n), n]
        Q = _combination(pose, coeffs)
        var = max(float(jc @ Q @ jc), 0.0)
        out["sigma_um"] = float(np.sqrt(var)) * 1e3
        out["sigma_with_surface_um"] = float(np.sqrt(var + c2 * face_gap_surface_sigma_mm ** 2)) * 1e3
        if "tilt_urad" in out:
            # the fit's 3 × 3 covariance only: L (3 × N) times the bins' gap covariance, never N × N
            L = np.linalg.pinv(X[use])
            C = np.c_[cu, cv][use]
            P3 = origin + C[:, :1] * u + C[:, 1:] * v
            J = np.c_[np.cross(P3 - pose.origin, n), np.tile(n, (len(P3), 1))]  # gap per bin over the pose (6)
            LJ = L @ J
            Cg = LJ @ Q @ LJ.T
            # each scan's surface error, common within a square of side face_gap_block_mm: sum L's columns per square
            cell = np.floor(C / face_gap_block_mm).astype(np.int64)
            _u, ids = np.unique(cell, axis=0, return_inverse=True)
            W = np.zeros((3, len(_u)))
            np.add.at(W.T, ids.ravel(), L.T)
            Cgd = Cg + c2 * face_gap_surface_sigma_mm ** 2 * (W @ W.T)
            for name, M in (("tilt_sigma_urad", Cg), ("tilt_sigma_with_surface_urad", Cgd)):
                out[name] = float(np.sqrt(max(np.linalg.eigvalsh(M[1:, 1:]).max(), 0.0))) * 1e6
    return out


def local_normals_exact(pts: np.ndarray, n: np.ndarray, max_angle_deg: float) -> np.ndarray:
    """Whether each point's local surface (its 10 mm voxel and neighbours, as overlap.py) faces as n."""
    from cloudet.registration.overlap import local_planes, voxel_key

    if not len(pts):
        return np.zeros(0, dtype=bool)
    keys, _c, normal, planar = local_planes(pts, 10.0, 20, 0.3)
    k = voxel_key(np.floor(pts / 10.0).astype(np.int64))
    pos = np.searchsorted(keys, k)
    return planar[pos] & (np.abs(normal[pos] @ n) >= np.cos(np.radians(max_angle_deg)))


# --------------------------------------------------------------------------- the same sums, on a dense grid
# (a face is a small box of bins and voxels: indexing it beats sorting millions of keys; the normals are
# those of local_normals_exact, which they fall back to when the box is large)

_DENSE_MAX = 40_000_000


def _local_normals_ok_dense(pts: np.ndarray, n: np.ndarray, max_angle_deg: float, *, local_mm: float = 10.0,
                            min_points: int = 20, max_rms_mm: float = 0.3) -> np.ndarray:
    """:func:`local_normals_exact` (overlap's local planes: per 10 mm voxel the plane of it and its
    26 neighbours, planar when ≥ 20 points and rms ≤ 0.3 mm) with the voxels indexed in their box."""
    if not len(pts):
        return np.zeros(0, dtype=bool)
    ijk = np.floor(pts / local_mm).astype(np.int64)
    lo = ijk.min(axis=0) - 1
    ijk -= lo
    dims = ijk.max(axis=0) + 2
    size = int(np.prod(dims))
    if size > _DENSE_MAX:
        return local_normals_exact(pts, n, max_angle_deg)
    flat = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    n0 = np.bincount(flat, minlength=size).astype(np.float64)
    occ = np.flatnonzero(n0)
    s1 = [np.bincount(flat, pts[:, k], minlength=size) for k in range(3)]
    s2 = {(a, b): np.bincount(flat, pts[:, a] * pts[:, b], minlength=size) for a in range(3) for b in range(a, 3)}
    V = len(occ)
    N0, S1, S2 = np.zeros(V), np.zeros((V, 3)), np.zeros((V, 3, 3))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                q = occ + (di * dims[1] + dj) * dims[2] + dk  # the padding keeps it inside
                N0 += n0[q]
                for k in range(3):
                    S1[:, k] += s1[k][q]
                for (a, b), arr in s2.items():
                    S2[:, a, b] += arr[q]
    for a in range(3):
        for b in range(a + 1, 3):
            S2[:, b, a] = S2[:, a, b]
    c = S1 / N0[:, None]
    cov = S2 / N0[:, None, None] - c[:, :, None] * c[:, None, :]
    w, vec = np.linalg.eigh(cov)
    planar = (N0 >= min_points) & (np.sqrt(np.clip(w[:, 0], 0, None)) <= max_rms_mm)
    ok_vox = planar & (np.abs(vec[:, :, 0] @ n) >= np.cos(np.radians(max_angle_deg)))
    lookup = np.zeros(size, dtype=bool)
    lookup[occ] = ok_vox
    return lookup[flat]


def _range_grid(face) -> tuple[np.ndarray, int, int]:
    """The range as a dense grid: (grid[i − i0, j − j0] = position of the bin in face.bins, else −1; i0; j0)."""
    i0, j0 = int(face.bins_i.min()), int(face.bins_j.min())
    grid = np.full((int(face.bins_i.max()) - i0 + 1, int(face.bins_j.max()) - j0 + 1), -1, dtype=np.int64)
    grid[face.bins_i - i0, face.bins_j - j0] = np.arange(len(face.bins_i))
    return grid, i0, j0


def _bin_medians_dense(pos: np.ndarray, h: np.ndarray, n_bins: int, min_points: int) -> np.ndarray:
    """Per bin (``pos``: each point's bin, 0 … n_bins − 1): the median of h over its points (nan with fewer
    than ``min_points``), sorted by a radix sort when the bins fit 16 bits."""
    out = np.full(n_bins, np.nan)
    if not len(h):
        return out
    order = np.argsort(pos.astype(np.uint16) if n_bins < 65536 else pos, kind="stable")
    counts = np.bincount(pos, minlength=n_bins)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    hs = h[order]
    for q in np.flatnonzero(counts >= min_points):
        out[q] = float(np.median(hs[starts[q]:starts[q] + counts[q]]))
    return out


# --------------------------------------------------------------------------- the face


@dataclass(frozen=True)
class Face:
    """S's pick: F, P and the bins (registered frame)."""

    scan: str
    seed: np.ndarray  # the pick's start: S's source point nearest the chosen candidate
    origin: np.ndarray  # u = v = 0: the seed's foot on P
    n: np.ndarray  # facing the camera at the pick
    u: np.ndarray
    v: np.ndarray
    bin_mm: float
    n_points: int  # F's points
    mad_um: float  # F's spread about P (1.4826 MAD)
    beyond: bool  # F reaches the cube's faces: only a part of it was read
    bins_i: np.ndarray  # the range (u index)
    bins_j: np.ndarray  # (v index)
    h: np.ndarray  # h_S per range bin (mm; nan without a value)
    uvh: np.ndarray  # F's points: u, v, h (mm)
    index: np.ndarray  # F's vertex numbers in S's source cloud
    camera: tuple = ()  # (view_dir, view_up) at the pick
    datum: tuple = ()  # the scans whose planes P is the mean of (v2.3 D); () = S's own plane (Mark's pick)
    datum_weights: tuple = ()  # their weights (fractions, the same order): the share of the range bins each covers
    # the range as the union of every seeing scan's own pick (v2.5, plan B): {scan: Region} of the scans other
    # than S whose pick was taken as this face, and {scan: bool per range bin} which bins each pick covers
    # (S's included); {} for S's pick alone. ``base``: S's pick alone (its range), the union rebuilt from it.
    regions: dict = field(default_factory=dict)
    owners: dict = field(default_factory=dict)
    refused: dict = field(default_factory=dict)  # {scan: why its pick was not taken as this face}
    # {scan: (its pick's plane against P: the turn about u, about v, in mrad)} (v2.6); the weighted mean is 0
    plane_tilts: dict = field(default_factory=dict)
    base: "Face | None" = None
    cube_mm: float = 1500.0  # the cube the seed scan's pick was read in (a face reused is read in the same; review 5)
    # what P is (newgui_6): "plane" (every face of the old window) or "cylinder" (a cylinder unrolled: u along its
    # circumference, v along its axis, h the radial difference, + outside; the new window's R3)
    surface: str = "plane"
    radius_mm: float = 0.0

    def bin_of(self, u_mm: float, v_mm: float) -> tuple[int, int]:
        return int(np.floor(u_mm / self.bin_mm)), int(np.floor(v_mm / self.bin_mm))

    def to_world(self, u_mm, v_mm, h_mm=0.0) -> np.ndarray:
        u_mm, v_mm, h_mm = np.broadcast_arrays(np.asarray(u_mm, float), np.asarray(v_mm, float), np.asarray(h_mm, float))
        return self.origin + u_mm[..., None] * self.u + v_mm[..., None] * self.v + h_mm[..., None] * self.n

    def box(self, band_mm: float = BAND_MM) -> tuple[np.ndarray, np.ndarray]:
        """The registered box holding every range bin within ±band of P."""
        b = self.bin_mm
        us = (self.bins_i.min() * b, (self.bins_i.max() + 1) * b)
        vs = (self.bins_j.min() * b, (self.bins_j.max() + 1) * b)
        P = np.array([self.to_world(u, v, h) for u in us for v in vs for h in (-band_mm, band_mm)])
        return P.min(axis=0), P.max(axis=0)

    def holds(self, x, tol_mm: float = 3.0) -> bool:
        """Whether x lies on F: within tol of P, in a range bin."""
        r = np.asarray(x, dtype=np.float64) - self.origin
        if abs(float(r @ self.n)) > tol_mm:
            return False
        i, j = self.bin_of(float(r @ self.u), float(r @ self.v))
        return bool(np.any((self.bins_i == i) & (self.bins_j == j)))


def _axes(normal, seed, view_dir, view_up):
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    vd = np.asarray(view_dir, dtype=np.float64)
    vd = vd / np.linalg.norm(vd)
    if n @ vd > 0:
        n = -n  # facing the camera: + is near
    up = np.asarray(view_up, dtype=np.float64)
    right = np.cross(vd, up)
    u = right - (right @ n) * n
    if np.linalg.norm(u) < 1e-9:
        u = np.cross(up - (up @ n) * n, n)
    u = u / np.linalg.norm(u)
    return n, u, np.cross(n, u)


def pick_face(points_reg: np.ndarray, index: np.ndarray, x, view_dir, view_up, detection, *, scan: str,
              crop_centre=None, cube_mm: float = CUBE_MM, bin_mm: float = BIN_MM,
              min_points: int = MIN_POINTS) -> Face:
    """Mark's pick on S's points (registered frame; ``index``: their vertex numbers) at x, then the
    range and h_S (§3). Raises ValueError("could not extract a face") when the pick is too small."""
    from cloudet.fit.picking import pick_plane_region
    from cloudet.core.plane import mad_sigma

    P = np.asarray(points_reg, dtype=np.float64)
    if not len(P):
        raise ValueError("no point of this scan here")
    x = np.asarray(x, dtype=np.float64)

    def d2(c):  # squared distances to c, without an (N, 3) temporary
        out = P @ (-2.0 * c)
        out += np.einsum("ij,ij->i", P, P)
        out += float(c @ c)
        return out

    sq = d2(x)
    k = int(np.argmin(sq))
    seed = P[k]
    det = detection
    nb = np.flatnonzero(d2(seed) <= float(det.local_radius_mm) ** 2)
    if len(nb) < int(det.min_neighbor_points):
        raise ValueError(f"could not extract a face ({len(nb)} points near the pick, fewer than "
                         f"{int(det.min_neighbor_points)})")
    try:
        idx, plane = pick_plane_region(P, seed, nb, det)
    except (ValueError, RuntimeError) as e:
        raise ValueError(f"could not extract a face ({e})") from e
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) < int(det.min_neighbor_points):
        raise ValueError(f"could not extract a face ({len(idx)} points)")
    F = P[idx]
    n0 = np.asarray(plane.normal, dtype=np.float64)
    n0 = n0 / np.linalg.norm(n0)
    origin = seed - (float(seed @ n0) + float(plane.d) / float(np.linalg.norm(plane.normal))) * n0  # the seed's foot on P
    n, u, v = _axes(n0, seed, view_dir, view_up)
    r = F - origin
    uvh = np.c_[r @ u, r @ v, r @ n]
    i, j = np.floor(uvh[:, 0] / bin_mm).astype(np.int64), np.floor(uvh[:, 1] / bin_mm).astype(np.int64)
    off = 1 << 20  # the range: the distinct (i, j), by one int64 key (np.unique(axis=0) sorts rows: seconds)
    keys, pos = np.unique((i + off) << 32 | (j + off), return_inverse=True)
    foot = np.c_[(keys >> 32) - off, (keys & 0xFFFFFFFF) - off]
    h = _bin_medians_dense(pos.ravel(), uvh[:, 2], len(keys), min_points)
    beyond = False
    if crop_centre is not None:
        beyond = bool(np.any(np.abs(F - np.asarray(crop_centre, dtype=np.float64)) >= cube_mm / 2.0 - EDGE_MM))
    return Face(scan, seed, origin, n, u, v, float(bin_mm), int(len(F)), float(mad_sigma(uvh[:, 2])) * 1e3, beyond,
                foot[:, 0], foot[:, 1], h, uvh, np.asarray(index)[idx], (np.asarray(view_dir, float), np.asarray(view_up, float)))


# --------------------------------------------------------------------------- every seeing scan's pick (v2.5, plan B)



@dataclass(frozen=True)
class Region:
    """Another scan's own pick of the face (Mark's pick on its points), in the face's u, v, h."""

    scan: str
    uvh: np.ndarray  # the pick's points: u, v, h above P (mm)
    index: np.ndarray  # their vertex numbers in the scan's source cloud
    mad_um: float  # their spread about the scan's own plane (1.4826 MAD)
    angle_deg: float  # its plane's normal from n
    seed_h_mm: float  # its seed's height above P


class RegionRefused(ValueError):
    """Another scan's pick that is not taken as the face (the reason, for the legend and the status)."""


def scan_region(face: Face, points_reg: np.ndarray, index: np.ndarray, x, detection, *, scan: str,
                same_mm: float = SAME_FACE_MM, same_deg: float = SAME_FACE_DEG) -> Region:
    """Mark's pick on another scan's points (registered) from a seed on the face as gathered so far
    (``face``: the seed scan's pick, or the common face of the picks taken so far): of its points in the
    bins of that range and within ``same_mm`` of its P, the one nearest the pick x. Taken as the face when
    the pick's plane lies within ``same_deg`` of n; otherwise (no such seed, the pick fails)
    :class:`RegionRefused` with the reason. The pick's u, v, h are ``face``'s."""
    from cloudet.core.plane import mad_sigma
    from cloudet.fit.picking import pick_plane_region

    P = np.asarray(points_reg, dtype=np.float64)
    if not len(P):
        raise RegionRefused("no point of it here")
    x = np.asarray(x, dtype=np.float64)
    r = P - face.origin
    h = r @ face.n
    on = np.abs(h) <= same_mm
    on[on] = _positions(face, np.c_[r[on] @ face.u, r[on] @ face.v]) >= 0
    if not on.any():
        who = ", ".join([face.scan, *face.regions]) if face.regions else face.scan
        raise RegionRefused(f"none of its points lies on the picks of {who} (in their range, within {same_mm:g} mm "
                            "of P)")
    cand = np.flatnonzero(on)
    k = int(cand[np.argmin(np.einsum("ij,ij->i", P[cand] - x, P[cand] - x))])
    seed = P[k]
    seed_h = float(h[k])
    reach = float(detection.local_radius_mm)
    d2 = P @ (-2.0 * seed)
    d2 += np.einsum("ij,ij->i", P, P)
    d2 += float(seed @ seed)
    nb = np.flatnonzero(d2 <= reach ** 2)
    if len(nb) < int(detection.min_neighbor_points):
        raise RegionRefused(f"too few points at the pick ({len(nb)}, fewer than {int(detection.min_neighbor_points)})")
    try:
        idx, plane = pick_plane_region(P, seed, nb, detection)
    except (ValueError, RuntimeError) as e:
        raise RegionRefused(f"the pick failed ({e})") from e
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) < int(detection.min_neighbor_points):
        raise RegionRefused(f"the pick took too few points ({len(idx)})")
    nrm = np.asarray(plane.normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    angle = float(np.degrees(np.arccos(min(1.0, abs(float(nrm @ face.n))))))
    if angle > same_deg:
        raise RegionRefused(f"its plane is {angle:.1f}° from the face's (over {same_deg:g}°): another surface")
    r = P[idx] - face.origin
    uvh = np.c_[r @ face.u, r @ face.v, r @ face.n]
    mad = float(mad_sigma(plane.signed_distances(P[idx]))) * 1e3
    return Region(scan, uvh, np.asarray(index)[idx], mad, angle, seed_h)


def _reframe(uvh: np.ndarray, src: Face, dst: Face) -> np.ndarray:
    """Points given in ``src``'s u, v, h, in ``dst``'s."""
    uvh = np.asarray(uvh, dtype=np.float64)
    r = src.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2]) - dst.origin
    return np.c_[r @ dst.u, r @ dst.v, r @ dst.n]


def _in_frame(region: Region, src: Face, dst: Face) -> Region:
    return Region(region.scan, _reframe(region.uvh, src, dst), region.index, region.mad_um, region.angle_deg,
                  region.seed_h_mm)


def _bin_keys(uvh: np.ndarray, bin_mm: float) -> np.ndarray:
    off = 1 << 20  # one int64 key per (i, j) (np.unique(axis=0) sorts rows: seconds)
    i, j = np.floor(uvh[:, 0] / bin_mm).astype(np.int64), np.floor(uvh[:, 1] / bin_mm).astype(np.int64)
    return (i + off) << 32 | (j + off)


def region_size(face: Face, scan: str, n_points: int, mad_um: float) -> dict:
    """A pick's size in the range (its bins, points) and its spread about its own plane."""
    m = face.owners.get(scan)
    return {"bins": int(np.count_nonzero(m)) if m is not None else int(len(face.bins_i)), "points": int(n_points),
            "mad_um": float(mad_um)}


def _positions(face: Face, uvh: np.ndarray) -> np.ndarray:
    """Each point's bin (its position in face.bins), −1 outside the range."""
    grid, i0, j0 = _range_grid(face)
    i = np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64) - i0
    j = np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64) - j0
    ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    pos = np.full(len(i), -1, dtype=np.int64)
    pos[ok] = grid[i[ok], j[ok]]
    return pos


# --------------------------------------------------------------------------- every scan alike (v2.6)


def common_face(base: Face, regions: dict, refused: dict | None = None, *, view_dir=None, view_up=None,
                min_points: int = MIN_POINTS) -> Face:
    """The face as every seeing scan alike sees it (v2.6): the picks of all of them (``base``: the pick
    of the scan the pick landed on, only the seed; ``regions``: the others' picks, in base's u, v, h).
    P: the mean of the scans' own planes, each fitted to its pick (:func:`scan_plane`) and weighted by
    the 5 mm bins its pick covers; n facing the camera, u the camera's right on P, v = n × u; the origin:
    the foot on P of the centroid of all the picks' points; the range: the union of the picks' bins.
    None of it depends on which scan's point was picked (only on the picks, the camera and P).
    ``h`` is the median of the scans' heights per bin (set by :func:`compare_scans`)."""
    b = base.bin_mm
    picks = {base.scan: base.uvh, **{sid: r.uvh for sid, r in regions.items()}}
    planes, bins = {}, {}
    for sid, uvh in picks.items():
        fit = scan_plane(uvh)
        if fit is not None:
            planes[sid], bins[sid] = fit, int(len(np.unique(_bin_keys(uvh, b))))
    if not planes:  # no pick large enough for a plane of its own: the seed's pick's plane
        planes[base.scan], bins[base.scan] = (np.array([0.0, 0.0, 1.0]), 0.0), 1
    total = float(sum(bins.values()))
    w = {sid: bins[sid] / total for sid in planes}
    allp = np.concatenate(list(picks.values()))
    c_u, c_v = float(allp[:, 0].mean()), float(allp[:, 1].mean())
    n_l = np.sum([w[sid] * nrm for sid, (nrm, _) in planes.items()], axis=0)
    n_l /= np.linalg.norm(n_l)
    h_c = float(sum(w[sid] * (h0 - (nrm[0] * c_u + nrm[1] * c_v) / nrm[2]) for sid, (nrm, h0) in planes.items()))
    axes = np.vstack([base.u, base.v, base.n])  # base's u, v, h → world
    n_w = n_l @ axes
    centroid = base.to_world(c_u, c_v, float(allp[:, 2].mean()))
    on_p = base.to_world(c_u, c_v, h_c)  # a point on P
    vd, up = (base.camera if base.camera else (None, None)) if view_dir is None else (view_dir, view_up)
    if vd is None:
        vd, up = -base.n, base.v
    n, u, v = _axes(n_w, None, vd, up)
    origin = centroid - float((centroid - on_p) @ n) * n
    tilts = {}
    for sid, (nrm, _h0) in planes.items():  # each scan's plane against P: a slope dh/dv is a turn about u
        nw = nrm @ axes
        nw = nw if nw @ n > 0 else -nw
        tilts[sid] = (float(-(nw @ v) / (nw @ n)) * 1e3, float(-(nw @ u) / (nw @ n)) * 1e3)

    def moved(uvh):
        r = base.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2]) - origin
        return np.c_[r @ u, r @ v, r @ n]

    picks = {sid: moved(uvh) for sid, uvh in picks.items()}
    new_regions = {sid: Region(r.scan, picks[sid], r.index, r.mad_um, r.angle_deg, r.seed_h_mm)
                   for sid, r in regions.items()}
    off = 1 << 20
    own = {sid: _bin_keys(uvh, b) for sid, uvh in picks.items()}
    keys = np.unique(np.concatenate(list(own.values())))
    owners = {}
    for sid, k in own.items():
        owners[sid] = np.zeros(len(keys), dtype=bool)
        owners[sid][np.searchsorted(keys, k)] = True
    root = base.base if base.base is not None else base
    return Face(root.scan, root.seed, origin, n, u, v, b, root.n_points, root.mad_um, root.beyond,
                (keys >> 32) - off, (keys & 0xFFFFFFFF) - off, np.full(len(keys), np.nan), picks[base.scan], root.index,
                (np.asarray(vd, float), np.asarray(up, float)), tuple(planes), tuple(w[sid] for sid in planes),
                regions=new_regions, owners=owners, refused=dict(refused or {}), base=root, plane_tilts=tilts,
                cube_mm=root.cube_mm)


def scan_heights(face: Face, uvh: np.ndarray, min_points: int = MIN_POINTS) -> np.ndarray:
    """A scan's height per range bin: the median of its points' h (nan with fewer than ``min_points``)."""
    pos = _positions(face, uvh)
    keep = pos >= 0
    return _bin_medians_dense(pos[keep], uvh[keep, 2], len(face.bins_i), min_points)


def compare_scans(face: Face, seen: dict, *, pose=None, face_gap_surface_sigma_mm: float = 0.05, face_gap_block_mm: float = 100.0):
    """Every scan against the others (v2.6). ``seen``: {scan: (its points on the face (u, v, h), their
    vertex numbers, "pick" | "band", its pick's mad µm or None)}. Per scan s: h_s per bin; d_s(bin) =
    h_s − the median of the other scans' h in that bin (where at least one other has one); its summary
    (:func:`gap_summary`: the median of d_s, its bins, spread, tilt; the predicted 1σ from the pose
    covariance of s and the others as d_s combines them, including surface error; and |median| / that 1σ), and the
    one-to-one gaps to each other scan (``summary["pairs"]``: h_s − h_t in their common bins).
    Returns (the face with h the median of every scan's h per bin, {scan: Gap})."""
    from dataclasses import replace as _replace

    H = {sid: scan_heights(face, uvh) for sid, (uvh, _idx, _k, _m) in seen.items()}
    order = list(H)
    M = np.vstack([H[s] for s in order]) if order else np.zeros((0, len(face.bins_i)))
    valid = np.isfinite(M)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        consensus = np.nanmedian(np.where(valid, M, np.nan), axis=0) if len(order) else np.full(len(face.bins_i), np.nan)
    geo = (face.bins_i, face.bins_j, face.bin_mm, face.origin, face.n, face.u, face.v)
    out = {}
    for k, s in enumerate(order):
        others = [j for j in range(len(order)) if j != k]
        d = np.full(len(face.bins_i), np.nan)
        coeffs = {s: 1.0}
        if others:
            sub = np.where(valid[others], M[others], np.nan)
            m_bin = valid[others].sum(axis=0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
                med = np.nanmedian(sub, axis=0)
            has = valid[k] & (m_bin > 0)
            d[has] = H[s][has] - med[has]
            if has.any():  # d_s as a combination of the scans' heights (the median taken as the mean)
                for j in others:
                    coeffs[order[j]] = -float(np.mean(valid[j, has] / m_bin[has]))
        uvh, idx, kind, mad = seen[s]
        summ = gap_summary(d, *geo, a=s, b=s, pose=pose, face_gap_surface_sigma_mm=face_gap_surface_sigma_mm, face_gap_block_mm=face_gap_block_mm, n_points_b=len(uvh),
                           coeffs=coeffs)
        if face.surface != "plane":  # a cylinder unrolled: no plane's tilt (its slopes are not a turn of a plane)
            for k2 in [k2 for k2 in summ if k2.startswith("tilt_")]:
                del summ[k2]
        if "median_um" in summ:
            summ["words"] = words(summ["median_um"], face.surface)
            if summ.get("sigma_with_surface_um"):
                summ["times_sigma"] = abs(summ["median_um"]) / summ["sigma_with_surface_um"]
        summ["n_points"] = int(len(uvh))
        summ["points"] = kind
        if kind == "pick":
            summ["region"] = region_size(face, s, len(uvh), mad)
        pairs = {}
        for j in others:
            t = order[j]
            dd = H[s] - H[t]
            if np.isfinite(dd).any():
                ps = gap_summary(dd, *geo, a=t, b=s, pose=pose, face_gap_surface_sigma_mm=face_gap_surface_sigma_mm, face_gap_block_mm=face_gap_block_mm,
                                 n_points_b=len(uvh))
                pairs[t] = {k2: ps[k2] for k2 in ("median_um", "n_bins", "sigma_um", "sigma_with_surface_um", "few_bins")
                            if k2 in ps}
        summ["pairs"] = pairs
        out[s] = Gap(s, H[s], d, uvh, idx, summ)
    return _replace(face, h=consensus), out


def spread_per_bin(gaps) -> np.ndarray:
    """Per range bin, how far the scans' heights there lie apart: max − min of h over the scans with a
    value (nan where fewer than two have one)."""
    gaps = list(gaps)
    if not gaps:
        return np.zeros(0)
    M = np.vstack([g.h for g in gaps])
    ok = np.isfinite(M)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # bins no scan (or no other scan) has a value: nan
        hi = np.nanmax(np.where(ok, M, np.nan), axis=0)
        lo = np.nanmin(np.where(ok, M, np.nan), axis=0)
    out = hi - lo
    out[ok.sum(axis=0) < 2] = np.nan
    return out


# --------------------------------------------------------------------------- one scan against the face


@dataclass(frozen=True)
class Gap:
    """One scan on the face: its heights per bin, d against the other scans, the points drawn."""

    scan: str
    h: np.ndarray  # h_s per range bin (mm; nan without a value)
    d: np.ndarray  # h_s − h_S (mm; nan where either has none)
    uvh: np.ndarray  # the scan's points used: u, v, h (mm)
    index: np.ndarray  # their vertex numbers in the scan's source cloud (the acquisition order)
    summary: dict = field(default_factory=dict)

    @property
    def has(self) -> np.ndarray:
        return np.isfinite(self.d)



def band_points(face: Face, points_reg: np.ndarray, index: np.ndarray, *, band_mm: float = BAND_MM,
                max_angle_deg: float = MAX_ANGLE_DEG, with_bins: bool = False):
    """A scan's points on the face (§3): in the range's bins, within ±band of P, local surface within
    max_angle of n. Returns (u, v, h in mm; their vertex numbers) and, with ``with_bins``, each point's
    bin (its position in face.bins)."""
    P = np.asarray(points_reg)
    h_all = P @ face.n
    h_all -= float(face.origin @ face.n)
    near = np.abs(h_all) <= band_mm
    P, idx = np.asarray(P[near], dtype=np.float64), np.asarray(index)[near]
    r = P - face.origin
    uvh = np.c_[r @ face.u, r @ face.v, h_all[near]]
    del r
    grid, i0, j0 = _range_grid(face)
    i = np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64) - i0
    j = np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64) - j0
    ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    pos = np.full(len(i), -1, dtype=np.int64)
    pos[ok] = grid[i[ok], j[ok]]
    inside = pos >= 0
    P, idx, uvh, pos = P[inside], idx[inside], uvh[inside], pos[inside]
    # the local planes in voxels laid along the face (u, v, h), not the frame's axes: which points are
    # kept depends on the face alone, whatever frame the registration is in (v2.3 C)
    keep = _local_normals_ok_dense(uvh, np.array([0.0, 0.0, 1.0]), max_angle_deg)
    if with_bins:
        return uvh[keep], idx[keep], pos[keep]
    return uvh[keep], idx[keep]


def _bins_of(face: Face, uvh: np.ndarray, min_points: int, pos: np.ndarray | None = None) -> np.ndarray:
    if pos is None:
        grid, i0, j0 = _range_grid(face)
        pos = grid[np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64) - i0,
                   np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64) - j0]
    return _bin_medians_dense(pos, uvh[:, 2], len(face.bins_i), min_points)


# --------------------------------------------------------------------------- P from every scan (v2.3 D)

MEAN_PLANE_MIN_POINTS = 200  # a scan with fewer points on the face has no plane of its own in the mean


def scan_plane(uvh: np.ndarray) -> tuple[np.ndarray, float] | None:
    """One scan's points on the face (u, v, h) fitted robustly (Mark's fit: refit on the points within
    3 × 1.4826 MAD until stable): its unit normal (+h side) and its height at u = v = 0, in the face's
    coordinates; None with too few points."""
    from cloudet.core.plane import robust_fit_plane

    if len(uvh) < MEAN_PLANE_MIN_POINTS:
        return None
    pl = robust_fit_plane(np.asarray(uvh, dtype=np.float64)).plane
    nrm = np.asarray(pl.normal, dtype=np.float64)
    k = float(np.linalg.norm(nrm))
    nrm, d = nrm / k, float(pl.d) / k
    if nrm[2] < 0:
        nrm, d = -nrm, -d
    return nrm, -d / nrm[2]


def datum_words(face: Face, short: bool = False) -> str:
    """Which plane P is, in words (``short``: without the scans and their weights); a cylinder's: the cylinder."""
    if face.surface == "cylinder":
        if short:
            return f"P: the cylinder (r {face.radius_mm:.0f} mm)"
        return (f"P: the cylinder fitted to the ICP's points (r {face.radius_mm:.1f} mm), unrolled: u along its "
                "circumference, v along its axis; the heights are radial differences (+ outside)")
    if len(face.datum) <= 1:
        who = face.datum[0] if face.datum else face.scan
        return f"P: {who}'s plane (the only scan with a pick)"
    if short:
        return f"P: the common plane of {len(face.datum)} scans"
    parts = [f"{sid} {w * 100:.0f} %" for sid, w in zip(face.datum, face.datum_weights)]
    return f"P: the common plane of {len(face.datum)} scans' picks, weighted by area ({', '.join(parts)})"


# --------------------------------------------------------------------------- sections (points)


@dataclass(frozen=True)
class PointSection:
    """Every scan's points near a line on the face: along u (a line at v = ``at_mm``) or along v (at u)."""

    along: str  # "u" or "v"
    at_mm: float
    band_mm: float
    smooth_mm: float
    points: dict  # scan → (s along the line mm, h µm), the points within ±band of the line
    smooth: dict  # scan → (s mm, moving median of h µm over smooth_mm)
    extent: tuple  # the range along the line (mm)


def moving_median(s: np.ndarray, h: np.ndarray, width_mm: float, *, step_mm: float | None = None,
                  min_points: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """The median of h over a window ``width_mm`` wide sliding along s (every ``step_mm``, default a
    fifth of the width); nan where the window holds fewer than ``min_points``."""
    s, h = np.asarray(s, dtype=np.float64), np.asarray(h, dtype=np.float64)
    if not len(s):
        return np.zeros(0), np.zeros(0)
    o = np.argsort(s, kind="stable")
    s, h = s[o], h[o]
    step = float(step_mm) if step_mm else width_mm / 5.0
    grid = np.arange(np.floor(s[0] / step) * step, s[-1] + step / 2, step)
    lo = np.searchsorted(s, grid - width_mm / 2.0, side="left")
    hi = np.searchsorted(s, grid + width_mm / 2.0, side="right")
    med = np.full(len(grid), np.nan)
    for k in np.flatnonzero(hi - lo >= min_points):
        med[k] = np.median(h[lo[k]:hi[k]])
    return grid, med


def line_extent(face: Face, along: str, at_mm: float) -> tuple[float, float]:
    """The range along a line: the bins of its row (column), else the whole range."""
    b = face.bin_mm
    k = int(np.floor(at_mm / b))
    sel = (face.bins_j == k) if along == "u" else (face.bins_i == k)
    other = face.bins_i if along == "u" else face.bins_j
    o = other[sel] if sel.any() else other
    return float(o.min() * b), float((o.max() + 1) * b)


def point_section(face: Face, gaps, *, along: str, at_mm: float, band_mm: float = SECTION_BAND_MM,
                  smooth_mm: float = SMOOTH_MM) -> PointSection:
    """Every given scan's points (S's among them when given) within ±band_mm of the line, with their
    heights (µm) and a moving median of them along the line."""
    if along not in ("u", "v"):
        raise ValueError("along must be 'u' or 'v'")
    a, c = (1, 0) if along == "u" else (0, 1)  # across, along
    pts, smooth = {}, {}
    for g in gaps:
        m = np.abs(g.uvh[:, a] - at_mm) <= band_mm
        ss, hh = g.uvh[m, c], g.uvh[m, 2] * 1e3
        pts[g.scan] = (ss, hh)
        smooth[g.scan] = moving_median(ss, hh, smooth_mm)
    return PointSection(along, float(at_mm), float(band_mm), float(smooth_mm), pts, smooth,
                        line_extent(face, along, at_mm))


def height_range(sec: PointSection, *, keep: float = 0.995, margin: float = 0.1) -> tuple[float, float] | None:
    """The heights (µm) to show for a section: from the lowest to the highest of each scan's
    (1 − keep, keep) quantiles, with a margin, so that a few stray points do not squash the rest."""
    lo, hi = [], []
    for _ss, hh in sec.points.values():
        if len(hh):
            q = np.quantile(hh, [1.0 - keep, keep])
            lo.append(q[0])
            hi.append(q[1])
    if not lo:
        return None
    a, b = float(min(lo)), float(max(hi))
    pad = max(margin * (b - a), 20.0)
    return a - pad, b + pad


def step_line(face: Face, along: str, at_mm: float, delta: int) -> float:
    """The line moved by ``delta`` bins, kept within the range."""
    b = face.bin_mm
    other = face.bins_j if along == "u" else face.bins_i
    return float(np.clip(at_mm + delta * b, other.min() * b, (other.max() + 1) * b))


def plane_step_um(lo_um: float, hi_um: float, k: float, span_mm: float, *, planes: int = 8,
                  min_gap: float = 0.01) -> float:
    """The zoomed view's plane spacing (µm): the smallest round value of PLANE_STEPS_UM that puts at
    most about ``planes`` intervals over the heights [lo, hi] (and 0), and keeps neighbouring planes at
    least ``min_gap`` of the face's size apart once magnified k times."""
    rng = max(hi_um, 0.0) - min(lo_um, 0.0)
    for st in PLANE_STEPS_UM:
        if rng / st <= planes and st * 1e-3 * k >= min_gap * span_mm:
            return st
    return PLANE_STEPS_UM[-1]


def shown_points(face: Face, gap: Gap) -> tuple[np.ndarray, str]:
    """What the zoomed view and the sections draw of a scan (u, v, h above P) and which points they are:
    a scan with its own pick of the face draws that pick's points, the points its plane was fitted to
    ("pick"); another its points within ±3 mm of P passing the local plane test ("band")."""
    return gap.uvh, ("pick" if gap.summary.get("points") == "pick" else "band")


def thin(n: int, cap: int, key: str = "") -> np.ndarray:
    """At most ``cap`` of ``n`` indices (sorted), the same each time for the same key."""
    if n <= cap:
        return np.arange(n)
    import zlib

    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return np.sort(rng.choice(n, size=cap, replace=False))


# --------------------------------------------------------------------------- the whole computation


def seen_count(face: Face, points_reg: np.ndarray, *, band_mm: float = BAND_MM,
               margin_mm: float = SCREEN_MARGIN_MM) -> int:
    """How many of the points (a scan's display points, registered) lie in the face's range box
    (widened by ``margin_mm``) within ±band of P: whether the scan sees the face, before reading it."""
    P = np.asarray(points_reg, dtype=np.float64)
    if not len(P):
        return 0
    r = P - face.origin
    m = np.abs(r @ face.n) <= band_mm
    r = r[m]
    b = face.bin_mm
    u, v = r @ face.u, r @ face.v
    return int(np.count_nonzero((u >= face.bins_i.min() * b - margin_mm) & (u <= (face.bins_i.max() + 1) * b + margin_mm)
                                & (v >= face.bins_j.min() * b - margin_mm) & (v <= (face.bins_j.max() + 1) * b + margin_mm)))


def face_gap_project(root: str | Path, scan: str, x_reg, view_dir, view_up, scans, *, cache: CropCache | None = None,
                     cube_mm: float = CUBE_MM, face: Face | None = None, gaps: dict | None = None,
                     display: dict | None = None, screen_min: int = SCREEN_MIN, progress=None,
                     max_cube_mm: float = MAX_CUBE_MM, transforms: dict | None = None, same_face=None):
    """:func:`_face_gap_once`; a new face whose pick reaches the cube's faces (``beyond``) is read again in a
    cube twice as large (up to ``max_cube_mm``; D84): a face over 1.5 m is taken whole up to that size.
    ``info["cube_mm"]``: the cube used. ``transforms``: scans placed otherwise than the registration in use
    (e.g. one placed by an overlap's ICP alone; the predicted 1σ stay the registration's)."""
    if face is not None:  # a face reused (a scan checked later): read as it was first (review 5)
        cube_mm = float(face.cube_mm)
    while True:
        out = _face_gap_once(root, scan, x_reg, view_dir, view_up, scans, cache=cache, cube_mm=cube_mm, face=face,
                             gaps=gaps, display=display, screen_min=screen_min, progress=progress,
                             transforms=transforms, same_face=same_face)
        new, _gaps, info = out
        info["cube_mm"] = cube_mm
        if face is not None or not new.beyond or cube_mm * 2 > max_cube_mm + 1e-9:
            return out
        cube_mm *= 2
        if progress is not None:
            progress(f"the face reaches the cube's faces: reading a {cube_mm / 1000:g} m cube ...")


def _face_gap_once(root: str | Path, scan: str, x_reg, view_dir, view_up, scans, *, cache: CropCache | None = None,
                   cube_mm: float = CUBE_MM, face: Face | None = None, gaps: dict | None = None,
                   display: dict | None = None, screen_min: int = SCREEN_MIN, progress=None,
                   transforms: dict | None = None, same_face=None):
    """The face at x and every shown scan alike on it (read only; v2.6).

    The scan the pick landed on (``scan``) gives only the seed: Mark's pick on its points (P, u, v
    provisional). Every other shown, registered scan whose display points see that pick
    (:func:`seen_count`; all of them without ``display``) is read within ±10 mm of P about the pick
    (:func:`read_pick_slab`, not held) and picked there (:func:`scan_region`). The face is then every
    scan's alike (:func:`common_face`: P the mean of the picks' planes, the range their union) and
    each scan is compared with the others (:func:`compare_scans`): from its pick's points, or (a read
    scan without a pick) from its band points over the range; a scan whose display points miss the
    face is not read. ``face``: an earlier call's face (same pick): its picks are reused, only new
    scans are read and picked. ``gaps``: not used (kept for callers). ``progress(text)``: each step.
    Returns (face, {scan: Gap} in the order of ``scan`` then ``scans``, info: {"crop_points",
    "crop_bytes", "skipped", "screen", "read", "regions", "refused", "seconds"})."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from cloudet.project.store import load_settings
    from cloudet.registration.propagate import project_pose

    root = Path(root)
    settings = load_settings(root)
    det, reg = settings.detection, settings.registration
    pose = project_pose(root)  # a lone scan without a registration: its own frame
    T = pose.transforms if not transforms else {**pose.transforms, **transforms}
    if scan not in T:
        raise ValueError(f"{scan} is not in the registration")
    cache = CropCache() if cache is None else cache
    cache.begin()
    x = np.asarray(x_reg, dtype=np.float64)
    say = progress or (lambda _text: None)
    skipped, screen, read, secs = {}, {}, {}, {}
    rounds = 0
    others = [s for s in scans if s != scan]
    surface_sigma, block = float(reg.face_gap_surface_sigma_mm), float(reg.face_gap_block_mm)
    same_mm, same_deg = same_face if same_face is not None else (SAME_FACE_MM, SAME_FACE_DEG)

    if face is None:
        t0 = time.perf_counter()
        say(f"reading {scan} around the pick ...")
        crop_s = cache.get(root, scan, T[scan], x, cube_mm)
        read[scan] = crop_s.via
        secs[f"read {scan}"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        say(f"picking the face on {scan} ...")
        base = pick_face(crop_s.registered(T[scan]), crop_s.index, x, view_dir, view_up, det, scan=scan,
                         crop_centre=crop_s.centre, cube_mm=cube_mm)
        from dataclasses import replace as _replace

        base = _replace(base, cube_mm=float(cube_mm))
        secs["face"] = time.perf_counter() - t1
        regions, refused = {}, {}
    else:
        base = face.base if face.base is not None else face
        regions = {s: _in_frame(r, face, base) for s, r in face.regions.items()}  # kept in base's u, v, h
        refused = dict(face.refused)
    shown = set(others)
    regions = {s: r for s, r in regions.items() if s in shown}  # a scan no longer shown leaves the range
    refused = {s: why for s, why in refused.items() if s in shown}
    tried = {s: len(regions) for s in refused}  # how many picks the face had when the scan was last tried

    with ThreadPoolExecutor(max_workers=4) as pool:

        def timed(name, fn, *a, **k):
            def run():
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    secs[name] = time.perf_counter() - t
            return pool.submit(run)

        # The range grows with every scan taken (v2.7): each round, every shown scan not yet in is screened
        # against the union of the picks so far and picked from a seed on it (within 3 mm of the current P);
        # P and the range are made again, until no scan joins. Whichever scan's point was pressed, a
        # connected face ends with the same scans (each pick is the scan's whole connected face there).
        cur = common_face(base, regions, refused, view_dir=view_dir, view_up=view_up) if regions else base
        slabs, todo, rounds = {}, [], 0
        for s in others:
            if s not in T:
                skipped[s] = "not registered"
        for rounds in range(1, len(others) + 2):
            picks = {}
            for s in others:
                if s not in T or s in regions or tried.get(s, -1) >= len(regions):
                    continue
                if display is not None and s in display:
                    screen[s] = seen_count(cur, display[s])
                    if screen[s] < screen_min:
                        continue  # not read (yet): its shown points miss the range so far
                if s not in todo:
                    todo.append(s)
                tried[s] = len(regions)
                if s not in slabs:  # read once: ±10 mm of P about the pick (P moves little as scans join)
                    t = time.perf_counter()
                    say(f"reading {s} near the face (round {rounds}) ...")
                    slabs[s] = read_pick_slab(root, s, T[s], cur, x, cube_mm=cube_mm, use_blocks=cache.use_blocks,
                                              read_only=cache.read_only)
                    read[s] = slabs[s].via
                    secs[f"read {s}"] = time.perf_counter() - t
                f = cur
                picks[s] = timed(f"pick {s}", lambda c, Ts, name, f=f: scan_region(f, c.registered(Ts), c.index, x, det,
                                                                                  scan=name, same_mm=same_mm,
                                                                                  same_deg=same_deg), slabs[s], T[s], s)
            joined = []
            for k, (s, fut) in enumerate(picks.items(), 1):
                say(f"picking the face on the other scans (round {rounds}, {k}/{len(picks)}) ...")
                try:
                    regions[s] = _in_frame(fut.result(), cur, base)
                    refused.pop(s, None)
                    joined.append(s)
                except RegionRefused as e:
                    refused[s] = str(e)
            if not joined:
                break
            cur = common_face(base, regions, refused, view_dir=view_dir, view_up=view_up)
        del slabs

        say("comparing the scans on the face ...")
        new = common_face(base, {s: regions[s] for s in others if s in regions}, refused,
                          view_dir=view_dir, view_up=view_up)
        for s in others:  # a scan read but not taken: compared through its band points (as before)
            if s in refused and s not in todo and s in T:
                todo.append(s)
        seen = {scan: (new.uvh, np.asarray(base.index), "pick", base.mad_um)}
        bands = {}
        for s in others:
            if s in new.regions:
                r = new.regions[s]
                seen[s] = (r.uvh, np.asarray(r.index), "pick", r.mad_um)
            elif s in todo:  # read, without its own pick: its points in the band over the range
                t = time.perf_counter()
                crop = cache.get_face(root, s, T[s], new, cube_mm)
                read.setdefault(s, crop.via)
                secs[f"read {s} (face)"] = time.perf_counter() - t
                bands[s] = timed(f"points {s}", lambda c, Ts: band_points(new, c.registered(Ts), c.index), crop, T[s])
        for s, fut in bands.items():
            uvh, idx = fut.result()
            seen[s] = (uvh, idx, "band", None)
    seen = {s: seen[s] for s in [scan] + others if s in seen}
    new, out = compare_scans(new, seen, pose=pose, face_gap_surface_sigma_mm=surface_sigma, face_gap_block_mm=block)
    for s in others:
        if s in skipped or s in out:
            if s in out and s in new.refused:
                out[s].summary["region_note"] = new.refused[s]
            continue
        out[s] = Gap(s, np.full(len(new.bins_i), np.nan), np.full(len(new.bins_i), np.nan), np.zeros((0, 3)),
                     np.zeros(0, dtype=np.int64), {"n_bins": 0, "few_bins": True, "n_points": 0,
                                                   "note": "this scan does not see this face",
                                                   "screened": screen.get(s, 0)})
    for s, n_seen in screen.items():
        if s in out:
            out[s].summary["screened"] = n_seen
    order = [scan] + [s for s in scans if s != scan and s in out]
    out = {s: out[s] for s in order if s in out}
    return new, out, {"crop_points": cache.points(), "crop_bytes": cache.nbytes(), "crops": cache.sizes(),
                      "skipped": skipped, "screen": screen, "read": read, "seconds": secs,
                      "regions": {s: out[s].summary["region"] for s in out if "region" in out[s].summary},
                      "refused": dict(new.refused), "rounds": rounds}


__all__ += ["FEW_BINS"]


# --------------------------------------------------------------------------- colours, legend, pictures (CLI)

# One colour per scan, the same in every picture (by the scan's place in the project's list).
SCAN_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2",
                "#bcbd22", "#393b79", "#637939", "#843c39", "#7b4173", "#3182bd", "#e6550d", "#31a354")


def default_colour(scan: str, scan_ids) -> str:
    ids = list(scan_ids)
    import zlib

    k = ids.index(scan) if scan in ids else zlib.crc32(scan.encode())
    return SCAN_PALETTE[k % len(SCAN_PALETTE)]


def legend_rows(face: Face, gaps) -> list[tuple[str, str, bool]]:
    """(scan, text, warn) per scan: the median of its gaps to the other scans (d_s: its height minus the
    median of the others' in each bin), its bins, the predicted 1σ and how many of it; "does not see
    this face"; "few bins"."""
    rows = []
    for g in gaps:
        s = g.summary
        if "median_um" not in s:
            rows.append((g.scan, f"{g.scan}: {s.get('note', 'no bin it shares with another scan')}", True))
            continue
        sig = (f", predicted 1σ {s['sigma_with_surface_um']:.0f} µm (including surface error), {s['times_sigma']:.1f}σ"
               if "times_sigma" in s else "")
        pairs = "; ".join(f"vs {t} {q['median_um']:+.0f} µm ({q['n_bins']} bins)" for t, q in s.get("pairs", {}).items())
        rows.append((g.scan, f"{g.scan}: {s['median_um']:+.0f} µm {s['words']} — median of its gaps to the other scans "
                             f"({s['n_bins']:,} bins{sig}){'  few bins' if s['few_bins'] else ''}"
                             + (f" [{pairs}]" if pairs else ""), bool(s["few_bins"])))
    return rows


@dataclass(frozen=True)
class LegendEntry:
    """One legend row: ``short`` is what the row says, ``detail`` the rest (shown on hovering)."""

    scan: str
    short: str
    detail: str
    warn: bool = False
    pairs: str = ""  # its one-to-one gaps to the other scans, short ("vs scan_2 −146 · vs scan_3 −125")


def legend_entries(face: Face, gaps) -> tuple[list[LegendEntry], list[str]]:
    """The legend (v2.6, every scan alike): one row per scan that shares bins with another scan: the
    median of d_s (its height minus the median of the other scans' in each bin), its bins, the predicted
    1σ and how many of it; the detail: what the points are, its pick, and its one-to-one gaps to each
    other scan. Returns (rows, the scans that do not see the face or share no bin)."""
    rows, unseen = [], []
    for g in gaps:
        s = g.summary
        if "median_um" not in s:
            unseen.append(g.scan)
            continue
        cyl = face.surface == "cylinder"
        side = ("inside" if s["median_um"] < 0 else "outside") if cyl else ("behind" if s["median_um"] < 0 else "in front")
        short = f"{s['median_um']:+.0f} µm {side} · {s['n_bins']:,} bins"
        if "times_sigma" in s:
            short += f" · 1σ {s['sigma_with_surface_um']:.0f} µm ({s['times_sigma']:.1f}σ)"
        pts = (f"its own pick of the face ({s['region']['bins']:,} bins, {s['n_points']:,} points, mad "
               f"{s['region']['mad_um']:.0f} µm about its own plane)" if s.get("points") == "pick" else
               (f"its {s['n_points']:,} points within ±3 mm of the cylinder whose local surface faces out from its axis"
                if cyl else
                f"its {s['n_points']:,} points within ±3 mm of P passing the local plane test (no pick of its own"
                + (f": {s['region_note']}" if "region_note" in s else "") + ")"))
        sig = (f" Predicted 1σ from the poses of {g.scan} and the scans it is compared with: {s['sigma_um']:.0f} µm, "
               f"{s['sigma_with_surface_um']:.0f} µm including surface error; the median is {s['times_sigma']:.1f} times that."
               if "times_sigma" in s else "")
        pairs = "".join(f"\n  vs {t}: {q['median_um']:+.0f} µm in {q['n_bins']:,} common bins"
                        + (f", 1σ {q['sigma_with_surface_um']:.0f} µm" if "sigma_with_surface_um" in q else "")
                        for t, q in s.get("pairs", {}).items())
        few = " Few bins: the number is not reliable." if s["few_bins"] else ""
        if g.scan in face.plane_tilts:
            tu, tv = face.plane_tilts[g.scan]
            few += (f" Its own plane against P: {tu:+.2f} mrad about u, {tv:+.2f} mrad about v (P is the mean of the "
                    f"scans' planes; × k in the zoomed view, 1 mrad looks like {np.degrees(np.arctan(0.1)):.0f}° at ×100).")
        brief = " · ".join(f"vs {t} {q['median_um']:+.0f}" for t, q in s.get("pairs", {}).items())
        rows.append(LegendEntry(
            g.scan, short,
            (f"{g.scan}: {s['median_um']:+.0f} µm {s['words']}: the median over {s['n_bins']:,} bins of its radial "
             f"difference minus the median of the other scans' in the same {face.bin_mm:g} mm bin. Its radial "
             f"differences: {pts}." if cyl else
             f"{g.scan}: {s['median_um']:+.0f} µm {s['words']}: the median over {s['n_bins']:,} bins of its height "
             f"minus the median of the other scans' heights in the same {face.bin_mm:g} mm bin. Its heights: {pts}.")
            + f"{sig}{few}\nOne to one (its height minus the other's, the median over their common bins):{pairs}",
            warn=bool(s["few_bins"]), pairs=brief))
    return rows, unseen


def _draw_section(ax, sec: PointSection, colours: dict, order, *, rotated: bool, cap: int = 20_000) -> None:
    """The section's points (thinned to ``cap`` per scan for drawing) and each scan's moving median."""
    for name in order:
        if name not in sec.points:
            continue
        ss, hh = sec.points[name]
        k = thin(len(ss), cap, name)
        gs, gm = sec.smooth[name]
        if rotated:
            ax.scatter(hh[k], ss[k], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            ax.plot(gm, gs, "-", color=colours[name], lw=1.8, label=name)
        else:
            ax.scatter(ss[k], hh[k], s=1.5, c=colours[name], alpha=0.3, lw=0, rasterized=True)
            ax.plot(gs, gm, "-", color=colours[name], lw=1.8, label=name)


def save_pictures(face: Face, gaps, out_dir: str | Path, *, colours: dict, along: str = "u", at_mm: float | None = None,
                  band_mm: float = SECTION_BAND_MM, smooth_mm: float = SMOOTH_MM, k: int = 100,
                  stem: str | None = None, shown_points: int = 60_000) -> list[Path]:
    """The pictures of the GUI's Review: the zoomed points (every scan's, S's included, heights × k), the
    projection with the section's band and the section's points along it (sharing the axis), and json.
    ``gaps``: every scan's :class:`Gap`; ``at_mm``: the line's place
    (default: through the pick)."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or f"face_{face.scan}"
    gaps = list(gaps)
    order = [g.scan for g in gaps]
    if at_mm is None:
        r = face.seed - face.origin
        at_mm = float(r @ (face.v if along == "u" else face.u))
    sec = point_section(face, gaps, along=along, at_mm=at_mm, band_mm=band_mm, smooth_mm=smooth_mm)
    seeing = [g for g in gaps if "median_um" in g.summary]
    legend = legend_rows(face, seeing)  # the scans that do not see the face: counted, not listed
    n_unseen = len(gaps) - len(seeing)
    if n_unseen:
        legend.append(("", f"{n_unseen} other scan{'s' if n_unseen > 1 else ''} shown do{'' if n_unseen > 1 else 'es'} "
                           "not see this face", False))
    gaps = seeing + [g for g in gaps if g not in seeing and len(g.uvh)]
    order = [g.scan for g in gaps]
    files = []
    b = face.bin_mm
    lo_u, hi_u = face.bins_i.min() * b, (face.bins_i.max() + 1) * b
    lo_v, hi_v = face.bins_j.min() * b, (face.bins_j.max() + 1) * b
    e0, e1 = sec.extent
    line_u, line_v = ((e0, e1), (at_mm, at_mm)) if along == "u" else ((at_mm, at_mm), (e0, e1))
    # 1. the zoomed points
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for g in sorted(gaps, key=lambda g: order.index(g.scan)):
        q = thin(len(g.uvh), shown_points, g.scan)
        if len(q):
            ax.scatter(g.uvh[q, 0], g.uvh[q, 1], g.uvh[q, 2] * k, s=0.3, c=colours[g.scan], depthshade=False,
                       label=f"{g.scan} ({len(q):,} of {len(g.uvh):,} points)", rasterized=True)
    ax.plot(line_u, line_v, (0, 0), "k-", lw=1.5)
    hz = [g.uvh[:, 2] * k for g in gaps if len(g.uvh)]
    hz = np.concatenate(hz) if hz else np.zeros(1)
    zl, zh = np.quantile(hz, [0.002, 0.998])
    ax.set_zlim(zl, zh)
    ax.set_box_aspect((hi_u - lo_u, hi_v - lo_v, max(zh - zl, 0.05 * (hi_u - lo_u))))  # mm on screen, as in the GUI
    ax.set_xlabel("u (mm), right in the view")
    ax.set_ylabel("v (mm), up in the view")
    ax.set_zlabel(f"height × {k} (mm on screen = µm × {k}/1000)")
    ax.set_title(f"×{k}: every scan's points on the face, height from P × {k} (up = nearer to you)\n"
                 + "\n".join(t for _s, t, _w in legend), fontsize=7)
    ax.view_init(elev=10, azim=-80)  # low: the layers lie one above another on the picture
    ax.legend(fontsize=7, loc="upper left", markerscale=10)
    fig.tight_layout()
    files.append(out / f"{stem}_zoom.png")
    fig.savefig(files[-1], dpi=110)
    plt.close(fig)
    # 2. the projection with the band, and the section's points along it (sharing the axis)
    if along == "u":
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    spread = spread_per_bin(gaps) * 1e3  # µm: how far the scans' heights lie apart in each bin
    for i0, j0 in zip(face.bins_i, face.bins_j):
        ax0.add_patch(plt.Rectangle((i0 * b, j0 * b), b, b, color="#dddddd", lw=0))
    ok = np.isfinite(spread)
    if ok.any():
        sc = ax0.scatter((face.bins_i[ok] + 0.5) * b, (face.bins_j[ok] + 0.5) * b, c=spread[ok], marker="s",
                         s=max(2.0, 4000.0 / max(len(face.bins_i), 1)), cmap="viridis", lw=0,
                         vmin=0.0, vmax=float(np.nanpercentile(spread[ok], 98)))
        fig.colorbar(sc, ax=ax0, label="max − min of the scans' heights in the bin (µm)", shrink=0.8)
    ax0.set_xlim(lo_u - 10, hi_u + 10)
    ax0.set_ylim(lo_v - 10, hi_v + 10)
    ax0.set_aspect("equal", adjustable="box")  # the limits stay (datalim would widen them past the face)
    (ax0.axhspan if along == "u" else ax0.axvspan)(at_mm - band_mm, at_mm + band_mm, color="k", alpha=0.25, lw=0)
    (ax0.axhline if along == "u" else ax0.axvline)(at_mm, color="k", lw=0.8)
    ax0.plot([0], [0], "k+", ms=10)
    ax0.set_ylabel("v (mm), up in the view")
    if along == "v":
        ax0.set_xlabel("u (mm), right in the view")
    ax0.set_title(f"the face seen as at the pick (grey: the range, the union of the picks; colour: how far the "
                  f"scans lie apart; band: the section ±{band_mm:g} mm)", fontsize=9)
    _draw_section(ax1, sec, colours, order, rotated=along == "v")
    if along == "u":
        ax1.set_xlabel("u (mm), right in the view")
        ax1.set_ylabel("height from the plane (µm), ↑ nearer to you")
    else:
        ax1.set_xlabel("height from the plane (µm), → nearer to you")
    hr = height_range(sec)
    if hr is not None:
        (ax1.set_ylim if along == "u" else ax1.set_xlim)(*hr)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7, title=f"lines: moving median over {smooth_mm:g} mm of the same points", title_fontsize=7)
    where = (f"line v = {at_mm:.1f} mm" if along == "u" else f"line u = {at_mm:.1f} mm") + f" (±{band_mm:g} mm)"
    ax1.set_title(f"every scan's points near the {where}\n" + "\n".join(t for _s, t, _w in legend), fontsize=7)
    fig.tight_layout()
    files.append(out / f"{stem}_projection.png")
    fig.savefig(files[-1], dpi=110)
    plt.close(fig)
    files.append(out / f"{stem}.json")
    files[-1].write_text(json.dumps({
        "scan": face.scan, "seed": face.seed.tolist(), "origin": face.origin.tolist(), "n": face.n.tolist(),
        "u": face.u.tolist(), "v": face.v.tolist(), "bin_mm": b, "n_points": face.n_points, "mad_um": face.mad_um,
        "beyond_the_range_read": face.beyond, "n_range_bins": int(len(face.bins_i)),
        "scans": {g.scan: g.summary for g in gaps},
        "section": {"along": along, "at_mm": at_mm, "band_mm": band_mm, "smooth_mm": smooth_mm,
                    "n_points": {s: int(len(v[0])) for s, v in sec.points.items()},
                    "moving_median_um": {s: {"s_mm": v[0].tolist(), "h_um": [None if not np.isfinite(x) else float(x)
                                                                             for x in v[1]]}
                                         for s, v in sec.smooth.items()}},
    }, indent=1), encoding="utf-8")
    return files
