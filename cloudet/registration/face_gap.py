"""Register: how the surfaces of the shown scans lie against one picked face (design notes §3, §5).

For a pick on the registered view (read only: source clouds, ``transforms.json``, ``covariance.npz``):

* S: the picked point's scan. Its source points around the pick are read in a cube (``CUBE_MM`` on a
  side, registered frame: :class:`CropCache`), never the whole cloud;
* face F: the region Mark's pick takes there (``pick_plane_region`` with the project's
  ``settings.detection``; not saved); datum P: the plane of that pick;
* n: P's normal facing the camera at the pick (+ near, − far); u: the camera's right projected on P,
  v = n × u (the screen's up); origin: the pick's foot on P;
* bins of 5 mm in u, v; the range: the bins with F's points; h_S: per bin, the median height of F's
  points above P (n); bins with fewer than 10 points: no value;
* for each shown scan s (not S, registered): its points in the range's bins, within ±3 mm of P, whose
  local surface is within 10° of n; h_s per bin; d_s = h_s − h_S. P is the ruler: its errors and S's
  own unevenness enter h_S and h_s alike and leave d_s;
* each s's summary (:func:`cloudet.registration.pair_diff.gap_summary`): median, bins, spread, tilt,
  predicted 1σ (with δ);
* sections: one bin row (along u) or column (along v): every s's d_s on it; for one s, the raw points
  of S and s in those bins with the bins' medians (their gap is d_s, the same numbers).

Every picture (the zoomed surfaces, the projection, the section lines, the legend) is made from these
same h values. GUI-independent; ``cloudet face-gap`` writes json and pictures with the same functions.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.pair_diff import (
    BAND_MM,
    BIN_MM,
    FEW_BINS,
    MAX_ANGLE_DEG,
    MIN_POINTS,
    _bin_medians,
    _local_normals_ok,
    gap_summary,
)

__all__ = ["CUBE_MM", "CropCache", "Face", "FaceSection", "Gap", "face_gap_project", "pick_face", "scan_gap",
           "section", "words", "ZOOMS"]

CUBE_MM = 1500.0  # the cube read around a pick (a side)
MAX_CACHED_POINTS = 60_000_000  # all crops held together
EDGE_MM = 10.0  # F within this of the cube's faces: "the face goes beyond the range read"
ZOOMS = (10, 30, 100, 300, 1000)


def words(d_um: float | None) -> str:
    """A gap's sign in words: behind (farther from you) or in front (nearer)."""
    if d_um is None or not np.isfinite(d_um):
        return ""
    return "behind (farther)" if d_um < 0 else "in front (nearer)"


# --------------------------------------------------------------------------- reading around a pick


@dataclass(frozen=True)
class Crop:
    scan: str
    centre: np.ndarray  # registered frame
    cube_mm: float
    points: np.ndarray  # exported frame (as in the file)
    index: np.ndarray  # their vertex numbers in the source cloud (the acquisition order)
    source: tuple = ()  # (path, mtime_ns, size) of the file read
    T: np.ndarray | None = None  # the transform the cube was placed with

    def registered(self, T: np.ndarray) -> np.ndarray:
        return self.points @ T[:3, :3].T + T[:3, 3]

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


def read_crop(path: str | Path, scan: str, T: np.ndarray, centre, cube_mm: float = CUBE_MM) -> Crop:
    """A scan's source points in the cube about ``centre`` (registered frame), read in chunks."""
    from cloudet.core.plyio import read_ply_xyz_in_box

    path = Path(path)
    T = np.asarray(T, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    c = np.asarray(centre, dtype=np.float64)
    half = cube_mm / 2.0
    c_e = R.T @ (c - t)
    r_e = half * np.sqrt(3.0)

    def keep(xyz):
        m = np.all(np.abs(xyz - c_e) <= r_e, axis=1)  # cheap prefilter in the file's frame
        if m.any():
            q = xyz[m] @ R.T + t
            m[m] = np.all(np.abs(q - c) <= half, axis=1)
        return m

    pts, idx = read_ply_xyz_in_box(path, keep)
    return Crop(scan, c, float(cube_mm), pts, idx.astype(np.int32 if len(idx) and idx.max() < 2**31 else np.int64),
                _identity(path), T.copy())


class CropCache:
    """Crops of the scans' source clouds around picks. A crop is reused only when it was read from the
    same file (path, mtime, size) with the same transform, and its cube holds what is asked: a pick's
    central half (S) or a face's whole box (another scan). The crops the current computation uses
    (since :meth:`begin`) are never dropped; others go oldest first when all together hold more than
    ``max_points``. Not thread-safe: one reader (the window's one worker) at a time."""

    def __init__(self, max_points: int = MAX_CACHED_POINTS):
        self.max_points = int(max_points)
        self._crops: OrderedDict = OrderedDict()
        self._in_use: set = set()

    def begin(self) -> None:
        """A new computation: nothing is in use yet."""
        self._in_use = set()

    def get(self, root: str | Path, scan: str, T: np.ndarray, x=None, cube_mm: float = CUBE_MM, *, need=None) -> Crop:
        """The crop of ``scan`` holding a pick at ``x`` (central half) or the box ``need`` = (lo, hi)."""
        from cloudet.registration.pair_diff import _source_path

        path = _source_path(Path(root), scan)
        ident = _identity(path)
        T = np.asarray(T, dtype=np.float64)
        for key, c in self._crops.items():
            if (c.scan == scan and c.source == ident and c.T is not None and np.allclose(c.T, T, atol=1e-12, rtol=0)
                    and c.cube_mm >= cube_mm and (c.covers(*need) if need is not None else c.holds(x))):
                self._crops.move_to_end(key)
                self._in_use.add(key)
                return c
        if need is not None:
            lo, hi = (np.asarray(v, dtype=np.float64) for v in need)
            centre, size = (lo + hi) / 2.0, max(cube_mm, float(np.max(hi - lo)) + 10.0)
        else:
            centre, size = np.asarray(x, dtype=np.float64), cube_mm
        crop = read_crop(path, scan, T, centre, size)
        key = (scan, ident, tuple(np.round(crop.centre, 3)), size, T.tobytes())
        self._crops[key] = crop
        self._in_use.add(key)
        for old in [k for k in self._crops if k not in self._in_use]:
            if self.points() <= self.max_points:
                break
            del self._crops[old]
        return crop

    def sizes(self) -> dict:
        return {f"{c.scan}@{np.round(c.centre).astype(int).tolist()}": int(len(c.points)) for c in self._crops.values()}

    def points(self) -> int:
        return int(sum(len(c.points) for c in self._crops.values()))

    def nbytes(self) -> int:
        return int(sum(c.points.nbytes + c.index.nbytes for c in self._crops.values()))

    def clear(self) -> None:
        self._crops.clear()
        self._in_use = set()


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
    k = int(np.argmin(np.linalg.norm(P - x, axis=1)))
    seed = P[k]
    det = detection
    nb = np.flatnonzero(np.linalg.norm(P - seed, axis=1) <= float(det.local_radius_mm))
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
    foot = np.unique(np.c_[i, j], axis=0)
    h = _bin_medians(i, j, uvh[:, 2], foot[:, 0], foot[:, 1], min_points)
    beyond = False
    if crop_centre is not None:
        beyond = bool(np.any(np.abs(F - np.asarray(crop_centre, dtype=np.float64)) >= cube_mm / 2.0 - EDGE_MM))
    return Face(scan, seed, origin, n, u, v, float(bin_mm), int(len(F)), float(mad_sigma(uvh[:, 2])) * 1e3, beyond,
                foot[:, 0], foot[:, 1], h, uvh, np.asarray(index)[idx], (np.asarray(view_dir, float), np.asarray(view_up, float)))


# --------------------------------------------------------------------------- one scan against the face


@dataclass(frozen=True)
class Gap:
    """One shown scan s against the face."""

    scan: str
    h: np.ndarray  # h_s per range bin (mm; nan without a value)
    d: np.ndarray  # h_s − h_S (mm; nan where either has none)
    uvh: np.ndarray  # s's points used: u, v, h (mm)
    index: np.ndarray  # their vertex numbers in s's source cloud (the acquisition order)
    summary: dict = field(default_factory=dict)

    @property
    def has(self) -> np.ndarray:
        return np.isfinite(self.d)


def scan_gap(face: Face, points_reg: np.ndarray, index: np.ndarray, *, scan: str, pose=None, delta_mm: float = 0.05,
             block_mm: float = 100.0, band_mm: float = BAND_MM, max_angle_deg: float = MAX_ANGLE_DEG,
             min_points: int = MIN_POINTS) -> Gap:
    """s's surface against the face (§3): its points near P in the range, facing as n; h_s, d_s, summary.
    Depends on the face and s only (adding another scan leaves it as it is)."""
    P = np.asarray(points_reg, dtype=np.float64)
    near = np.abs((P - face.origin) @ face.n) <= band_mm
    P, idx = P[near], np.asarray(index)[near]
    r = P - face.origin
    uvh = np.c_[r @ face.u, r @ face.v, r @ face.n]
    i, j = np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64), np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64)
    fkeys = np.sort(face.bins_i * 2_000_003 + face.bins_j)
    kb = i * 2_000_003 + j
    pos = np.clip(np.searchsorted(fkeys, kb), 0, max(len(fkeys) - 1, 0))
    inside = fkeys[pos] == kb if len(fkeys) else np.zeros(len(kb), dtype=bool)
    P, idx, uvh, i, j = P[inside], idx[inside], uvh[inside], i[inside], j[inside]
    ok = _local_normals_ok(P, face.n, max_angle_deg)
    idx, uvh, i, j = idx[ok], uvh[ok], i[ok], j[ok]
    h = _bin_medians(i, j, uvh[:, 2], face.bins_i, face.bins_j, min_points)
    d = h - face.h
    s = gap_summary(d, face.bins_i, face.bins_j, face.bin_mm, face.origin, face.n, face.u, face.v, a=face.scan, b=scan,
                    pose=pose, delta_mm=delta_mm, block_mm=block_mm, n_points_b=len(uvh))
    if "median_um" in s:
        s["words"] = words(s["median_um"])
    s["n_points"] = int(len(uvh))
    return Gap(scan, h, d, uvh, idx, s)


# --------------------------------------------------------------------------- sections


@dataclass(frozen=True)
class FaceSection:
    along: str  # "u": a bin row (index = its j); "v": a column (index = its i)
    index: int
    bins_s: np.ndarray  # the bins' centres along the line (mm)
    h_face: np.ndarray  # h_S on those bins (µm)
    d: dict  # scan → d_s on those bins (µm; nan: none) — the same numbers as the gaps' d
    raw: dict  # scan → (s along the line mm, h µm) of the bins' raw points (S's under face.scan)
    h: dict  # scan → h_s on those bins (µm)


def section(face: Face, gaps, *, row: int | None = None, col: int | None = None) -> FaceSection:
    if (row is None) == (col is None):
        raise ValueError("give a row or a column")
    along = "u" if row is not None else "v"
    k = int(row if row is not None else col)
    sel = (face.bins_j == k) if along == "u" else (face.bins_i == k)
    other = face.bins_i[sel] if along == "u" else face.bins_j[sel]
    order = np.argsort(other)
    bins_s = (other[order] + 0.5) * face.bin_mm

    def raw(uvh):
        m = np.floor(uvh[:, 1 if along == "u" else 0] / face.bin_mm).astype(np.int64) == k
        return uvh[m, 0 if along == "u" else 1], uvh[m, 2] * 1e3

    d, h, rw = {}, {}, {face.scan: raw(face.uvh)}
    for g in gaps:
        d[g.scan] = g.d[sel][order] * 1e3
        h[g.scan] = g.h[sel][order] * 1e3
        rw[g.scan] = raw(g.uvh)
    return FaceSection(along, k, bins_s, face.h[sel][order] * 1e3, d, rw, h)


def step_bins(face: Face, along: str, index: int, delta: int) -> int:
    """The next row (column) with range bins, ``delta`` steps away (stays at the ends)."""
    have = np.unique(face.bins_j if along == "u" else face.bins_i)
    pos = int(np.searchsorted(have, index))
    if pos < len(have) and have[pos] == index:
        pos += delta
    else:
        pos = pos + delta - 1 if delta > 0 else pos + delta
    pos = int(np.clip(pos, 0, len(have) - 1))
    return int(have[pos])


# --------------------------------------------------------------------------- the whole computation


def face_gap_project(root: str | Path, scan: str, x_reg, view_dir, view_up, scans, *, cache: CropCache | None = None,
                     cube_mm: float = CUBE_MM, face: Face | None = None, gaps: dict | None = None):
    """S's face at x and every shown scan's gap (read only). ``face``: reuse it (same pick);
    ``gaps``: already computed gaps for this face (by scan), reused. Returns (face, {scan: Gap},
    info: {"crop_points", "crop_bytes", "skipped": {scan: why}})."""
    from cloudet.project.store import load_settings
    from cloudet.registration.propagate import load_pose_covariance

    root = Path(root)
    settings = load_settings(root)
    pose = load_pose_covariance(root)
    T = pose.transforms
    if scan not in T:
        raise ValueError(f"{scan} is not in the registration")
    cache = CropCache() if cache is None else cache
    cache.begin()
    x = np.asarray(x_reg, dtype=np.float64)
    if face is None:
        crop = cache.get(root, scan, T[scan], x, cube_mm)
        face = pick_face(crop.registered(T[scan]), crop.index, x, view_dir, view_up, settings.detection, scan=scan,
                         crop_centre=crop.centre, cube_mm=cube_mm)
    out, skipped = {}, {}
    gaps = gaps or {}
    reg = settings.registration
    for s in scans:
        if s == scan:
            continue
        if s not in T:
            skipped[s] = "not registered"
            continue
        if s in gaps:
            out[s] = gaps[s]
            continue
        crop = cache.get(root, s, T[s], cube_mm=cube_mm, need=face.box())  # the whole face, whatever was read before
        out[s] = scan_gap(face, crop.registered(T[s]), crop.index, scan=s, pose=pose,
                          delta_mm=float(reg.long_sigma_mm), block_mm=float(reg.block_mm))
    return face, out, {"crop_points": cache.points(), "crop_bytes": cache.nbytes(), "crops": cache.sizes(),
                       "skipped": skipped}


__all__ += ["FEW_BINS", "step_bins"]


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
    """(scan, text, warn) per scan: the reference first, then each shown scan's median in words, bins,
    predicted 1σ; "does not see this face"; "few bins"."""
    rows = [(face.scan, f"{face.scan} (reference): {face.n_points:,} points, mad {face.mad_um:.0f} µm", False)]
    for g in gaps:
        s = g.summary
        if "median_um" not in s:
            rows.append((g.scan, f"{g.scan}: {'does not see this face' if s.get('n_points', 0) == 0 else s.get('note', '')}",
                         True))
            continue
        sig = (f", predicted 1σ {s['sigma_um']:.0f} µm (with δ {s['sigma_delta_um']:.0f})" if "sigma_um" in s else "")
        rows.append((g.scan, f"{g.scan}: {s['median_um']:+.0f} µm {s['words']} ({s['n_bins']:,} bins{sig})"
                     + ("  few bins" if s["few_bins"] else ""), bool(s["few_bins"])))
    return rows


def save_pictures(face: Face, gaps, out_dir: str | Path, *, colours: dict, row: int | None = None,
                  col: int | None = None, k: int = 100, stem: str | None = None) -> list[Path]:
    """The zoomed surfaces (heights × k), the projection with the section's line and the gaps along
    it (sharing the axis), each scan's raw section, and json — all from the same h."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or f"face_{face.scan}"
    gaps = list(gaps)
    if row is None and col is None:
        row = face.bin_of(0.0, 0.0)[1]
    sec = section(face, gaps, row=row, col=col)
    legend = legend_rows(face, gaps)
    files = []
    b = face.bin_mm
    cu, cv = (face.bins_i + 0.5) * b, (face.bins_j + 0.5) * b
    # 1. zoomed surfaces
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for name, h in [(face.scan, face.h)] + [(g.scan, g.h) for g in gaps]:
        m = np.isfinite(h)
        ax.scatter(cu[m], cv[m], h[m] * 1e3 * k / 1e3, s=2, c=colours[name], marker="s", depthshade=False,
                   label=name)
    if sec.along == "u":
        line_u, line_v = sec.bins_s, np.full(len(sec.bins_s), (sec.index + 0.5) * b)
    else:
        line_u, line_v = np.full(len(sec.bins_s), (sec.index + 0.5) * b), sec.bins_s
    ax.plot(line_u, line_v, np.zeros(len(line_u)), "k-", lw=1.5)
    ax.set_xlabel("u (mm), right in the view")
    ax.set_ylabel("v (mm), up in the view")
    ax.set_zlabel(f"height × {k} (mm on screen = µm × {k}/1000)")
    ax.set_title(f"×{k}: each scan's surface over {face.scan}'s face (5 mm bins; up = nearer to you)\n"
                 + "\n".join(t for _s, t, _w in legend), fontsize=8)
    ax.view_init(elev=25, azim=-75)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    files.append(out / f"{stem}_zoom.png")
    fig.savefig(files[-1], dpi=110)
    plt.close(fig)
    # 2. projection and the gaps along the section (sharing the axis)
    if sec.along == "u":
        fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 7), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    for i0, j0 in zip(face.bins_i, face.bins_j):
        ax0.add_patch(plt.Rectangle((i0 * b, j0 * b), b, b, color="#dddddd", lw=0))
    for g in gaps:
        m = g.has
        for i0, j0 in zip(face.bins_i[m], face.bins_j[m]):
            ax0.add_patch(plt.Rectangle((i0 * b, j0 * b), b, b, color=colours[g.scan], alpha=0.35, lw=0))
    ax0.set_xlim(face.bins_i.min() * b - 10, (face.bins_i.max() + 1) * b + 10)
    ax0.set_ylim(face.bins_j.min() * b - 10, (face.bins_j.max() + 1) * b + 10)
    ax0.set_aspect("equal", adjustable="box")  # the limits stay (datalim would widen them past the face)
    (ax0.axhline if sec.along == "u" else ax0.axvline)((sec.index + 0.5) * b, color="k", lw=1.2)
    ax0.plot([0], [0], "k+", ms=10)
    ax0.set_ylabel("v (mm), up in the view")
    if sec.along == "v":
        ax0.set_xlabel("u (mm), right in the view")
    ax0.set_title(f"{face.scan}'s face seen as at the pick (grey: its range; colour: bins a scan sees)", fontsize=9)
    zero = dict(color=colours[face.scan], lw=2)
    if sec.along == "u":
        ax1.axhline(0.0, **zero, label=f"{face.scan} (reference)")
        for g in gaps:
            ax1.plot(sec.bins_s, sec.d[g.scan], "-o", ms=2, color=colours[g.scan], label=g.scan)
        ax1.set_xlabel("u (mm), right in the view")
        ax1.set_ylabel("d = h_s − h_ref (µm), ↑ nearer to you")
    else:
        ax1.axvline(0.0, **zero, label=f"{face.scan} (reference)")
        for g in gaps:
            ax1.plot(sec.d[g.scan], sec.bins_s, "-o", ms=2, color=colours[g.scan], label=g.scan)
        ax1.set_xlabel("d (µm), → nearer to you")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)
    where = (f"row v ∈ [{sec.index * b:g}, {(sec.index + 1) * b:g}) mm" if sec.along == "u"
             else f"column u ∈ [{sec.index * b:g}, {(sec.index + 1) * b:g}) mm")
    ax1.set_title(f"the gaps along the {where}\n" + "\n".join(t for _s, t, _w in legend[1:]), fontsize=8)
    fig.tight_layout()
    files.append(out / f"{stem}_projection.png")
    fig.savefig(files[-1], dpi=110)
    plt.close(fig)
    # 3. raw sections, one per scan
    rng = np.random.default_rng(0)
    for g in gaps:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for name, (ss, hh), line in ((face.scan, sec.raw[face.scan], sec.h_face), (g.scan, sec.raw[g.scan], sec.h[g.scan])):
            if len(ss):
                pick = rng.choice(len(ss), min(len(ss), 6000), replace=False)
                ax.scatter(ss[pick], hh[pick], s=1.5, c=colours[name], alpha=0.35, rasterized=True)
            ax.plot(sec.bins_s, line, "-", color=colours[name], lw=2, label=f"{name}: median per bin")
        d = sec.d[g.scan]
        med = float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan")
        ax.set_title(f"raw: {face.scan} and {g.scan} on the {where}; gap median {med:+.0f} µm {words(med)}", fontsize=9)
        ax.set_xlabel(f"{sec.along} (mm)")
        ax.set_ylabel("height above the face (µm), ↑ nearer")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        files.append(out / f"{stem}_raw_{g.scan}.png")
        fig.savefig(files[-1], dpi=110)
        plt.close(fig)
    files.append(out / f"{stem}.json")
    files[-1].write_text(json.dumps({
        "scan": face.scan, "seed": face.seed.tolist(), "origin": face.origin.tolist(), "n": face.n.tolist(),
        "u": face.u.tolist(), "v": face.v.tolist(), "bin_mm": b, "n_points": face.n_points, "mad_um": face.mad_um,
        "beyond_the_range_read": face.beyond, "n_range_bins": int(len(face.bins_i)),
        "scans": {g.scan: g.summary for g in gaps},
        "section": {"along": sec.along, "index": sec.index, "bins_mm": sec.bins_s.tolist(),
                    "d_um": {s: [None if not np.isfinite(x) else float(x) for x in v] for s, v in sec.d.items()}},
    }, indent=1), encoding="utf-8")
    return files
