"""Identify the regions of a face visible in registered scans."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from cloudet.core.calculation_errors import CalculationRefused
from cloudet.register.constants import (
    DENSE_NORMAL_MAX_CELLS,
    GAP_BIN_MM as BIN_MM,
    GAP_CUBE_MM as CUBE_MM,
    GAP_EDGE_MM as EDGE_MM,
    GAP_MAX_ANGLE_DEG as MAX_ANGLE_DEG,
    GAP_MIN_POINTS as MIN_POINTS,
    GAP_SCREEN_MARGIN_MM as SCREEN_MARGIN_MM,
    MEAN_PLANE_MIN_POINTS,
    PLANE_NORMAL_CELL_MM,
    PLANE_NORMAL_MIN_POINTS,
    PLANE_NORMAL_RMS_MM,
)
from cloudet.data.constants import REVIEW_BAND_MM as BAND_MM
from cloudet.data.constants import SAME_PLANE_DEG as SAME_FACE_DEG, SAME_PLANE_MM as SAME_FACE_MM


def local_normals_exact(pts: np.ndarray, n: np.ndarray, max_angle_deg: float) -> np.ndarray:
    """Whether each point's local surface (its 10 mm voxel and neighbours, as overlap.py) faces as n."""
    from cloudet.register.overlap_analysis import local_planes, voxel_key

    if not len(pts):
        return np.zeros(0, dtype=bool)
    keys, _c, normal, planar = local_planes(pts, PLANE_NORMAL_CELL_MM, PLANE_NORMAL_MIN_POINTS, PLANE_NORMAL_RMS_MM)
    k = voxel_key(np.floor(pts / PLANE_NORMAL_CELL_MM).astype(np.int64))
    pos = np.searchsorted(keys, k)
    return planar[pos] & (np.abs(normal[pos] @ n) >= np.cos(np.radians(max_angle_deg)))


def local_normals_ok_dense(pts: np.ndarray, n: np.ndarray, max_angle_deg: float, *,
                            local_mm: float = PLANE_NORMAL_CELL_MM, min_points: int = PLANE_NORMAL_MIN_POINTS,
                            max_rms_mm: float = PLANE_NORMAL_RMS_MM) -> np.ndarray:
    """:func:`local_normals_exact` (overlap's local planes: per 10 mm voxel the plane of it and its
    26 neighbours, planar when ≥ 20 points and rms ≤ 0.3 mm) with the voxels indexed in their box."""
    if not len(pts):
        return np.zeros(0, dtype=bool)
    ijk = np.floor(pts / local_mm).astype(np.int64)
    lo = ijk.min(axis=0) - 1
    ijk -= lo
    dims = ijk.max(axis=0) + 2
    size = int(np.prod(dims))
    if size > DENSE_NORMAL_MAX_CELLS:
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


def bin_medians_dense(pos: np.ndarray, h: np.ndarray, n_bins: int, min_points: int) -> np.ndarray:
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
    # {scan: (its pick's plane against P: the turn about u, about v, in mrad)}; the weighted mean is 0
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
    from cloudet.core.picking import pick_plane_region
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
    h = bin_medians_dense(pos.ravel(), uvh[:, 2], len(keys), min_points)
    beyond = False
    if crop_centre is not None:
        beyond = bool(np.any(np.abs(F - np.asarray(crop_centre, dtype=np.float64)) >= cube_mm / 2.0 - EDGE_MM))
    return Face(scan, seed, origin, n, u, v, float(bin_mm), int(len(F)), float(mad_sigma(uvh[:, 2])) * 1e3, beyond,
                foot[:, 0], foot[:, 1], h, uvh, np.asarray(index)[idx], (np.asarray(view_dir, float), np.asarray(view_up, float)))


@dataclass(frozen=True)
class Region:
    """Another scan's own pick of the face (Mark's pick on its points), in the face's u, v, h."""

    scan: str
    uvh: np.ndarray  # the pick's points: u, v, h above P (mm)
    index: np.ndarray  # their vertex numbers in the scan's source cloud
    mad_um: float  # their spread about the scan's own plane (1.4826 MAD)
    angle_deg: float  # its plane's normal from n
    seed_h_mm: float  # its seed's height above P


class RegionRefused(CalculationRefused):
    """Another scan's pick that is not taken as the face (the reason, for the legend and the status)."""


def scan_region(face: Face, points_reg: np.ndarray, index: np.ndarray, x, detection, *, scan: str,
                same_mm: float = SAME_FACE_MM, same_deg: float = SAME_FACE_DEG) -> Region:
    """Mark's pick on another scan's points (registered) from a seed on the face as gathered so far
    (``face``: the seed scan's pick, or the common face of the picks taken so far): of its points in the
    bins of that range and within ``same_mm`` of its P, the one nearest the pick x. Taken as the face when
    the pick's plane lies within ``same_deg`` of n; otherwise (no such seed, the pick fails)
    :class:`RegionRefused` with the reason. The pick's u, v, h are ``face``'s."""
    from cloudet.core.plane import mad_sigma
    from cloudet.core.picking import pick_plane_region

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


def region_in_face_frame(region: Region, src: Face, dst: Face) -> Region:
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


def common_face(base: Face, regions: dict, refused: dict | None = None, *, view_dir=None, view_up=None,
                min_points: int = MIN_POINTS) -> Face:
    """The face as every seeing scan alike sees it: the picks of all of them (``base``: the pick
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
    return bin_medians_dense(pos[keep], uvh[keep, 2], len(face.bins_i), min_points)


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
    keep = local_normals_ok_dense(uvh, np.array([0.0, 0.0, 1.0]), max_angle_deg)
    if with_bins:
        return uvh[keep], idx[keep], pos[keep]
    return uvh[keep], idx[keep]


def _bins_of(face: Face, uvh: np.ndarray, min_points: int, pos: np.ndarray | None = None) -> np.ndarray:
    if pos is None:
        grid, i0, j0 = _range_grid(face)
        pos = grid[np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64) - i0,
                   np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64) - j0]
    return bin_medians_dense(pos, uvh[:, 2], len(face.bins_i), min_points)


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
