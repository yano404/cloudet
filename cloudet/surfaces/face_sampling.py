"""Identify the regions of a face visible in registered scans."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from cloudet.core.local_planes import local_planes, voxel_key
from cloudet.core.picking import pick_plane_region
from cloudet.core.plane import mad_sigma, robust_fit_plane
from cloudet.core.plane_geometry import inplane_basis
from cloudet.core.surface_sections import bin_medians_dense
from cloudet.core.calculation_errors import DegenerateGeometry, SurfaceExtractionRefused
from cloudet.surfaces.constants import (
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


def local_normals_exact(points: np.ndarray, face_normal: np.ndarray, max_angle_deg: float) -> np.ndarray:
    """Check whether each point's voxel neighbourhood faces the target plane."""
    if not len(points):
        return np.zeros(0, dtype=bool)
    keys, _, normals, planar = local_planes(points, PLANE_NORMAL_CELL_MM, PLANE_NORMAL_MIN_POINTS, PLANE_NORMAL_RMS_MM)
    point_keys = voxel_key(np.floor(points / PLANE_NORMAL_CELL_MM).astype(np.int64))
    cells = np.searchsorted(keys, point_keys)
    return planar[cells] & (np.abs(normals[cells] @ face_normal) >= np.cos(np.radians(max_angle_deg)))


def local_normals_ok_dense(points: np.ndarray, face_normal: np.ndarray, max_angle_deg: float, *,
                            local_mm: float = PLANE_NORMAL_CELL_MM, min_points: int = PLANE_NORMAL_MIN_POINTS,
                            max_rms_mm: float = PLANE_NORMAL_RMS_MM) -> np.ndarray:
    """Apply the local plane test using a dense grid when the voxel box fits."""
    if not len(points):
        return np.zeros(0, dtype=bool)
    indices = np.floor(points / local_mm).astype(np.int64)
    grid_start = indices.min(axis=0) - 1
    indices -= grid_start
    dimensions = indices.max(axis=0) + 2
    grid_size = int(np.prod(dimensions))
    if grid_size > DENSE_NORMAL_MAX_CELLS:
        return local_normals_exact(points, face_normal, max_angle_deg)
    point_cells = (indices[:, 0] * dimensions[1] + indices[:, 1]) * dimensions[2] + indices[:, 2]
    cell_counts = np.bincount(point_cells, minlength=grid_size).astype(np.float64)
    occupied = np.flatnonzero(cell_counts)
    cell_sums = [np.bincount(point_cells, points[:, axis], minlength=grid_size) for axis in range(3)]
    cell_products = {
        (i, j): np.bincount(point_cells, points[:, i] * points[:, j], minlength=grid_size)
        for i in range(3) for j in range(i, 3)
    }
    occupied_count = len(occupied)
    counts = np.zeros(occupied_count)
    sums = np.zeros((occupied_count, 3))
    products = np.zeros((occupied_count, 3, 3))
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                neighbours = occupied + (di * dimensions[1] + dj) * dimensions[2] + dk  # padding keeps neighbours inside
                counts += cell_counts[neighbours]
                for axis in range(3):
                    sums[:, axis] += cell_sums[axis][neighbours]
                for (i, j), values in cell_products.items():
                    products[:, i, j] += values[neighbours]
    for i in range(3):
        for j in range(i + 1, 3):
            products[:, j, i] = products[:, i, j]
    centres = sums / counts[:, None]
    covariance = products / counts[:, None, None] - centres[:, :, None] * centres[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    planar = (counts >= min_points) & (np.sqrt(np.clip(eigenvalues[:, 0], 0, None)) <= max_rms_mm)
    local_normals = eigenvectors[:, :, 0]
    lookup = np.zeros(grid_size, dtype=bool)
    lookup[occupied] = planar & (np.abs(local_normals @ face_normal) >= np.cos(np.radians(max_angle_deg)))
    return lookup[point_cells]


def _range_grid(face) -> tuple[np.ndarray, int, int]:
    """The range as a dense grid: (grid[i − i0, j − j0] = position of the bin in face.bins, else −1; i0; j0)."""
    i0, j0 = int(face.bins_i.min()), int(face.bins_j.min())
    grid = np.full((int(face.bins_i.max()) - i0 + 1, int(face.bins_j.max()) - j0 + 1), -1, dtype=np.int64)
    grid[face.bins_i - i0, face.bins_j - j0] = np.arange(len(face.bins_i))
    return grid, i0, j0


@dataclass(frozen=True)
class OverlapFaceSamples:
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
    base: "OverlapFaceSamples | None" = None
    cube_mm: float = 1500.0  # the cube the seed scan's pick was read in (a face reused is read in the same; review 5)
    # A cylinder is unrolled with u along its circumference, v along its axis, and h positive outward.
    surface: str = "plane"
    radius_mm: float = 0.0
    compute_backend: str | None = None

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


def view_axes(normal, view_dir, view_up):
    """Orient the face normal and tangent axes to the view."""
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
    length = np.linalg.norm(u)
    if length < 1e-9:
        u, v = inplane_basis(n)
        return n, u, v
    u = u / length
    return n, u, np.cross(n, u)


def pick_face(points_reg: np.ndarray, index: np.ndarray, x, view_dir, view_up, detection, *, scan: str,
              crop_centre=None, cube_mm: float = CUBE_MM, bin_mm: float = BIN_MM,
              min_points: int = MIN_POINTS) -> OverlapFaceSamples:
    """Mark's pick on S's points (registered frame; ``index``: their vertex numbers) at x, then the
    range and h_S (§3). A pick without a usable region raises SurfaceExtractionRefused."""
    P = np.asarray(points_reg, dtype=np.float64)
    if not len(P):
        raise SurfaceExtractionRefused("no point of this scan here")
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
        raise SurfaceExtractionRefused(
            f"could not extract a face ({len(nb)} points near the pick, fewer than {int(det.min_neighbor_points)})"
        )
    try:
        idx, plane = pick_plane_region(P, seed, nb, det, compute_backend=det.compute_backend)
    except (SurfaceExtractionRefused, DegenerateGeometry) as error:
        raise SurfaceExtractionRefused(f"could not extract a face ({error})") from error
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) < int(det.min_neighbor_points):
        raise SurfaceExtractionRefused(f"could not extract a face ({len(idx)} points)")
    F = P[idx]
    n0 = np.asarray(plane.normal, dtype=np.float64)
    n0 = n0 / np.linalg.norm(n0)
    origin = seed - (float(seed @ n0) + float(plane.d) / float(np.linalg.norm(plane.normal))) * n0  # the seed's foot on P
    n, u, v = view_axes(n0, view_dir, view_up)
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
    return OverlapFaceSamples(scan, seed, origin, n, u, v, float(bin_mm), int(len(F)), float(mad_sigma(uvh[:, 2])) * 1e3, beyond,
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


class RegionRefused(SurfaceExtractionRefused):
    """Another scan's pick that is not taken as the face (the reason, for the legend and the status)."""


def scan_region(face: OverlapFaceSamples, points_reg: np.ndarray, index: np.ndarray, x, detection, *, scan: str,
                same_mm: float = SAME_FACE_MM, same_deg: float = SAME_FACE_DEG) -> Region:
    """Mark's pick on another scan's points (registered) from a seed on the face as gathered so far
    (``face``: the seed scan's pick, or the common face of the picks taken so far): of its points in the
    bins of that range and within ``same_mm`` of its P, the one nearest the pick x. Taken as the face when
    the pick's plane lies within ``same_deg`` of n; otherwise (no such seed, the pick fails)
    :class:`RegionRefused` with the reason. The pick's u, v, h are ``face``'s."""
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
        idx, plane = pick_plane_region(P, seed, nb, detection, compute_backend=detection.compute_backend)
    except (SurfaceExtractionRefused, DegenerateGeometry) as error:
        raise RegionRefused(f"the pick failed ({error})") from error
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


def _reframe(uvh: np.ndarray, src: OverlapFaceSamples, dst: OverlapFaceSamples) -> np.ndarray:
    """Points given in ``src``'s u, v, h, in ``dst``'s."""
    uvh = np.asarray(uvh, dtype=np.float64)
    r = src.to_world(uvh[:, 0], uvh[:, 1], uvh[:, 2]) - dst.origin
    return np.c_[r @ dst.u, r @ dst.v, r @ dst.n]


def region_in_face_frame(region: Region, src: OverlapFaceSamples, dst: OverlapFaceSamples) -> Region:
    return Region(region.scan, _reframe(region.uvh, src, dst), region.index, region.mad_um, region.angle_deg,
                  region.seed_h_mm)


def region_size(face: OverlapFaceSamples, scan: str, n_points: int, mad_um: float) -> dict:
    """A pick's size in the range (its bins, points) and its spread about its own plane."""
    m = face.owners.get(scan)
    return {"bins": int(np.count_nonzero(m)) if m is not None else int(len(face.bins_i)), "points": int(n_points),
            "mad_um": float(mad_um)}


def _positions(face: OverlapFaceSamples, uvh: np.ndarray) -> np.ndarray:
    """Each point's bin (its position in face.bins), −1 outside the range."""
    grid, i0, j0 = _range_grid(face)
    i = np.floor(uvh[:, 0] / face.bin_mm).astype(np.int64) - i0
    j = np.floor(uvh[:, 1] / face.bin_mm).astype(np.int64) - j0
    ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    pos = np.full(len(i), -1, dtype=np.int64)
    pos[ok] = grid[i[ok], j[ok]]
    return pos


def scan_heights(face: OverlapFaceSamples, uvh: np.ndarray, min_points: int = MIN_POINTS) -> np.ndarray:
    """A scan's height per range bin: the median of its points' h (nan with fewer than ``min_points``)."""
    pos = _positions(face, uvh)
    keep = pos >= 0
    return bin_medians_dense(pos[keep], uvh[keep, 2], len(face.bins_i), min_points)


def band_points(face: OverlapFaceSamples, points_reg: np.ndarray, index: np.ndarray, *, band_mm: float = BAND_MM,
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


def scan_plane(uvh: np.ndarray) -> tuple[np.ndarray, float] | None:
    """One scan's points on the face (u, v, h) fitted robustly (Mark's fit: refit on the points within
    3 × 1.4826 MAD until stable): its unit normal (+h side) and its height at u = v = 0, in the face's
    coordinates; None with too few points."""
    if len(uvh) < MEAN_PLANE_MIN_POINTS:
        return None
    pl = robust_fit_plane(np.asarray(uvh, dtype=np.float64)).plane
    nrm = np.asarray(pl.normal, dtype=np.float64)
    k = float(np.linalg.norm(nrm))
    nrm, d = nrm / k, float(pl.d) / k
    if nrm[2] < 0:
        nrm, d = -nrm, -d
    return nrm, -d / nrm[2]


def datum_words(face: OverlapFaceSamples, short: bool = False) -> str:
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


def seen_count(face: OverlapFaceSamples, points_reg: np.ndarray, *, band_mm: float = BAND_MM,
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
