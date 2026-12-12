"""Where two registered scans overlap, how far apart their surfaces are (µm), against the predicted 1σ.

For a pair of scans (A, B) of a registered project (read only: the clouds, ``transforms.json`` and
``covariance.npz``; nothing is written or cached):

* both clouds are moved into the registered frame and cut into cubes of ``block_mm`` (the ICP
  block); in a cube with enough points of both, a local plane is fitted to A's points (PCA, then
  again on those within ``overlap_mm``: the ICP overlap radius). B's points within ``overlap_mm``
  of it are the overlap. Cubes where A is not planar (an edge or corner: too few of its points
  in the band, or their spread above ``max_spread_mm``) are left out;
* per cube: the median signed distance of B's points to A's plane (µm; the normal's sign is the
  convention of :class:`~cloudet.core.plane.Plane`), point counts, B's spread (1.4826 MAD), and the
  predicted 1σ of that distance from the two scans' pose covariance, blocks between them included
  (:func:`~cloudet.core.pose_uncertainty.gap_pose_variance` at the cube's centre); the ratio;
* summary: median and RMS of the cubes' differences, the tilt between the two surfaces (the
  differences of the cubes of the dominant orientation fitted as a linear function of their
  in-plane position) with its predicted 1σ (the same fit of the pose-induced differences), and the
  distribution of the ratio.

The section (:func:`section`) gives the original points of A and B in a slab ±``half_mm`` about a
line on the surface: along the line (mm) and along the local normal (µm) for a 2D plot.
GUI-independent; ``cloudet check-overlap`` writes it as json, csv and a Markdown table.
"""

from __future__ import annotations

import csv

from cloudet.data.exports import export_directory, identified_export, json_export, publish_exports
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.core.pose_uncertainty import PoseCovariance, gap_pose_variance

__all__ = ["OverlapCell", "OverlapResult", "check_overlap", "check_overlap_points", "local_planes", "section",
           "voxel_key", "write_overlap"]


@dataclass(frozen=True)
class OverlapCell:
    center: tuple  # registered frame (mm), on A's local plane
    normal: tuple
    n_a: int
    n_b: int
    median_um: float  # B's points from A's plane along the normal
    spread_um: float  # B's points' 1.4826 MAD about their median
    sigma_um: float  # predicted 1σ of the difference (the two scans' poses)
    sigma_delta_um: float = 0.0  # with each scan's surface error too: √(σ² + 2σ_surface²)

    @property
    def ratio(self) -> float:
        return self.median_um / self.sigma_um if self.sigma_um > 0 else float("nan")

    @property
    def ratio_delta(self) -> float:
        return self.median_um / self.sigma_delta_um if self.sigma_delta_um > 0 else float("nan")


@dataclass
class OverlapResult:
    a: str
    b: str
    cells: list[OverlapCell]
    summary: dict
    params: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"a": self.a, "b": self.b, "params": self.params, "summary": self.summary,
                "cells": [{**asdict(c), "ratio": c.ratio, "ratio_delta": c.ratio_delta} for c in self.cells]}


def _canonical(n: np.ndarray) -> np.ndarray:
    k = int(np.argmax(np.abs(n)))
    return n if n[k] >= 0 else -n


def _plane(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, _canonical(vt[2])


_NEIGHBOURS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T


def voxel_key(ijk: np.ndarray) -> np.ndarray:
    return (ijk[..., 0] * 1_000_003 + ijk[..., 1]) * 1_000_003 + ijk[..., 2]


def local_planes(pts: np.ndarray, local_mm: float, min_points: int, max_rms_mm: float):
    """A's local planes: per ``local_mm`` voxel, the plane of the points of it and its 26 neighbours
    (moment sums; a surface on a voxel's face is not cut in two). Returns the voxels' sorted keys,
    their centroids, normals (Plane's sign convention) and whether they are planar (enough points,
    rms about the plane ≤ ``max_rms_mm``)."""
    ijk = np.floor(pts / local_mm).astype(np.int64)
    key = voxel_key(ijk)
    keys, first, inv = np.unique(key, return_index=True, return_inverse=True)
    V = len(keys)
    n0 = np.bincount(inv, minlength=V).astype(np.float64)
    s1 = np.stack([np.bincount(inv, pts[:, k], minlength=V) for k in range(3)], axis=1)
    s2 = np.zeros((V, 3, 3))
    for a_ in range(3):
        for b_ in range(a_, 3):
            s2[:, a_, b_] = s2[:, b_, a_] = np.bincount(inv, pts[:, a_] * pts[:, b_], minlength=V)
    vijk = ijk[first]  # each voxel's index
    N0, S1, S2 = np.zeros(V), np.zeros((V, 3)), np.zeros((V, 3, 3))
    for off in _NEIGHBOURS:
        k = voxel_key(vijk + off)
        pos = np.clip(np.searchsorted(keys, k), 0, V - 1)
        hit = keys[pos] == k
        N0[hit] += n0[pos[hit]]
        S1[hit] += s1[pos[hit]]
        S2[hit] += s2[pos[hit]]
    c = S1 / N0[:, None]
    cov = S2 / N0[:, None, None] - c[:, :, None] * c[:, None, :]
    w, vec = np.linalg.eigh(cov)
    normal = vec[:, :, 0]
    big = np.argmax(np.abs(normal), axis=1)
    normal *= np.sign(normal[np.arange(V), big])[:, None]
    planar = (N0 >= min_points) & (np.sqrt(np.clip(w[:, 0], 0, None)) <= max_rms_mm)
    return keys, c, normal, planar


def check_overlap_points(a: str, b: str, pts_a: np.ndarray, pts_b: np.ndarray, pose: PoseCovariance, *,
                         block_mm: float = 100.0, overlap_mm: float = 3.0, local_mm: float = 10.0,
                         min_points: int = 50, min_local_points: int = 20, max_rms_mm: float = 0.3,
                         max_angle_deg: float = 10.0, min_local_planes: int = 5,
                         face_gap_surface_sigma_mm: float = 0.05) -> OverlapResult:
    """Group signed point-to-plane gaps in the registered frame and estimate their uncertainty.

    Require planar patches with agreeing normals in both scans. Reject blocks
    supported by too few local planes of the reference scan.
    """
    pts_a = np.asarray(pts_a, dtype=np.float64)
    pts_b = np.asarray(pts_b, dtype=np.float64)
    reference_rows, d, nrm, foot = _planar_overlap_samples(
        pts_a, pts_b, local_mm, min_local_points, max_rms_mm, max_angle_deg, overlap_mm)
    cells = []
    if len(foot):
        ck = voxel_key(np.floor(foot / block_mm).astype(np.int64))
        order = np.argsort(ck, kind="stable")
        ks = ck[order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        cos_max = np.cos(np.radians(max_angle_deg))
        for s0, s1 in zip(starts, np.r_[starts[1:], len(ks)]):
            idx = order[s0:s1]
            if len(idx) < min_points:
                continue
            M = nrm[idx].T @ nrm[idx]
            n_cell = np.linalg.eigh(M)[1][:, -1]
            n_cell = n_cell * np.sign(n_cell[np.argmax(np.abs(n_cell))])
            dots = nrm[idx] @ n_cell
            keep = np.abs(dots) >= cos_max
            if keep.sum() < min_points:
                continue
            dd = d[idx][keep] * np.sign(dots[keep])
            med = float(np.median(dd))
            spread = 1.4826 * float(np.median(np.abs(dd - med)))
            centre = foot[idx][keep].mean(axis=0)
            var = gap_pose_variance(centre, centre, n_cell, pose, b, a)
            n_a = int(np.unique(reference_rows[idx][keep]).size)  # A's local planes used
            if n_a < min_local_planes:
                continue
            cells.append(OverlapCell(tuple(map(float, centre)), tuple(map(float, n_cell)), n_a, int(keep.sum()),
                                     med * 1e3, spread * 1e3, float(np.sqrt(var)) * 1e3,
                                     float(np.sqrt(var + 2 * face_gap_surface_sigma_mm ** 2)) * 1e3))
    params = {"block_mm": block_mm, "overlap_mm": overlap_mm, "local_mm": local_mm, "min_points": min_points,
              "max_rms_mm": max_rms_mm, "max_angle_deg": max_angle_deg, "min_local_planes": min_local_planes,
              "face_gap_surface_sigma_mm": face_gap_surface_sigma_mm}
    return OverlapResult(a, b, cells, _summary(cells, pose, a, b, face_gap_surface_sigma_mm), params)


def _planar_overlap_samples(reference, moving, cell_mm, min_points, max_rms_mm, max_angle_deg, band_mm):
    """Project agreeing planar neighborhoods of the moving scan onto the reference planes."""
    keys, centers, normals, planar = local_planes(reference, cell_mm, min_points, max_rms_mm)
    moving_keys, _, moving_normals, moving_planar = local_planes(moving, cell_mm, min_points, max_rms_mm)
    keys_at_points = voxel_key(np.floor(moving / cell_mm).astype(np.int64))
    indices = np.clip(np.searchsorted(keys, keys_at_points), 0, len(keys) - 1)
    moving_indices = np.searchsorted(moving_keys, keys_at_points)
    cosines = np.einsum("ij,ij->i", normals[indices], moving_normals[moving_indices])
    facing = np.abs(cosines) >= np.cos(np.radians(max_angle_deg))
    match = (keys[indices] == keys_at_points) & planar[indices] & moving_planar[moving_indices] & facing
    indices = indices[match]
    points = moving[match]
    distances = np.einsum("ij,ij->i", points - centers[indices], normals[indices])
    inside = np.abs(distances) <= band_mm
    reference_rows = indices[inside]
    closest = points[inside] - distances[inside, None] * normals[reference_rows]
    return reference_rows, distances[inside], normals[reference_rows], closest


def _summary(cells: list[OverlapCell], pose: PoseCovariance, a: str, b: str, face_gap_surface_sigma_mm: float = 0.0) -> dict:
    if not cells:
        return {"n_cells": 0}
    d = np.array([c.median_um for c in cells])
    r = np.array([c.ratio for c in cells])
    rd = np.array([c.ratio_delta for c in cells])
    s = np.array([c.sigma_um for c in cells])
    out = {"n_cells": len(cells), "median_um": float(np.median(d)), "rms_um": float(np.sqrt(np.mean(d ** 2))),
           "mean_sigma_um": float(np.mean(s)), "ratio_abs_median": float(np.median(np.abs(r))),
           "ratio_abs_p90": float(np.percentile(np.abs(r), 90)), "ratio_abs_max": float(np.max(np.abs(r))),
           "frac_ratio_over_2": float(np.mean(np.abs(r) > 2)), "frac_ratio_over_3": float(np.mean(np.abs(r) > 3)),
           "ratio_delta_abs_median": float(np.median(np.abs(rd))), "ratio_delta_abs_p90": float(np.percentile(np.abs(rd), 90)),
           "frac_ratio_delta_over_3": float(np.mean(np.abs(rd) > 3)),
           "n_points_b": int(sum(c.n_b for c in cells))}
    out.update(_tilt(cells, pose, a, b, face_gap_surface_sigma_mm))
    return out


def _tilt(cells: list[OverlapCell], pose: PoseCovariance, a: str, b: str, face_gap_surface_sigma_mm: float = 0.0) -> dict:
    """The cubes of the dominant orientation (normals within 10° of the most common one): their
    differences as offset + gu·u + gv·v over their in-plane positions; the tilt |(gu, gv)| (µrad)
    and its predicted 1σ (the same fit of the differences a relative twist of the scans gives)."""
    N = np.array([c.normal for c in cells])
    votes = np.abs(N @ N.T) > np.cos(np.radians(10.0))
    k = int(np.argmax(votes.sum(axis=1)))
    sel = [i for i in range(len(cells)) if votes[k, i]]
    if len(sel) < 3:
        return {"tilt_cells": len(sel)}
    n0 = _canonical(np.mean([N[i] * np.sign(N[i] @ N[k]) for i in sel], axis=0))
    n0 /= np.linalg.norm(n0)
    u = np.cross(n0, [1.0, 0, 0] if abs(n0[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n0, u)
    C = np.array([cells[i].center for i in sel])
    c0 = C.mean(axis=0)
    X = np.c_[np.ones(len(sel)), (C - c0) @ u, (C - c0) @ v]
    if np.linalg.matrix_rank(X) < 3:
        return {"tilt_cells": len(sel)}
    d = np.array([cells[i].median_um * float(np.sign(np.asarray(cells[i].normal) @ n0)) for i in sel]) * 1e-3
    use = np.ones(len(sel), dtype=bool)
    for _ in range(3):  # robust: cubes off the fitted plane by > 3 × 1.4826 MAD are left out, then refit
        coef = np.linalg.lstsq(X[use], d[use], rcond=None)[0]
        r = d - X @ coef
        mad = 1.4826 * float(np.median(np.abs(r[use] - np.median(r[use]))))
        new = np.abs(r) <= max(3.0 * mad, 1e-6)
        if new.sum() < 3 or np.linalg.matrix_rank(X[new]) < 3 or (new == use).all():
            break
        use = new
    X, C, d = X[use], C[use], d[use]
    L = np.linalg.pinv(X)
    coef = L @ d
    # pose-induced differences of the cubes: j_k (ξ_B − ξ_A), j_k = [(c_k − o) × n0, n0]
    o = pose.origin
    J = np.array([np.r_[np.cross(c - o, n0), n0] for c in C])
    from cloudet.core.pose_uncertainty import scan_block

    Q = scan_block(pose, a, a) + scan_block(pose, b, b) - scan_block(pose, a, b) - scan_block(pose, b, a)
    Cd = J @ Q @ J.T
    Cg = (L @ Cd @ L.T)[1:, 1:]
    Cgd = (L @ (Cd + 2 * face_gap_surface_sigma_mm ** 2 * np.eye(len(Cd))) @ L.T)[1:, 1:]  # each cube's surface error too
    return {"tilt_cells": int(use.sum()), "tilt_cells_left_out": int((~use).sum()), "tilt_normal": n0.tolist(), "tilt_urad": float(np.hypot(coef[1], coef[2])) * 1e6,
            "tilt_u_urad": float(coef[1]) * 1e6, "tilt_v_urad": float(coef[2]) * 1e6,
            "tilt_sigma_urad": float(np.sqrt(max(np.linalg.eigvalsh(Cg).max(), 0.0))) * 1e6,
            "tilt_sigma_delta_urad": float(np.sqrt(max(np.linalg.eigvalsh(Cgd).max(), 0.0))) * 1e6,
            "offset_um": float(coef[0]) * 1e6 * 1e-3}


def _registered_cloud(root: Path, scan_id: str, pose: PoseCovariance) -> np.ndarray:
    from cloudet.core.plyio import read_ply_xyz
    from cloudet.data.scans import load_scans, resolve_cloud_path

    scan = next(s for s in load_scans(root).scans if s.id == scan_id)
    pts = read_ply_xyz(resolve_cloud_path(root, scan))
    T = pose.transforms[scan_id]
    return transform_rows(T, pts)


def check_overlap(root: str | Path, a: str, b: str, *, params=None, clouds: dict | None = None, **kw) -> OverlapResult:
    """The overlap check of scans ``a`` and ``b`` of a registered project (read only). ``params``:
    RegistrationParams (default: the project's; block_mm, overlap_mm); ``clouds``: registered-frame
    clouds already read, by scan id (filled with those read here)."""
    from cloudet.data.settings import load_settings
    from cloudet.data.pose_files import load_pose_covariance

    root = Path(root)
    params = params or load_settings(root).registration
    pose = load_pose_covariance(root)
    clouds = {} if clouds is None else clouds
    for s in (a, b):
        if s not in pose.transforms:
            raise KeyError(f"{s} has no registration (transforms.json)")
        if s not in clouds:
            clouds[s] = _registered_cloud(root, s, pose)
    kw.setdefault("block_mm", float(params.face_gap_block_mm))
    kw.setdefault("overlap_mm", float(params.overlap_mm))
    kw.setdefault("face_gap_surface_sigma_mm", float(params.face_gap_surface_sigma_mm))
    return check_overlap_points(a, b, clouds[a], clouds[b], pose, **kw)


def section(pts_a: np.ndarray, pts_b: np.ndarray, p0, direction, normal, *, length_mm: float = 300.0,
            half_mm: float = 1.0, band_mm: float = 3.0) -> dict:
    """Points of A and B (registered frame, original resolution) in the slab ±``half_mm`` about the
    plane through ``p0`` spanned by ``direction`` (along the surface) and ``normal``, within
    ±``length_mm``/2 along the line and ``band_mm`` of the surface: ``{"a": (s_mm, h_um), "b": ...}``
    with s along the line and h along the normal from the plane through ``p0`` normal to ``normal``."""
    p0 = np.asarray(p0, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    d = np.asarray(direction, dtype=np.float64)
    d = d - (d @ n) * n
    d = d / np.linalg.norm(d)
    w = np.cross(n, d)
    out = {}
    for name, pts in (("a", pts_a), ("b", pts_b)):
        q = np.asarray(pts, dtype=np.float64) - p0
        s, h, off = q @ d, q @ n, q @ w
        m = (np.abs(off) <= half_mm) & (np.abs(s) <= length_mm / 2) & (np.abs(h) <= band_mm)
        out[name] = (s[m], h[m] * 1e3)
    return out


_OVERLAP_COLUMNS = ("x_mm", "y_mm", "z_mm", "nx", "ny", "nz", "n_a", "n_b", "median_um", "spread_um",
                    "sigma_um", "ratio", "sigma_delta_um", "ratio_delta")


def _write_overlap_csv(result, destination):
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(_OVERLAP_COLUMNS)
        for cell in result.cells:
            writer.writerow([*(f"{value:.3f}" for value in cell.center), *(f"{value:.5f}" for value in cell.normal),
                             cell.n_a, cell.n_b, f"{cell.median_um:.1f}", f"{cell.spread_um:.1f}",
                             f"{cell.sigma_um:.1f}", f"{cell.ratio:.2f}", f"{cell.sigma_delta_um:.1f}", f"{cell.ratio_delta:.2f}"])


def write_overlap(results: list[OverlapResult], out_dir: str | Path, *, project, inputs=()) -> list[Path]:
    """Publish the measured overlap cells and a summary without replacing project data."""
    output = export_directory(out_dir, project)
    exports = []
    for result in results:
        stem = output / f"overlap_{result.a}_{result.b}"
        exports.append(json_export(stem.with_suffix(".json"), "overlap", result.to_json(), inputs=inputs))
        exports.append(identified_export(stem.with_suffix(".csv"), partial(_write_overlap_csv, result),
                                         prefix=",".join(_OVERLAP_COLUMNS).encode("ascii")))
    summary = _overlap_summary(results)
    exports.append(identified_export(output / "summary.md", lambda path: path.write_text(summary, encoding="utf-8"),
                                     prefix=b"| pair | edge "))
    return list(publish_exports(exports, project=project, inputs=inputs))


def _overlap_summary(results):
    lines = ["| pair | edge χ²/dof | cells | median µm | RMS µm | mean σ µm | |ratio| median (p90) | >3σ | "
             "|ratio| with surface error median (p90) | >3σ with surface error | tilt µrad | tilt σ µrad (with surface error) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r.summary
        e = s.get("edge") or {}
        chi = (f"{e['chi2'] / max(e['dof'], 1):.2f}" if "chi2" in e else ("not used" if e else "—"))
        if not s.get("n_cells"):
            lines.append(f"| {r.a}–{r.b} | {chi} | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        tilt = f"{s['tilt_urad']:.0f}" if "tilt_urad" in s else "—"
        tsig = (f"{s['tilt_sigma_urad']:.0f} ({s['tilt_sigma_delta_urad']:.0f})" if "tilt_sigma_urad" in s else "—")
        lines.append(f"| {r.a}–{r.b} | {chi} | {s['n_cells']} | {s['median_um']:.0f} | {s['rms_um']:.0f} | "
                     f"{s['mean_sigma_um']:.0f} | {s['ratio_abs_median']:.2f} ({s['ratio_abs_p90']:.1f}) | "
                     f"{s['frac_ratio_over_3'] * 100:.0f}% | {s['ratio_delta_abs_median']:.2f} ({s['ratio_delta_abs_p90']:.1f}) | "
                     f"{s['frac_ratio_delta_over_3'] * 100:.0f}% | {tilt} | {tsig} |")
    return "\n".join(lines) + "\n"
