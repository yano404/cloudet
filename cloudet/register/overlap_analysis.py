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

GUI-independent; ``cloudet check-overlap`` writes it as json, csv and a Markdown table.
"""

from __future__ import annotations

import csv

from cloudet.core.constants import MICRORADIANS_PER_RADIAN
from cloudet.core.covariance_numerics import largest_covariance_sigma
from cloudet.core.local_planes import local_planes
from cloudet.core.plane_geometry import mad_sigma, median_and_mad_sigma, plane_uv_basis
from cloudet.core.plyio import read_ply_xyz
from cloudet.core.voxel_index import group_voxels, voxel_coordinates
from cloudet.data.pose_files import load_pose_covariance
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.data.settings import load_settings
from cloudet.data.exports import export_directory, identified_export, json_export, publish_exports
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.core.pose_uncertainty import PoseCovariance, gap_pose_variance, relative_pose_covariance

__all__ = ["OverlapCell", "OverlapCheckOptions", "OverlapResult", "check_overlap", "check_overlap_points",
           "write_overlap"]


@dataclass(frozen=True)
class OverlapCell:
    """Signed differences and predicted uncertainties in one registered block."""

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
        """Express the median gap in units of the pose uncertainty."""
        return self.median_um / self.sigma_um if self.sigma_um > 0 else float("nan")

    @property
    def ratio_delta(self) -> float:
        """Express the median gap in units of pose and surface uncertainty."""
        return self.median_um / self.sigma_delta_um if self.sigma_delta_um > 0 else float("nan")


@dataclass
class OverlapResult:
    """The block measurements and summary of a registered scan pair."""

    a: str
    b: str
    cells: list[OverlapCell]
    summary: dict
    params: dict = field(default_factory=dict)

    def overlap_report_payload(self) -> dict:
        """Encode the per-cell overlap results and summary."""
        return {"a": self.a, "b": self.b, "params": self.params, "summary": self.summary,
                "cells": [{**asdict(c), "ratio": c.ratio, "ratio_delta": c.ratio_delta} for c in self.cells]}


def _canonical(n: np.ndarray) -> np.ndarray:
    k = int(np.argmax(np.abs(n)))
    return n if n[k] >= 0 else -n



@dataclass(frozen=True)
class OverlapCheckOptions:
    """Choose the sample support and surface error for the overlap check."""

    block_mm: float = 100.0
    overlap_mm: float = 3.0
    local_mm: float = 10.0
    min_points: int = 50
    min_local_points: int = 20
    max_rms_mm: float = 0.3
    max_angle_deg: float = 10.0
    min_local_planes: int = 5
    face_gap_surface_sigma_mm: float = 0.05


def check_overlap_points(
    a: str,
    b: str,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    pose: PoseCovariance,
    *,
    options: OverlapCheckOptions = OverlapCheckOptions(),
) -> OverlapResult:
    """Group signed point-to-plane gaps in the registered frame and estimate their uncertainty.

    Require planar patches with agreeing normals in both scans. Reject blocks
    supported by too few local planes of the reference scan.
    """
    reference_id, compared_id = a, b
    reference_points = np.asarray(pts_a, dtype=np.float64)
    compared_points = np.asarray(pts_b, dtype=np.float64)
    reference_rows, distances, normals, projected = _planar_overlap_samples(reference_points, compared_points, options)
    cells = []
    if len(projected):
        blocks = group_voxels(voxel_coordinates(projected, options.block_mm))
        order = np.argsort(blocks.membership, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(blocks.membership))]
        cos_max = np.cos(np.radians(options.max_angle_deg))
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rows = order[start:stop]
            if len(rows) < options.min_points:
                continue
            normal_scatter = normals[rows].T @ normals[rows]
            cell_normal = np.linalg.eigh(normal_scatter)[1][:, -1]
            cell_normal = cell_normal * np.sign(cell_normal[np.argmax(np.abs(cell_normal))])
            dots = normals[rows] @ cell_normal
            keep = np.abs(dots) >= cos_max
            if keep.sum() < options.min_points:
                continue
            signed = distances[rows][keep] * np.sign(dots[keep])
            median, spread = median_and_mad_sigma(signed)
            centre = projected[rows][keep].mean(axis=0)
            variance = gap_pose_variance(centre, centre, cell_normal, pose, compared_id, reference_id)
            reference_planes = int(np.unique(reference_rows[rows][keep]).size)
            if reference_planes < options.min_local_planes:
                continue
            cells.append(OverlapCell(
                tuple(map(float, centre)), tuple(map(float, cell_normal)), reference_planes, int(keep.sum()),
                median * 1e3, spread * 1e3, float(np.sqrt(variance)) * 1e3,
                float(np.sqrt(variance + 2 * options.face_gap_surface_sigma_mm ** 2)) * 1e3,
            ))
    params = {"block_mm": options.block_mm, "overlap_mm": options.overlap_mm, "local_mm": options.local_mm, "min_points": options.min_points,
              "max_rms_mm": options.max_rms_mm, "max_angle_deg": options.max_angle_deg, "min_local_planes": options.min_local_planes,
              "face_gap_surface_sigma_mm": options.face_gap_surface_sigma_mm}
    summary = _summary(cells, pose, reference_id, compared_id, options.face_gap_surface_sigma_mm)
    return OverlapResult(reference_id, compared_id, cells, summary, params)


def _planar_overlap_samples(reference, moving, options):
    """Project agreeing planar neighborhoods of the moving scan onto the reference planes."""
    if not len(reference) or not len(moving):
        return np.empty(0, dtype=np.intp), np.empty(0), np.empty((0, 3)), np.empty((0, 3))
    reference_groups, centers, normals, planar = local_planes(
        reference, options.local_mm, options.min_local_points, options.max_rms_mm,
    )
    moving_groups, _, moving_normals, moving_planar = local_planes(
        moving, options.local_mm, options.min_local_points, options.max_rms_mm,
    )
    corresponding = reference_groups.index.locate(moving_groups.index.coordinates)
    candidates = np.flatnonzero((corresponding >= 0) & planar[corresponding] & moving_planar)
    cosines = np.einsum("ij,ij->i", normals[corresponding[candidates]], moving_normals[candidates])
    match_cells = np.zeros(len(moving_planar), dtype=bool)
    match_cells[candidates] = np.abs(cosines) >= np.cos(np.radians(options.max_angle_deg))
    match = match_cells[moving_groups.membership]
    indices = corresponding[moving_groups.membership[match]]
    points = moving[match]
    distances = np.einsum("ij,ij->i", points - centers[indices], normals[indices])
    inside = np.abs(distances) <= options.overlap_mm
    reference_rows = indices[inside]
    closest = points[inside] - distances[inside, None] * normals[reference_rows]
    return reference_rows, distances[inside], normals[reference_rows], closest


def _summary(cells: list[OverlapCell], pose: PoseCovariance, reference_id: str, compared_id: str,
             face_gap_surface_sigma_mm: float = 0.0) -> dict:
    if not cells:
        return {"n_cells": 0}
    medians = np.array([cell.median_um for cell in cells])
    pose_ratios = np.abs(np.array([cell.ratio for cell in cells]))
    surface_ratios = np.abs(np.array([cell.ratio_delta for cell in cells]))
    sigmas = np.array([cell.sigma_um for cell in cells])
    summary = {
        "n_cells": len(cells),
        "median_um": float(np.median(medians)),
        "rms_um": float(np.sqrt(np.mean(medians ** 2))),
        "mean_sigma_um": float(np.mean(sigmas)),
        "ratio_abs_median": float(np.median(pose_ratios)),
        "ratio_abs_p90": float(np.percentile(pose_ratios, 90)),
        "ratio_abs_max": float(np.max(pose_ratios)),
        "frac_ratio_over_2": float(np.mean(pose_ratios > 2)),
        "frac_ratio_over_3": float(np.mean(pose_ratios > 3)),
        "ratio_delta_abs_median": float(np.median(surface_ratios)),
        "ratio_delta_abs_p90": float(np.percentile(surface_ratios, 90)),
        "frac_ratio_delta_over_3": float(np.mean(surface_ratios > 3)),
        "n_points_b": int(sum(cell.n_b for cell in cells)),
    }
    summary.update(_tilt(cells, pose, reference_id, compared_id, face_gap_surface_sigma_mm))
    return summary


def _tilt(cells: list[OverlapCell], pose: PoseCovariance, reference_id: str, compared_id: str,
          face_gap_surface_sigma_mm: float = 0.0) -> dict:
    """The cubes of the dominant orientation (normals within 10° of the most common one): their
    differences as offset + gu·u + gv·v over their in-plane positions; the tilt |(gu, gv)| (µrad)
    and its predicted 1σ (the same fit of the differences a relative twist of the scans gives)."""
    normals = np.array([cell.normal for cell in cells])
    votes = np.abs(normals @ normals.T) > np.cos(np.radians(10.0))
    dominant = int(np.argmax(votes.sum(axis=1)))
    selected = [index for index in range(len(cells)) if votes[dominant, index]]
    if len(selected) < 3:
        return {"tilt_cells": len(selected)}
    normal = _canonical(np.mean([normals[i] * np.sign(normals[i] @ normals[dominant]) for i in selected], axis=0))
    normal /= np.linalg.norm(normal)
    u, v = plane_uv_basis(normal, normalized=True)
    centers = np.array([cells[index].center for index in selected])
    center = centers.mean(axis=0)
    design = np.c_[np.ones(len(selected)), (centers - center) @ u, (centers - center) @ v]
    if np.linalg.matrix_rank(design) < 3:
        return {"tilt_cells": len(selected)}
    differences = np.array([cells[i].median_um * float(np.sign(np.asarray(cells[i].normal) @ normal))
                            for i in selected]) * 1e-3
    use = np.ones(len(selected), dtype=bool)
    for _ in range(3):  # robust: cubes off the fitted plane by > 3 × 1.4826 MAD are left out, then refit
        coefficients = np.linalg.lstsq(design[use], differences[use], rcond=None)[0]
        residuals = differences - design @ coefficients
        mad = mad_sigma(residuals[use])
        remaining = np.abs(residuals) <= max(3.0 * mad, 1e-6)
        if remaining.sum() < 3 or np.linalg.matrix_rank(design[remaining]) < 3 or (remaining == use).all():
            break
        use = remaining
    fit_design = design[use]
    # Use the same cutoff as the rank checks and the least-squares fit above.
    fit_weights = np.linalg.pinv(fit_design, rcond=np.finfo(fit_design.dtype).eps * max(fit_design.shape))
    coefficients = fit_weights @ differences[use]
    # A common normal makes each pose-induced gap affine in u and v. The full-rank
    # fit with an intercept recovers these slopes, while translation affects the intercept.
    tilt_derivative = np.column_stack((np.cross((u, v), normal), np.zeros((2, 3))))
    tilt_covariance = relative_pose_covariance(tilt_derivative, pose, reference_id, compared_id)
    tilt_weights = fit_weights[1:]
    surface_covariance = 2 * face_gap_surface_sigma_mm ** 2 * (tilt_weights @ tilt_weights.T)
    tilt_with_surface = tilt_covariance + surface_covariance
    return {
        "tilt_cells": int(use.sum()),
        "tilt_cells_left_out": int((~use).sum()),
        "tilt_normal": normal.tolist(),
        "tilt_urad": float(np.hypot(coefficients[1], coefficients[2])) * 1e6,
        "tilt_u_urad": float(coefficients[1]) * 1e6,
        "tilt_v_urad": float(coefficients[2]) * 1e6,
        "tilt_sigma_urad": largest_covariance_sigma(tilt_covariance) * MICRORADIANS_PER_RADIAN,
        "tilt_sigma_delta_urad": largest_covariance_sigma(tilt_with_surface) * MICRORADIANS_PER_RADIAN,
        "offset_um": float(coefficients[0]) * 1e6 * 1e-3,
    }


def _registered_cloud(root: Path, scan_id: str, pose: PoseCovariance) -> np.ndarray:
    scan = next(entry for entry in load_scans(root).scans if entry.id == scan_id)
    points = read_ply_xyz(resolve_cloud_path(root, scan))
    return transform_rows(pose.transforms[scan_id], points)


def check_overlap(root: str | Path, a: str, b: str, *, params=None, clouds: dict | None = None, **kw) -> OverlapResult:
    """The overlap check of scans ``a`` and ``b`` of a registered project (read only). ``params``:
    RegistrationParams (default: the project's; block_mm, overlap_mm); ``clouds``: registered-frame
    clouds already read, by scan id (filled with those read here)."""

    root = Path(root)
    reference_id, compared_id = a, b
    params = params or load_settings(root).registration
    pose = load_pose_covariance(root)
    clouds = {} if clouds is None else clouds
    for scan_id in (reference_id, compared_id):
        if scan_id not in pose.transforms:
            raise KeyError(f"{scan_id} has no registration (transforms.json)")
        if scan_id not in clouds:
            clouds[scan_id] = _registered_cloud(root, scan_id, pose)
    kw.setdefault("block_mm", float(params.face_gap_block_mm))
    kw.setdefault("overlap_mm", float(params.overlap_mm))
    kw.setdefault("face_gap_surface_sigma_mm", float(params.face_gap_surface_sigma_mm))
    return check_overlap_points(reference_id, compared_id, clouds[reference_id], clouds[compared_id], pose,
                                options=OverlapCheckOptions(**kw))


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
        exports.append(json_export(stem.with_suffix(".json"), "overlap", result.overlap_report_payload(), inputs=inputs))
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
    for result in results:
        summary = result.summary
        edge = summary.get("edge") or {}
        chi = (f"{edge['chi2'] / max(edge['dof'], 1):.2f}" if "chi2" in edge else ("not used" if edge else "—"))
        if not summary.get("n_cells"):
            lines.append(f"| {result.a}–{result.b} | {chi} | 0 | — | — | — | — | — | — | — | — | — |")
            continue
        tilt = f"{summary['tilt_urad']:.0f}" if "tilt_urad" in summary else "—"
        tilt_sigma = (f"{summary['tilt_sigma_urad']:.0f} ({summary['tilt_sigma_delta_urad']:.0f})"
                      if "tilt_sigma_urad" in summary else "—")
        lines.append(
            f"| {result.a}–{result.b} | {chi} | {summary['n_cells']} | {summary['median_um']:.0f} | {summary['rms_um']:.0f} | "
            f"{summary['mean_sigma_um']:.0f} | {summary['ratio_abs_median']:.2f} ({summary['ratio_abs_p90']:.1f}) | "
            f"{summary['frac_ratio_over_3'] * 100:.0f}% | {summary['ratio_delta_abs_median']:.2f} ({summary['ratio_delta_abs_p90']:.1f}) | "
            f"{summary['frac_ratio_delta_over_3'] * 100:.0f}% | {tilt} | {tilt_sigma} |"
        )
    return "\n".join(lines) + "\n"
