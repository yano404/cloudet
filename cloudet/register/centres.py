"""The two sticker centres against photogrammetry (``cloudet photogrammetry <project> compare-centres``).

Every exported sticker observation has two silver-dot points: the rim fit's
(``xyz``, the one the registration uses) and Detect's independent centre
(``xyz_detect``, see :mod:`cloudet.data.markers`). Photogrammetry
measures the same point, so it decides which centre is right. For the
observations of matched stickers that have both points, each method's
difference from the photogrammetry point is split into the part along the
sticker's normal and the part in its face, two ways:

* **per scan** (independent of the registration): in each scan with 4+
  matched stickers, the photogrammetry points fitted rigidly (scale fixed
  to the matching's) to that scan's sticker points, each point left out of
  its own fit. It shows errors that vary from sticker to
  sticker; a shift common to a scan's stickers is absorbed.
* **common frame**: the sticker points moved by the cones + edges
  registration (adjusted here without stickers and photogrammetry, so it
  favours neither method), the photogrammetry fitted to them by one
  similarity per method. It also shows a shift common to a scan (its mean
  residual), within that registration's pose 1σ. When cones and edges do
  not link every scan, this part is left out (said) and the per-scan one
  stays.

The matches are checked against the points and stickers as Adjust checks
them (:func:`cloudet.register.photo_matching.checked_pairs`).

Read only; nothing is saved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cloudet.data.markers import MarkerSet, load_markers
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.photo_matches import checked_pairs, load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.core.plane_geometry import split_normal_component
from cloudet.core.se3 import rotate_vector, transform_point
from cloudet.register import adjust as adjustment_solver
from cloudet.register.adjustment_inputs import accepted_edges, exclusions_for, held_classes
from cloudet.register.adjustment_types import AdjustOptions
from cloudet.register.overlaps import load_edges
from cloudet.register.photo_matching import fit_similarity

__all__ = ["METHODS", "CentreComparison", "compare_centres", "format_comparison"]

METHODS = ("rim", "detect")


@dataclass
class CentreComparison:
    rows: list[dict] = field(default_factory=list)      # per observation and way: residuals of both methods
    per_scan: dict = field(default_factory=dict)        # scan -> {n, loo, rim/detect: {normal_rms_um, face_rms_um}}
    common: dict = field(default_factory=dict)          # rim/detect: {normal_rms_um, face_rms_um, scale}
    common_scans: dict = field(default_factory=dict)    # scan -> {pose_sigma_um, rim/detect: mean residual um}
    left_out: list[str] = field(default_factory=list)   # why observations are not compared
    scale: float = 1.0

    def centre_comparison_payload(self) -> dict:
        """Encode the two sticker-centre estimates and their residuals."""
        return {"scale": self.scale, "per_scan": self.per_scan, "common": self.common,
                "common_scans": self.common_scans, "left_out": self.left_out, "rows": self.rows}


def _residual_magnitudes(displacement: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
    signed, tangent = split_normal_component(displacement, normal)
    return float(signed), float(np.linalg.norm(tangent))


def _rms(values_mm) -> float | None:
    values_mm = np.asarray(values_mm, dtype=np.float64)
    return float(np.sqrt(np.mean(values_mm ** 2))) * 1e3 if len(values_mm) else None


def _cones_edges(root: Path, params, markers):
    """Transforms and per-scan pose 1σ (µm) of the adjustment from cones and
    accepted edges only."""
    scans = load_scans(root)
    edges = load_edges(root, scans)
    used_overlaps, _status = accepted_edges(edges, params, exclusions=exclusions_for(root))
    cones = MarkerSet(
        [observation for observation in markers.observations if observation.kind != "sticker"],
        sigma_mm=markers.sigma_mm,
    )
    adjustment = adjustment_solver.adjust(
        scans, resolve_position_cones(cones, scans), used_overlaps,
        options=AdjustOptions(centers=(edges.centers if edges else None) or None,
                              variance_components=params.variance_components, fixed_variance=held_classes(params)),
    )
    pose_uncertainty = {
        scan_id: diagnostics.translation_std_max_mm * 1e3
        for scan_id, diagnostics in adjustment.scans.items()
    }
    return adjustment.transforms, pose_uncertainty


def compare_centres(root: str | Path, params=None) -> CentreComparison:
    """See the module docstring. Needs ``photogrammetry.json`` and its
    matches, and markers.json written with Detect's centres."""
    root = Path(root)
    params = params or load_settings(root).registration
    markers = load_markers(root)
    points, matches = load_photogrammetry(root), load_matches(root)
    if markers is None:
        raise FileNotFoundError(f"no markers.json in {root}")
    if points is None or matches is None:
        raise FileNotFoundError("no photogrammetry points or matches (cloudet photogrammetry import / match first)")
    photo_of = {
        marker: np.asarray(point.xyz, dtype=np.float64)
        for point, marker, _note in checked_pairs(points, matches, markers)
    }
    report = CentreComparison(scale=float(matches.similarity.scale))
    observations = []
    for observation in markers.observations:
        if (observation.kind != "sticker" or not observation.use
                or observation.normal is None or observation.marker not in photo_of):
            continue
        if observation.xyz_detect is None:
            report.left_out.append(
                f"{observation.scan} {observation.marker}: no Detect centre (Detect found no raised disc, or one more "
                "than 1 mm away: another edge's; or measured before the rim check kept it)"
            )
            continue
        observations.append(observation)
    if not observations:
        raise ValueError("no matched sticker observation has both centres")

    _compare_per_scan(report, observations, photo_of)

    # common frame: cones + edges registration, one similarity per method (its failure leaves the per-scan part)
    try:
        transforms, pose_sigma = _cones_edges(root, params, markers)
    except ValueError as e:
        report.left_out.append(f"common frame: no cones + edges registration ({e})")
        return report
    registered_observations = [observation for observation in observations if observation.scan in transforms]
    try:
        _common_frame(
            report, registered_observations, transforms, pose_sigma, photo_of,
            fixed_scale=bool(params.photogrammetry_fixed_scale),
        )
    except ValueError as e:
        report.common, report.common_scans = {}, {}
        report.rows = [row for row in report.rows if row["way"] != "common frame"]
        report.left_out.append(f"common frame: {e}")
    return report


def _centre_points(observations, method):
    return np.array([row.xyz if method == "rim" else row.xyz_detect for row in observations], dtype=np.float64)


def _compare_per_scan(report, observations, photo_of):
    """Compare centers with each point left out of its scan's own rigid fit."""
    for scan in dict.fromkeys(row.scan for row in observations):
        measured = [row for row in observations if row.scan == scan]
        if len(measured) < 4:
            report.left_out.append(f"{scan}: {len(measured)} matched sticker(s); a scan's own fit with each point left "
                                   "out needs 4")
            continue
        coordinates = report.scale * np.array([photo_of[row.marker] for row in measured])
        residuals = {}
        try:
            for method in METHODS:
                points = _centre_points(measured, method)
                delta = np.zeros_like(points)
                for index in range(len(measured)):
                    keep = [other for other in range(len(measured)) if other != index]
                    fit = fit_similarity(coordinates[keep], points[keep], fixed_scale=True)
                    delta[index] = points[index] - fit.apply(coordinates[index])
                residuals[method] = delta
        except ValueError as error:
            report.left_out.append(f"{scan}: {error}")
            continue
        summary = {"n": len(measured), "loo": True}
        for method in METHODS:
            components = [_residual_magnitudes(delta, np.asarray(row.normal)) for delta, row in zip(residuals[method], measured)]
            summary[method] = {
                "normal_rms_um": _rms([normal for normal, _ in components]),
                "face_rms_um": _rms([face for _, face in components]),
            }
            for row, (normal, face) in zip(measured, components):
                report.rows.append({"way": "per scan", "scan": scan, "marker": row.marker, "method": method,
                                    "normal_um": normal * 1e3, "face_um": face * 1e3})
        report.per_scan[scan] = summary


def _common_frame(report, observations, transforms, pose_sigma, photo_of, *, fixed_scale) -> None:
    """Compare sticker centres placed by the cone-and-overlap registration."""
    if len({observation.marker for observation in observations}) >= 3:
        photo_points = np.array([photo_of[observation.marker] for observation in observations])
        normals = np.array([
            rotate_vector(transforms[observation.scan], np.asarray(observation.normal))
            for observation in observations
        ])
        for method in METHODS:
            placed_centres = np.array([
                transform_point(transforms[observation.scan], point)
                for observation, point in zip(observations, _centre_points(observations, method))
            ])
            similarity = fit_similarity(photo_points, placed_centres, fixed_scale=fixed_scale)
            residuals = placed_centres - similarity.apply(photo_points)
            components = [_residual_magnitudes(residual, normal) for residual, normal in zip(residuals, normals)]
            report.common[method] = {
                "n": len(observations), "scale": similarity.scale,
                "normal_rms_um": _rms([normal for normal, _ in components]),
                "face_rms_um": _rms([face for _, face in components]),
            }
            for observation, residual, (normal, tangent) in zip(observations, residuals, components):
                report.rows.append({
                    "way": "common frame", "scan": observation.scan, "marker": observation.marker, "method": method,
                    "normal_um": normal * 1e3, "face_um": tangent * 1e3,
                })
                scan_statistics = report.common_scans.setdefault(
                    observation.scan, {"n": 0, "pose_sigma_um": pose_sigma.get(observation.scan)},
                )
                scan_statistics.setdefault(f"_{method}", []).append(residual)
        for scan_statistics in report.common_scans.values():
            for method in METHODS:
                scan_residuals = np.array(scan_statistics.pop(f"_{method}"))
                scan_statistics["n"] = len(scan_residuals)
                scan_statistics[method] = {"mean_um": float(np.linalg.norm(scan_residuals.mean(axis=0))) * 1e3}
    else:
        report.left_out.append("common frame: fewer than 3 matched stickers in registered scans")


def format_comparison(c: CentreComparison) -> str:
    """The comparison as text (every scan; the rows are in the JSON)."""
    comparison = c
    lines = [f"Sticker centres vs photogrammetry (scale {comparison.scale:.6f}); RMS normal / in the face, um", ""]
    lines.append("Per scan (rigid fit to the scan's stickers, each point left out of its own fit)")
    residual_totals = {method: ([], []) for method in METHODS}
    for scan_id, statistics in comparison.per_scan.items():
        lines.append(f"   {scan_id:10s} n={statistics['n']:3d}  "
                 + "  ".join(f"{method}: {statistics[method]['normal_rms_um']:4.0f} / {statistics[method]['face_rms_um']:4.0f}" for method in METHODS))
    for row in comparison.rows:
        if row["way"] == "per scan":
            residual_totals[row["method"]][0].append(row["normal_um"] / 1e3)
            residual_totals[row["method"]][1].append(row["face_um"] / 1e3)
    if comparison.per_scan:
        lines.append("   all        " + "  ".join(f"{method}: {_rms(residual_totals[method][0]):4.0f} / {_rms(residual_totals[method][1]):4.0f}" for method in METHODS))
    lines += ["", "Common frame (cones + edges registration, one similarity per method)"]
    if comparison.common:
        lines.append("   all        " + "  ".join(f"{method}: {comparison.common[method]['normal_rms_um']:4.0f} / {comparison.common[method]['face_rms_um']:4.0f}"
                                          for method in METHODS))
        lines.append("   mean residual per scan (the shift common to its stickers) vs the scan's pose 1σ:")
        for scan_id, statistics in comparison.common_scans.items():
            pose_note = "" if statistics["pose_sigma_um"] is None else f"  pose 1σ {statistics['pose_sigma_um']:.0f}"
            lines.append(f"   {scan_id:10s} n={statistics['n']:3d}  " + "  ".join(f"{method}: {statistics[method]['mean_um']:4.0f}" for method in METHODS) + pose_note)
    for warning in comparison.left_out:
        lines.append(f"   left out: {warning}")
    return "\n".join(lines) + "\n"
