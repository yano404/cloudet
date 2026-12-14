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

Load the solver and matching routines only when comparing the two sticker centres.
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


def _rms(v) -> float | None:
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean(v ** 2))) * 1e3 if len(v) else None


def _cones_edges(root: Path, params, markers):
    """Transforms and per-scan pose 1σ (µm) of the adjustment from cones and
    accepted edges only."""
    from cloudet.register.adjust import AdjustOptions, adjust
    from cloudet.register.adjustment_inputs import accepted_edges, exclusions_for, held_classes
    from cloudet.register.overlaps import load_edges

    scans = load_scans(root)
    edges = load_edges(root, scans)
    use, _status = accepted_edges(edges, params, exclusions=exclusions_for(root))
    cones = MarkerSet([o for o in markers.observations if o.kind != "sticker"], sigma_mm=markers.sigma_mm)
    a = adjust(scans, resolve_position_cones(cones, scans), use, options=AdjustOptions(centers=(edges.centers if edges else None) or None,
               variance_components=params.variance_components, fixed_variance=held_classes(params)))
    return a.transforms, {s: d.translation_std_max_mm * 1e3 for s, d in a.scans.items()}


def compare_centres(root: str | Path, params=None) -> CentreComparison:
    """See the module docstring. Needs ``photogrammetry.json`` and its
    matches, and markers.json written with Detect's centres."""
    from cloudet.register.photo_matching import fit_similarity

    root = Path(root)
    params = params or load_settings(root).registration
    markers = load_markers(root)
    points, matches = load_photogrammetry(root), load_matches(root)
    if markers is None:
        raise FileNotFoundError(f"no markers.json in {root}")
    if points is None or matches is None:
        raise FileNotFoundError("no photogrammetry points or matches (cloudet photogrammetry import / match first)")
    photo_of = {m: np.asarray(pt.xyz, dtype=np.float64) for pt, m, _n in checked_pairs(points, matches, markers)}
    out = CentreComparison(scale=float(matches.similarity.scale))
    obs = []
    for o in markers.observations:
        if o.kind != "sticker" or not o.use or o.normal is None or o.marker not in photo_of:
            continue
        if o.xyz_detect is None:
            out.left_out.append(f"{o.scan} {o.marker}: no Detect centre (Detect found no raised disc, or one more "
                                "than 1 mm away: another edge's; or measured before the rim check kept it)")
            continue
        obs.append(o)
    if not obs:
        raise ValueError("no matched sticker observation has both centres")

    _compare_per_scan(out, obs, photo_of, fit_similarity)

    # common frame: cones + edges registration, one similarity per method (its failure leaves the per-scan part)
    try:
        T, pose_sigma = _cones_edges(root, params, markers)
    except ValueError as e:
        out.left_out.append(f"common frame: no cones + edges registration ({e})")
        return out
    oo = [o for o in obs if o.scan in T]
    try:
        _common_frame(out, oo, T, pose_sigma, photo_of, _centre_points, params)
    except ValueError as e:
        out.common, out.common_scans = {}, {}
        out.rows = [r for r in out.rows if r["way"] != "common frame"]
        out.left_out.append(f"common frame: {e}")
    return out


def _centre_points(observations, method):
    return np.array([row.xyz if method == "rim" else row.xyz_detect for row in observations], dtype=np.float64)


def _compare_per_scan(report, observations, photo_of, fit_similarity):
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


def _common_frame(out, oo, T, pose_sigma, photo_of, pts, params) -> None:
    """The common-frame part of :func:`compare_centres` (into ``out``)."""
    from cloudet.register.photo_matching import fit_similarity

    if len({o.marker for o in oo}) >= 3:
        P = np.array([photo_of[o.marker] for o in oo])
        nrm = np.array([rotate_vector(T[o.scan], np.asarray(o.normal)) for o in oo])
        for m in METHODS:
            X = np.array([transform_point(T[o.scan], x) for o, x in zip(oo, pts(oo, m))])
            S = fit_similarity(P, X, fixed_scale=bool(params.photogrammetry_fixed_scale))
            r = X - S.apply(P)
            sp = [_residual_magnitudes(r[k], nrm[k]) for k in range(len(oo))]
            out.common[m] = {"n": len(oo), "scale": S.scale, "normal_rms_um": _rms([a for a, _ in sp]),
                             "face_rms_um": _rms([b for _, b in sp])}
            for k, o in enumerate(oo):
                out.rows.append({"way": "common frame", "scan": o.scan, "marker": o.marker, "method": m,
                                 "normal_um": sp[k][0] * 1e3, "face_um": sp[k][1] * 1e3})
                cs = out.common_scans.setdefault(o.scan, {"n": 0, "pose_sigma_um": pose_sigma.get(o.scan)})
                cs.setdefault(f"_{m}", []).append(r[k])
        for sid, cs in out.common_scans.items():
            for m in METHODS:
                v = np.array(cs.pop(f"_{m}"))
                cs["n"] = len(v)
                cs[m] = {"mean_um": float(np.linalg.norm(v.mean(axis=0))) * 1e3}
    else:
        out.left_out.append("common frame: fewer than 3 matched stickers in registered scans")


def format_comparison(c: CentreComparison) -> str:
    """The comparison as text (every scan; the rows are in the JSON)."""
    L = [f"Sticker centres vs photogrammetry (scale {c.scale:.6f}); RMS normal / in the face, um", ""]
    L.append("Per scan (rigid fit to the scan's stickers, each point left out of its own fit)")
    tot = {m: ([], []) for m in METHODS}
    for sid, x in c.per_scan.items():
        L.append(f"   {sid:10s} n={x['n']:3d}  "
                 + "  ".join(f"{m}: {x[m]['normal_rms_um']:4.0f} / {x[m]['face_rms_um']:4.0f}" for m in METHODS))
    for r in c.rows:
        if r["way"] == "per scan":
            tot[r["method"]][0].append(r["normal_um"] / 1e3)
            tot[r["method"]][1].append(r["face_um"] / 1e3)
    if c.per_scan:
        L.append("   all        " + "  ".join(f"{m}: {_rms(tot[m][0]):4.0f} / {_rms(tot[m][1]):4.0f}" for m in METHODS))
    L += ["", "Common frame (cones + edges registration, one similarity per method)"]
    if c.common:
        L.append("   all        " + "  ".join(f"{m}: {c.common[m]['normal_rms_um']:4.0f} / {c.common[m]['face_rms_um']:4.0f}"
                                          for m in METHODS))
        L.append("   mean residual per scan (the shift common to its stickers) vs the scan's pose 1σ:")
        for sid, x in c.common_scans.items():
            ps = "" if x["pose_sigma_um"] is None else f"  pose 1σ {x['pose_sigma_um']:.0f}"
            L.append(f"   {sid:10s} n={x['n']:3d}  " + "  ".join(f"{m}: {x[m]['mean_um']:4.0f}" for m in METHODS) + ps)
    for w in c.left_out:
        L.append(f"   left out: {w}")
    return "\n".join(L) + "\n"
